"""How a turn ends: cancelled, failed, interrupted then resumed. None of
the endings raise, every ending lands the run, and a cancelled or failed
run keeps its work with a closing note."""

import asyncio
import threading
import time

import pytest
from nontainer import Store
from nontainer.conformance.corpus import fails, says, writes
from nontainer.turns import RunEnded, RunStarted, ToolEnded, ToolStarted
from pydantic_ai.models.function import FunctionModel

from agex import Agent
from agex.agent import CLOSING_NOTE, STOPPED, cut_off, unanswered
from agex.providers.pydanticai import PydanticAIProvider
from agex.providers.scripted import ScriptedProvider
from agex.record import ToolCall, ToolResult


@pytest.fixture
def ws():
    store = Store(memory=True)
    ws = store.open("s")
    yield ws
    ws.close()
    store.close()


def agent(*steps, **kw):
    return Agent(ScriptedProvider(list(steps)), **kw)


class Slow:
    """A model that takes its time: each call waits until released (or
    cancelled), then says what it was given."""

    def __init__(self, text="slowly"):
        self.text = text
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    def provider(self):
        async def reply(messages, info):
            self.started.set()
            await self.release.wait()
            yield self.text

        return PydanticAIProvider(
            FunctionModel(stream_function=reply, model_name="slow")
        )


# -- interrupted, then resumed ---------------------------------------------------


def test_a_provider_error_is_said_in_the_providers_words(ws):
    """The turn's message is the provider's account of the error, in a
    session without vision too, whose provider is wrapped to leave
    images out."""
    session = agent(fails("provider")).session(ws)
    assert not session.toolset.vision
    outcome = session.say("go")
    assert outcome.status == "interrupted"
    assert (
        outcome.message == "the model provider failed (529): the script is overloaded"
    )


def test_a_provider_error_interrupts_and_resume_continues_in_place(ws):
    session = agent(
        writes("/workspace/a.txt", "A"),
        fails("provider"),
        writes("/workspace/b.txt", "B"),
        says("both written"),
    ).session(ws)
    first = session.say("write a and b")
    assert first.status == "interrupted" and "529" in first.message
    (run,) = session.runs
    assert run.status == "interrupted"
    assert not run.messages[-1].text.startswith(CLOSING_NOTE)

    second = session.resume()
    assert (second.status, second.text, second.run_id) == (
        "completed",
        "both written",
        first.run_id,
    )
    (run,) = session.runs  # still one run, continued
    results = [p for m in run.messages for p in m.parts if isinstance(p, ToolResult)]
    assert len(results) == 2
    assert [m.role for m in run.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [e.info["runs"] for e in ws.log() if e.info.get("tool") == "turn"] == [
        {first.run_id: "completed"},
        {first.run_id: "interrupted"},
    ]


def test_only_an_interrupted_last_turn_resumes(ws):
    session = agent(says("done"), fails("error")).session(ws)
    with pytest.raises(ValueError, match="never ran"):
        session.resume()
    session.say("go")
    with pytest.raises(ValueError, match="ended completed"):
        session.resume()
    session.say("again")  # fails, which is not resumable
    with pytest.raises(ValueError, match="ended failed"):
        session.resume()
    with pytest.raises(
        ValueError, match="one or the other|prompt, resumes the last one, or is woken"
    ):
        session.stream("both", resume=True)


def test_an_abandoned_interruption_ends_with_its_note(ws):
    provider = ScriptedProvider(
        [writes("/workspace/a.txt", "A"), fails("provider"), says("ok")]
    )
    session = Agent(provider).session(ws)
    first = session.say("write a")
    run = session.abandon("the provider failed 4 times in a row")
    assert run.status == "failed"
    assert run.messages[-1].role == "assistant"
    assert run.messages[-1].text.startswith(CLOSING_NOTE)
    assert "failed 4 times in a row" in run.messages[-1].text
    # stored: one run, no longer resumable, the commit saying how it ended
    assert session.runs == [run]
    with pytest.raises(ValueError, match="ended failed"):
        session.resume()
    assert [e.info for e in ws.log() if e.info.get("tool") == "turn"][0] == {
        "tool": "turn",
        "runs": {first.run_id: "failed"},
        "message": "the provider failed 4 times in a row",
    }
    # the next turn's model reads the work and the note
    assert session.say("go on").status == "completed"
    sent = [
        part.content
        for m in provider.seen[-1]
        for part in m.parts
        if isinstance(getattr(part, "content", None), str)
    ]
    assert any("failed 4 times in a row" in text for text in sent)


def test_an_abandoned_interruption_can_end_cancelled(ws):
    session = agent(fails("provider")).session(ws)
    session.say("go")
    run = session.abandon("stopped by the user", status="cancelled")
    assert session.runs[-1].status == run.status == "cancelled"
    assert "stopped by the user" in run.messages[-1].text


def test_only_an_interrupted_last_turn_is_abandoned(ws):
    session = agent(says("done"), fails("provider")).session(ws)
    with pytest.raises(ValueError, match="never ran"):
        session.abandon("why")
    session.say("go")
    with pytest.raises(ValueError, match="ended completed"):
        session.abandon("why")
    session.say("again")
    with pytest.raises(ValueError, match="not 'interrupted'"):
        session.abandon("why", status="interrupted")  # type: ignore[arg-type]
    assert session.runs[-1].status == "interrupted"


def test_a_new_turn_after_an_interruption_carries_its_work(ws):
    provider = ScriptedProvider(
        [writes("/workspace/a.txt", "A"), fails("provider"), says("ok")]
    )
    session = Agent(provider).session(ws)
    session.say("write a")
    assert session.say("never mind").status == "completed"
    sent = provider.seen[-1]
    assert sum(len(m.parts) for m in sent) >= 4  # the interrupted run is history


# -- cancelled -------------------------------------------------------------------


def test_cancel_stops_a_model_call_in_flight_and_returns_the_outcome(ws):
    slow = Slow()
    session = Agent(slow.provider()).session(ws)

    async def go():
        stream = session.stream("take your time")
        waiting = asyncio.ensure_future(stream.wait())
        await slow.started.wait()
        assert session.cancel() is True
        return [e async for e in stream], await waiting

    events, outcome = asyncio.run(go())
    assert (outcome.status, outcome.message) == ("cancelled", STOPPED)
    assert isinstance(events[0], RunStarted) and events[-1].status == "cancelled"
    (run,) = session.runs
    assert run.status == "cancelled" and run.messages[-1].text.startswith(CLOSING_NOTE)
    assert not session.running and session.cancel() is False


def test_a_cancel_says_why_in_the_closing_note(ws):
    slow = Slow()
    session = Agent(slow.provider()).session(ws)

    async def cancelled(prompt, *reason):
        slow.started.clear()
        stream = session.stream(prompt)
        waiting = asyncio.ensure_future(stream.wait())
        await slow.started.wait()
        assert session.cancel(*reason) is True
        return await waiting

    async def go():
        return (
            await cancelled("take your time", "stopped by the user"),
            # the reason was that cancel's alone
            await cancelled("and again"),
        )

    first, second = asyncio.run(go())
    assert (first.status, first.message) == ("cancelled", "stopped by the user")
    assert second.message == STOPPED
    run = session.runs[0]
    assert run.messages[-1].text.startswith(f"{CLOSING_NOTE} stopped by the user.")


def test_a_cut_off_call_says_why_the_turn_ended(unbounded):
    """The result of a call the turn ended in carries the reason, as the
    closing note does: told only that the turn ended, a model takes a
    stop for a time limit."""
    from nontainer.conformance.corpus import calls

    session = agent(
        calls("run_python", code="while True:\n    pass\n"), says("never said")
    ).session(unbounded)

    async def go():
        async for event in session.stream("loop"):
            if isinstance(event, ToolStarted):
                threading.Timer(0.2, session.cancel, ("stopped by the user",)).start()
        return session.last

    outcome = asyncio.run(go())
    (ended,) = [e for e in outcome.events if isinstance(e, ToolEnded)]
    assert ended.result == cut_off("stopped by the user")
    assert "(stopped by the user)" in ended.result
    (tool,) = [m for m in session.runs[0].messages if m.role == "tool"]
    assert tool.parts[0].content == ended.result


def test_a_later_cancel_keeps_the_reason_an_earlier_one_gave(ws):
    slow = Slow()
    session = Agent(slow.provider()).session(ws)

    async def go():
        stream = session.stream("take your time")
        waiting = asyncio.ensure_future(stream.wait())
        await slow.started.wait()
        # both before the turn handles either
        assert session.cancel("stopped by the user") is True
        assert session.cancel() is True
        assert session.cancel("shutting down") is True
        return await waiting

    outcome = asyncio.run(go())
    assert outcome.message == "stopped by the user"


def test_cancel_between_tool_calls_answers_the_rest(ws):
    """A reply with two calls, cancelled after the first: the second
    gets a result saying it never ran, so the next request is valid."""
    from nontainer.conformance.corpus import ModelStep
    from nontainer.conformance.corpus import ToolCall as Call

    two = ModelStep(
        tool_calls=(
            Call(name="file_write", args={"path": "/workspace/a.txt", "content": "A"}),
            Call(name="file_write", args={"path": "/workspace/b.txt", "content": "B"}),
        )
    )
    provider = ScriptedProvider([two, says("after")])
    session = Agent(provider).session(ws)
    original = session._call

    async def then_cancel(call):
        result = await original(call)
        session.cancel()
        return result

    session._call = then_cancel
    outcome = session.say("write both")
    assert outcome.status == "cancelled"
    assert ws.files.read("/workspace/a.txt") == b"A"
    assert not ws.files.fs.exists("/workspace/b.txt")
    (run,) = session.runs
    (tool,) = [m for m in run.messages if m.role == "tool"]
    assert [(r.content == unanswered(STOPPED), r.is_error) for r in tool.parts] == [
        (False, False),
        (True, True),
    ]
    calls = [p for p in run.messages[1].parts if isinstance(p, ToolCall)]
    assert [c.call_id for c in calls] == [r.call_id for r in tool.parts]

    session._call = original
    assert session.say("next").status == "completed"  # the history is valid


def test_cancel_from_another_thread(ws):
    slow = Slow()
    session = Agent(slow.provider()).session(ws)

    async def go():
        stream = session.stream("go")
        waiting = asyncio.ensure_future(stream.wait())
        await slow.started.wait()
        threading.Thread(target=session.cancel).start()
        return await waiting

    assert asyncio.run(go()).status == "cancelled"


@pytest.fixture
def unbounded():
    """A workspace whose code no tick limit or near timeout ends, so
    only a stop does."""
    from nontainer import PythonConfig

    store = Store(memory=True)
    ws = store.open("s", python=PythonConfig(timeout=60, tick_limit=None))
    yield ws
    ws.close()
    store.close()


def test_a_cancel_interrupts_the_tool_call_running(unbounded):
    """The call is stopped where it runs rather than waited out: code
    that would loop forever ends, and so does the turn, cancelled."""
    from nontainer.conformance.corpus import calls

    ws = unbounded
    forever = "open('started.txt', 'w').write('x')\nwhile True:\n    pass\n"
    session = agent(calls("run_python", code=forever), says("never said")).session(ws)

    async def go():
        stream = session.stream("loop")
        async for event in stream:
            if isinstance(event, ToolStarted):
                threading.Timer(0.3, session.cancel).start()
        return session.last

    started = time.monotonic()
    outcome = asyncio.run(go())
    assert outcome.status == "cancelled"
    assert time.monotonic() - started < 20  # not the 60s the code had
    assert ws.files.read("started.txt") == b"x"  # what it did is kept
    (run,) = session.runs
    (tool,) = [m for m in run.messages if m.role == "tool"]
    assert tool.parts[0].content == cut_off(STOPPED)


def test_a_call_not_yet_running_when_the_stop_came_is_stopped_too(unbounded):
    """A stop that lands before the call reaches its sandbox finds
    nothing to interrupt; ending the turn interrupts it once it does,
    rather than wait out the call."""
    from nontainer.conformance.corpus import calls

    ws = unbounded
    exec_python = ws.runtime.exec_python

    def late(*args, **kw):  # holds the workspace, not yet in the sandbox
        time.sleep(0.5)
        return exec_python(*args, **kw)

    ws.runtime.exec_python = late
    session = agent(
        calls("run_python", code="while True:\n    pass\n"), says("never said")
    ).session(ws)

    async def go():
        stream = session.stream("loop")
        async for event in stream:
            if isinstance(event, ToolStarted):
                threading.Timer(0.1, session.cancel).start()
        return session.last

    started = time.monotonic()
    assert asyncio.run(go()).status == "cancelled"
    assert time.monotonic() - started < 20  # not the 60s the code had


class _Ready:
    """A host object the call's code tells when it is under way."""

    def __init__(self):
        self.event = threading.Event()

    def now(self) -> None:
        self.event.set()


def _forked(objects, **toolset):
    """A store and its session ``s``, holding host ``objects``, whose
    code no tick limit or near timeout ends, with a toolset that runs
    each call on a fork (and takes ``toolset``'s other keywords)."""
    from nontainer import PythonConfig
    from nontainer.adapters.tools import Toolset

    store = Store(memory=True)
    ws = store.open(
        "s", python=PythonConfig(timeout=60, tick_limit=None, host_objects=objects)
    )
    extra = {k: v(ws) if callable(v) else v for k, v in toolset.items()}
    return store, ws, Toolset(ws, calls="fork", **extra)


def _cancel_when(session, event):
    """Cancel ``session``'s turn once ``event`` is set, from a thread."""

    def cancel():
        assert event.wait(20), "the call never got under way"
        session.cancel()

    threading.Thread(target=cancel, daemon=True).start()


def test_a_stop_drops_what_a_forked_call_did():
    """A call on a fork is killed through the toolset's call table, so
    the file it wrote before the stop never reaches the session, and the
    turn ends only once the call has."""
    from nontainer.conformance.corpus import calls

    ready = _Ready()
    store, ws, toolset = _forked({"ready": ready})
    forever = (
        "open('started.txt', 'w').write('x')\nready.now()\nwhile True:\n    pass\n"
    )
    session = agent(calls("run_python", code=forever), says("never said")).session(
        ws, toolset=toolset
    )

    async def go():
        async for event in session.stream("loop"):
            if isinstance(event, ToolStarted):
                _cancel_when(session, ready.event)
        return session.last

    started = time.monotonic()
    try:
        assert asyncio.run(go()).status == "cancelled"
        assert time.monotonic() - started < 20  # not the 60s the code had
        (call,) = toolset.call_table.calls()
        assert call.state == "killed"  # and had ended when the turn did
        assert not ws.files.exists("started.txt")
        (run,) = session.runs
        (tool,) = [m for m in run.messages if m.role == "tool"]
        assert tool.parts[0].content == cut_off(STOPPED)
    finally:
        ws.close()
        store.close()


def test_a_forked_call_still_starting_when_the_stop_came_lands_nothing(monkeypatch):
    """A call whose row isn't in the call table yet when the stop looks
    there is refused when it gets there: the stop closes the turn's
    scope at once, so a quick call can't start and land unseen between
    two of the stop's sweeps."""
    from nontainer.conformance.corpus import calls

    import agex.agent

    # the gap between sweeps a quick call could slip through, widened
    monkeypatch.setattr(agex.agent, "_STOP_EVERY", 5.0)
    store, ws, toolset = _forked({})
    table = toolset.call_table
    starting, swept = threading.Event(), threading.Event()
    start, read = table.start, table.calls
    reads = 0

    def stalled(*args, **kwargs):
        starting.set()
        assert swept.wait(20), "the stop never looked at the call table"
        return start(*args, **kwargs)

    def counted():
        nonlocal reads
        rows = read()
        if starting.is_set():
            reads += 1
            if reads == 2:  # the cancel's sweep, then the turn's end's
                swept.set()
        return rows

    monkeypatch.setattr(table, "start", stalled)
    monkeypatch.setattr(table, "calls", counted)
    session = agent(
        calls("run_python", code="open('late.txt', 'w').write('x')"),
        says("never said"),
    ).session(ws, toolset=toolset)

    async def go():
        async for event in session.stream("write"):
            if isinstance(event, ToolStarted):
                _cancel_when(session, starting)
        return session.last

    try:
        assert asyncio.run(go()).status == "cancelled"
        assert not ws.files.exists("late.txt")
        assert read() == []  # refused: the call never started
    finally:
        ws.close()
        store.close()


class _Holds:
    """A host object whose call holds in the host, where a stop can't
    reach it, until the test lets it go."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def hold(self) -> None:
        self.entered.set()
        assert self.release.wait(20), "the test never let the call go"


class _Delegate:
    """A delegate's runner that answers once the test lets it."""

    def __init__(self):
        self.started = threading.Event()
        self.gate = threading.Event()

    def run(self, session, task, *, budget=None):
        self.started.set()
        assert self.gate.wait(20), "the test never let the delegate answer"
        return f"did {task}"


def test_a_stop_leaves_the_turns_delegate_to_the_turns_end():
    """The stop kills the turn's forked calls at once, but a delegate
    the turn asked runs on while the turn waits for them: the turn's
    end stops it, and the agent is told in a note."""
    from nontainer import PythonConfig
    from nontainer.adapters.tools import Toolset
    from nontainer.conformance.corpus import ModelStep, calls
    from nontainer.conformance.corpus import ToolCall as Asked
    from nontainer.sessions import Sessions

    holds, delegate = _Holds(), _Delegate()
    store = Store(memory=True)
    ws = store.open(
        "lead",
        python=PythonConfig(timeout=60, tick_limit=None, host_objects={"holds": holds}),
    )
    inbox = ws.inbox()
    helper = Sessions(ws, delegate, inbox=inbox)
    toolset = Toolset(ws, calls="fork", sessions=helper, inbox=inbox)
    table = toolset.call_table
    ask = {"action": "ask", "name": "scout", "task": "take your time"}
    session = agent(
        ModelStep(tool_calls=(Asked(name="sessions", args=ask),)),
        calls("run_python", code="holds.hold()"),
        says("never said"),
    ).session(ws, toolset=toolset, sessions=helper)
    stopped = threading.Event()

    def cancel():
        assert holds.entered.wait(20), "the call never got under way"
        session.cancel()
        stopped.set()

    threading.Thread(target=cancel, daemon=True).start()
    said = {}
    turn = threading.Thread(
        target=lambda: said.update(outcome=session.say("go")), daemon=True
    )
    try:
        turn.start()
        assert stopped.wait(20), "the turn was never stopped"
        assert delegate.started.is_set()
        (scout,) = [c for c in table.calls() if c.child is not None]
        (forked,) = [c for c in table.calls() if c.fork is not None]
        # the turn still waits on its held call: the delegate runs on
        assert table.get(forked.id).kill_requested
        assert table.get(scout.id).running
        assert not table.get(scout.id).kill_requested
        holds.release.set()
        turn.join(20)
        assert said["outcome"].status == "cancelled"
        assert table.get(scout.id).kill_requested  # stopped as the turn ended
        delegate.gate.set()
        table.wait(scout.id, timeout=10)
        (job,) = helper.list()
        assert job.status == "killed"
        [note] = inbox.wait(timeout=10)
        assert "stopped before it answered" in note.text
        assert table.get(forked.id).state == "killed"
    finally:
        holds.release.set()
        delegate.gate.set()
        helper.close()
        ws.close()
        store.close()


class _Stalls(ScriptedProvider):
    """A scripted model whose request after its last step waits until
    the turn is stopped."""

    def __init__(self, *steps):
        super().__init__(list(steps))
        self.left = len(steps)
        self.stalled = threading.Event()

    async def stream(self, *args, **kwargs):
        if self.left == 0:
            self.stalled.set()
            await asyncio.Event().wait()
        self.left -= 1
        async for event in super().stream(*args, **kwargs):
            yield event


def test_a_stop_kills_a_forked_call_an_earlier_round_left_running():
    """A call that came back early (detached, on a note from the person)
    runs on while the model works; a stop then kills it too, so its
    change never lands, and the turn ends once it has."""
    from nontainer.conformance.corpus import calls

    ready = _Ready()
    store, ws, toolset = _forked(
        {"ready": ready}, detach=0.05, inbox=lambda ws: ws.inbox()
    )
    inbox = toolset.inbox
    forever = (
        "open('started.txt', 'w').write('x')\nready.now()\nwhile True:\n    pass\n"
    )
    model = _Stalls(calls("run_python", code=forever))
    session = Agent(model).session(ws, toolset=toolset, inbox=inbox)

    def interject():
        assert ready.event.wait(20), "the call never got under way"
        inbox.put("while that runs: hello")

    async def go():
        async for event in session.stream("loop"):
            if isinstance(event, ToolStarted):
                threading.Thread(target=interject, daemon=True).start()
                _cancel_when(session, model.stalled)
        return session.last

    started = time.monotonic()
    try:
        assert asyncio.run(go()).status == "cancelled"
        assert time.monotonic() - started < 20  # not the 60s the code had
        (call,) = toolset.call_table.calls()
        assert call.state == "killed"  # and had ended when the turn did
        assert not ws.files.exists("started.txt")
        (run,) = session.runs
        (tool,) = [m for m in run.messages if m.role == "tool"]
        assert "still running" in tool.parts[0].content  # it came back early
    finally:
        ws.close()
        store.close()


def test_a_cancel_before_a_turn_starts_leaves_an_earlier_turns_call_running():
    """A call an earlier turn left running (detached) is that turn's, so
    the next turn, cancelled before it has started, stops none of it."""
    from nontainer.conformance.corpus import calls

    ready = _Ready()
    store, ws, toolset = _forked(
        {"ready": ready}, detach=0.05, inbox=lambda ws: ws.inbox()
    )
    inbox = toolset.inbox
    forever = "ready.now()\nwhile True:\n    pass\n"
    session = agent(calls("run_python", code=forever), says("it runs on")).session(
        ws, toolset=toolset, inbox=inbox
    )

    def interject():
        assert ready.event.wait(20), "the call never got under way"
        inbox.put("while that runs: hello")

    async def go():
        async for event in session.stream("loop"):
            if isinstance(event, ToolStarted):
                threading.Thread(target=interject, daemon=True).start()
        first = session.last
        stream = session.stream("again")
        waiting = asyncio.ensure_future(stream.wait())
        await asyncio.sleep(0)  # the task exists, and may not have run yet
        assert session.cancel() is True
        return first, await waiting

    try:
        first, second = asyncio.run(go())
        assert first.status == "completed" and second.status == "cancelled"
        (call,) = toolset.call_table.calls()
        # given time to end, had anything stopped it
        call = toolset.call_table.wait(call.id, timeout=1.0)
        assert call.state == "running"  # the first turn's, still at work
    finally:
        for call in toolset.call_table.calls():
            toolset.call_table.kill(call.id)
            toolset.call_table.wait(call.id, timeout=10)
        ws.close()
        store.close()


class _Blocks:
    """A host object whose call blocks in the host, where a stop can't
    reach it (a sandboxed ``time.sleep`` ends on a stop)."""

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def test_the_loop_stays_free_while_a_stopped_call_runs_out():
    """One long blocking call runs out though interrupted; the turn
    waits for it off its loop, which goes on serving everything else
    meanwhile (in a host, every other session)."""
    from nontainer import PythonConfig
    from nontainer.conformance.corpus import calls

    store = Store(memory=True)
    ws = store.open(
        "s",
        python=PythonConfig(
            timeout=60, tick_limit=None, host_objects={"blocks": _Blocks()}
        ),
    )
    session = agent(
        calls("run_python", code="blocks.sleep(1.5)"), says("never said")
    ).session(ws)
    at_cancel = []
    ticks = 0

    def cancel():
        at_cancel.append(ticks)
        session.cancel()

    async def go():
        nonlocal ticks

        async def tick():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.05)

        ticker = asyncio.ensure_future(tick())
        async for event in session.stream("sleep"):
            if isinstance(event, ToolStarted):
                threading.Timer(0.1, cancel).start()
        ticker.cancel()
        return session.last

    try:
        assert asyncio.run(go()).status == "cancelled"
        assert ticks - at_cancel[0] >= 10  # it ticked through the wait
    finally:
        ws.close()
        store.close()


class _WaitsOnTheLoop:
    """A host object whose call waits on the turn's loop, as a task
    helper's does, holding the workspace meanwhile. It gives up after a
    while, so a turn that deadlocks on it shows as a slow one."""

    loop: asyncio.AbstractEventLoop | None = None

    def ping(self):
        async def later():
            await asyncio.sleep(0.5)
            return "pong"

        assert self.loop is not None
        future = asyncio.run_coroutine_threadsafe(later(), self.loop)
        return future.result(timeout=10)


def test_a_stopped_call_waiting_on_the_loop_still_lets_go():
    """Waiting for the call on the loop it waits on would deadlock: the
    turn waits off it, so the call finishes and the turn ends."""
    from nontainer import PythonConfig
    from nontainer.conformance.corpus import calls

    waits = _WaitsOnTheLoop()
    store = Store(memory=True)
    ws = store.open("s", python=PythonConfig(host_objects={"waits": waits}))
    session = agent(
        calls("run_python", code="waits.ping()"), says("never said")
    ).session(ws)

    async def go():
        waits.loop = asyncio.get_running_loop()
        async for event in session.stream("ping"):
            if isinstance(event, ToolStarted):
                threading.Timer(0.1, session.cancel).start()
        return session.last

    started = time.monotonic()
    try:
        assert asyncio.run(go()).status == "cancelled"
        assert time.monotonic() - started < 5, "the stop waited out the call's timeout"
    finally:
        ws.close()
        store.close()


def test_a_turn_left_running_at_loop_shutdown_still_lands(ws):
    """Cancelled from outside (the loop closing), the turn still ends:
    stored as cancelled, its workspace free for the next turn."""
    slow = Slow()
    session = Agent(slow.provider()).session(ws)

    async def go():
        stream = session.stream("go")
        await stream.__anext__()
        await slow.started.wait()
        # return with the turn still waiting on its model call

    asyncio.run(go())
    assert ws.turns.current is None
    (run,) = session.runs
    assert run.status == "cancelled" and run.messages[-1].text.startswith(CLOSING_NOTE)


# -- failed ----------------------------------------------------------------------


def test_a_run_stopped_at_max_steps_closes_with_a_note(ws):
    from nontainer.conformance.corpus import calls

    session = agent(*[calls("terminal", command="true")] * 3, max_steps=2).session(ws)
    outcome = session.say("go")
    assert outcome.status == "failed"
    (run,) = session.runs
    assert run.messages[-1].text.startswith(CLOSING_NOTE)
    # the second reply's call was answered before the turn stopped
    assert run.messages[-2].role == "tool"


def test_a_tool_call_cut_off_mid_flight_is_ended_in_the_stream(ws):
    """Cancelled while a tool call is in flight: the stream ends that
    call too, so a UI watching it closes what it opened, and the run
    answers the call with a result saying it never returned."""
    from nontainer.conformance.corpus import calls

    session = Agent(ScriptedProvider([calls("terminal", command="true")])).session(ws)

    async def go():
        entered = asyncio.Event()

        async def stuck(call):
            entered.set()
            await asyncio.sleep(10)

        session._call = stuck
        stream = session.stream("go")
        waiting = asyncio.ensure_future(stream.wait())
        await entered.wait()
        session.cancel()
        return await waiting

    outcome = asyncio.run(go())
    assert outcome.status == "cancelled"
    ended = [e for e in outcome.events if isinstance(e, ToolEnded)]
    assert len(ended) == 1 and ended[0].is_error and ended[0].result == cut_off(STOPPED)
    assert isinstance(outcome.events[-1], RunEnded)
    (run,) = session.runs
    (tool,) = [m for m in run.messages if m.role == "tool"]
    assert [r.content for r in tool.parts] == [cut_off(STOPPED)]


def test_a_cancel_before_the_turn_has_started_stops_it_at_its_first_check(ws):
    session = agent(says("never reached")).session(ws)

    async def go():
        stream = session.stream("go")
        waiting = asyncio.ensure_future(stream.wait())
        await asyncio.sleep(0)  # the task exists, and may not have run yet
        assert session.cancel() is True
        return [e async for e in stream], await waiting

    events, outcome = asyncio.run(go())
    assert outcome.status == "cancelled"
    assert [type(e).__name__ for e in events] == ["RunStarted", "RunEnded"]
    (run,) = session.runs
    assert [m.role for m in run.messages] == ["user", "assistant"]
    assert run.messages[-1].text.startswith(CLOSING_NOTE)


def test_a_stream_whose_task_was_cancelled_before_it_ran_still_ends(ws):
    """The end of the stream comes from the task finishing, so even a
    task cancelled before its first line closes the stream."""
    session = agent(says("x")).session(ws)

    async def go():
        stream = session.stream("go")
        task = stream._start()
        task.cancel()  # straight at the task: before _run was entered
        return [e async for e in stream]

    assert asyncio.run(go()) == []
    assert not session.running and ws.turns.current is None


def test_a_cancel_during_delivery_keeps_what_the_tool_did(ws):
    """The tool ran (and wrote its file) before the turn was cancelled
    while its result was being delivered: the run keeps the tool's own
    output, so the model is not told to do it again, and the notes that
    never reached it go back to the queue."""
    from nontainer.inbox import Inbox

    reached = []

    async def go():
        stalled = asyncio.Event()

        async def slow(notes):
            reached.extend(notes)
            stalled.set()
            await asyncio.sleep(10)

        session = agent(writes("/workspace/a.txt", "A"), says("never")).session(
            ws, inbox=Inbox(on_delivered=slow)
        )
        note = session.inbox.put("also b")
        stream = session.stream("write a")
        waiting = asyncio.ensure_future(stream.wait())
        await stalled.wait()
        session.cancel()
        return session, note, await waiting

    session, note, outcome = asyncio.run(go())
    assert outcome.status == "cancelled"
    assert ws.files.read("/workspace/a.txt") == b"A"
    (ended,) = [e for e in outcome.events if isinstance(e, ToolEnded)]
    assert not ended.is_error and ended.result not in (
        cut_off(STOPPED),
        unanswered(STOPPED),
    )
    (run,) = session.runs
    (tool,) = [m for m in run.messages if m.role == "tool"]
    (result,) = tool.parts
    assert result.content == ended.result and not result.is_error
    assert "also b" not in result.content
    assert session.inbox.pending() == [note] and reached == [note]
