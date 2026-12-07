"""Follow-ups through agex's production runner and scripted provider."""

import asyncio

import pytest
from nontainer import Answer, Profile, PythonConfig, Store
from nontainer.conformance.corpus import calls, says
from nontainer.inbox import Inbox
from nontainer.providers import KvgitProvider
from nontainer.sessions import Sessions
from nontainer.workspace import Workspace

from agex import Agent, agent_tasks
from agex.providers.scripted import ScriptedProvider


class ReplyRunner:
    def run(self, session, task, *, budget=None, forked_at=None):
        return Answer(text="the saved answer")


@pytest.mark.parametrize("carry", [False, True], ids=["read", "carried"])
async def test_follow_up_to_running_delegate(carry):
    follow_up = "include the date"
    received = []

    def reply(sent):
        if sent[1][1] == "open the parent":
            return says("ready")
        if not received:
            # The runner has entered the child, just before its first reply.
            parent.sessions.ask(follow_up, resume="child")
            received.append(tuple(sent))
            if carry:
                return says("first answer")
            return calls("terminal", command="pwd")
        received.append(tuple(sent))
        return says("the date is Friday" if follow_up in str(sent) else "date missing")

    with Store(memory=True) as store, store.open("lead") as ws:
        agent = Agent(ScriptedProvider(reply))
        parent = agent.session(ws, sessions=True)
        try:
            await parent.asay("open the parent")
            answer = await asyncio.wait_for(
                parent.sessions.aask("draft", name="child", wait=True, budget=0),
                timeout=10,
            )
            assert answer.status == "answered"
            assert "the date is Friday" in answer.text
            # each run answers on its own: a carried ask's run doesn't
            # fold in the answer of the run before it
            assert "first answer" not in answer.text
            [job] = parent.sessions.list()
            [ask] = job.asks
            assert ask.state == ("carried" if carry else "read")
            assert answer.provenance["asks"] == [
                {"task": follow_up, "state": ask.state}
            ]
            with store.open(job.name) as child:
                assert len(agent.session(child).runs) == (2 if carry else 1)
            assert len(received) == 2
            assert not store.inbox(job.name).pending()
            # wait=True collected the answer it returned; the first run's,
            # when the ask was carried past it, is a note of its own
            pending = [str(n.answer) for n in parent.inbox.pending()]
            assert pending == (["first answer"] if carry else [])
        finally:
            await parent.aclose()


def test_prebuilt_helper_inbox_and_disk_restart(tmp_path):
    path = tmp_path / "store"
    agent = Agent(ScriptedProvider([says("acknowledged")]))

    def open_helper(store, ws):
        return Sessions(
            ws, ReplyRunner(), calls=store.calls(ws.session), inbox=ws.inbox()
        )

    with Store(path) as store, store.open("lead") as ws:
        with open_helper(store, ws) as helper:
            helper.ask("go", name="child")
            assert helper.inbox.wait(timeout=5)
    with Store(path) as store, store.open("lead") as ws:
        with open_helper(store, ws) as helper:
            session = agent.session(ws, sessions=helper)
            assert session.inbox is helper.inbox
            assert session.wake().status == "completed"
            assert "the saved answer" in session.runs[-1].messages[0].text
            assert not session.inbox.pending()
            assert [job.status for job in helper.list()] == ["answered"]


def test_prebuilt_private_inbox_is_adopted():
    with Store(memory=True) as store, store.open("lead") as ws:
        private = Inbox()
        with Sessions(ws, ReplyRunner(), inbox=private) as helper:
            agent = Agent(ScriptedProvider([says("ok")]))
            session = agent.session(ws, sessions=helper)
            private.put("from the embedder")
            session.wake()
            assert "from the embedder" in session.runs[-1].messages[0].text


def test_terminal_typed_task_follow_up():
    helper_requests = []
    follow_up = "please check the date too"
    definition = """@agex.task
def number() -> int:
    \"\"\"HELPER Choose a number.\"\"\"
print(number())"""

    def reply(sent):
        if sent[1][1] == "LEAD":
            return (
                calls("run_python", code=definition) if len(sent) == 2 else says("ok")
            )
        helper_requests.append(tuple(sent))
        if len(helper_requests) == 1:
            parent.sessions.ask(follow_up, resume="lead.number-1")
        value = 41 if len(helper_requests) == 1 else 99
        return calls("run_python", code=f"task.success({value})")

    agent = Agent(ScriptedProvider(reply))
    profile = Profile(python=PythonConfig(host_objects={"agex": agent_tasks(agent)}))
    with Store(memory=True) as store, store.open("lead", profile=profile) as ws:
        parent = agent.session(ws, sessions=True)
        try:
            outcome = parent.say("LEAD")
            assert outcome.status == "completed"
            assert "41" in parent.runs[0].messages[2].parts[0].content
            [job] = parent.sessions.list()
            assert len(helper_requests) == 1
            assert job.asks[0].state == "carried"
            # the follow-up started a run of its own, which declines it:
            # the typed call it came for has returned (41, read above)
            answer = parent.sessions.result(job.name)
            assert answer.status == "declined"
            assert follow_up in answer.text
        finally:
            parent.close()


def test_explicit_inbox_and_standalone_workspace(tmp_path):
    agent = Agent(ScriptedProvider([says("ok"), says("ok")]))
    ws = Workspace(KvgitProvider.open(tmp_path / "kv", session="solo"))
    try:
        session = agent.session(ws)
        session.inbox.put("offline message")
        assert session.wake().status == "completed"
        assert "offline message" in session.runs[-1].messages[0].text
    finally:
        ws.close()
    with Store(memory=True) as store, store.open("lead") as ws:
        private = Inbox()
        session = agent.session(ws, inbox=private, sessions=True)
        private.put("only here")
        assert session.wake().status == "completed"
        try:
            assert session.sessions.inbox is private
            assert "only here" in session.runs[-1].messages[0].text
        finally:
            session.close()


async def test_cancel_keeps_unheard_answer_for_parent():
    started = asyncio.Event()
    go = asyncio.Event()
    provider = ScriptedProvider(
        [says("ready"), says("original finding"), says("heard")]
    )
    stream = provider.stream

    async def gated(messages, tools, settings):
        if not started.is_set() and any(
            "investigate further" in m.text for m in messages if m.role == "user"
        ):
            started.set()
            await go.wait()
        async for event in stream(messages, tools, settings):
            yield event

    provider.stream = gated
    agent = Agent(provider)
    with Store(memory=True) as store, store.open("lead") as ws:
        parent = agent.session(ws, sessions=True)
        try:
            await parent.asay("start")
            helper = parent.sessions
            await helper.aask("initial question", name="scout")
            assert await asyncio.to_thread(parent.inbox.wait, 5)
            await helper.aask("investigate further", resume="scout")
            await asyncio.wait_for(started.wait(), timeout=5)
            stopped = helper.cancel("scout")
            assert stopped.status == "killed"
            # the stopped run tells of itself in a note once it has ended
            until = asyncio.get_running_loop().time() + 5
            while len(parent.inbox.pending()) < 2:
                assert asyncio.get_running_loop().time() < until
                await asyncio.sleep(0.02)
            assert (
                await asyncio.wait_for(parent.awake(), timeout=5)
            ).status == "completed"
            opening = parent.runs[-1].messages[0].text
            assert opening.count("original finding") == 1
            assert "stopped before it answered" in opening
            assert not parent.inbox.pending() and not parent.inbox.delivered()
        finally:
            go.set()
            await parent.aclose()
