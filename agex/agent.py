"""Agents, and the sessions they drive.

An :class:`Agent` is a loop: a model (a :class:`~agex.providers.Provider`),
a primer, and the settings it calls the model with. It owns no world. A
session gives it one: ``agent.session(ws)`` drives a nontainer workspace
turn by turn, with its conversation stored in the workspace's branch, so
a checkout rewinds the agent's memory with the files and a fork carries
it.

Each turn is one run inside ``ws.turn``. The model is asked; the tools it
calls run against the workspace (each mutating call committed as it
lands); notes queued mid-turn are delivered as the tool results land
and go to the model in a user message after the round's results; and
the loop goes round until the model answers without calling a tool. The turn's end
stores the run (agex's own record, :mod:`agex.record`), settles the
inbox and lands one commit stamped with how the run ended.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextvars
import logging
import sys
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from nontainer import (
    AsyncSessionRunner,
    NotSupportedError,
    Profile,
    Workspace,
    conversation,
)
from nontainer.adapters.render import toolkit_instructions
from nontainer.adapters.tools import Tool, ToolOutput, Toolset
from nontainer.compaction import Policy
from nontainer.inbox import Inbox, Note, note_images
from nontainer.sessions import Sessions
from nontainer.turns import (
    Delivered,
    DeliveredNote,
    RunEnded,
    RunStarted,
    RunStatus,
    ToolEnded,
    ToolStarted,
    TurnEvent,
    Usage,
)
from pydantic_ai.models import Model

from . import compaction
from .providers import Provider, ProviderEvent, Reply, Settings, ToolSpec
from .providers.pydanticai import PydanticAIProvider
from .record import (
    Image,
    Message,
    Run,
    Text,
    ToolCall,
    ToolResult,
    dump_run,
    load_run,
    new_id,
)

if TYPE_CHECKING:
    from nontainer.calltable import Call

    from .task import Task

__all__ = [
    "CLOSING_NOTE",
    "HARNESS",
    "Agent",
    "Outcome",
    "RunStream",
    "Session",
    "Status",
    "closing_note",
    "cut_off",
    "limit_reached",
    "unanswered",
]

_logger = logging.getLogger(__name__)

T = TypeVar("T")

HARNESS = "agex"
"""The name agex's conversations are stored under, in the workspace's
conversation index."""

MAX_STEPS = 100
"""How many model calls a run may make before it is stopped."""

CLOSING_NOTE = "[turn ended early:"
"""How the note closing a cancelled or failed run begins: the run keeps
the work it did, and the model reads that it was cut short."""

STOPPED = "stopped"
"""Why a turn :meth:`Session.cancel` stopped ended, when the cancel gave
no reason."""

_STOP_EVERY = 0.25
"""Seconds between a stopped turn's interrupts of the calls it waits on.
The first can miss a call that hasn't reached its sandbox yet; a later
one stops it once it gets there."""

WOKEN = "(You were woken, and nothing new is waiting.)"
"""The message a woken turn opens with when nothing is waiting after all:
what woke it was taken before the turn began."""


def unanswered(note: str) -> str:
    """The result a tool call gets when its turn ended before running
    it, saying why (``note``, the run's closing note)."""
    return f"not run: the turn ended before this call started ({note})"


def cut_off(note: str) -> str:
    """The result a tool call gets when its turn ended while it ran. It
    says why (``note``): told only that the turn ended, a model guesses
    at why, and takes a stop for a time limit."""
    return (
        f"no result: the turn ended while this call was running ({note}); it "
        "may have finished anyway, so check the workspace before repeating it"
    )


def limit_reached(limit: int) -> str:
    """What the model reads once its run has made ``limit`` tool calls:
    in a message of its own after the results of the reply that reached
    it, and as the result of each call after, which is not run."""
    return (
        f"this turn has made its {limit} tool calls: reply now with what "
        "you have, without calling a tool"
    )


def _notice(limit: int) -> str:
    """The message telling the model its run's tool calls are spent."""
    return f"[{limit_reached(limit)}]"


def closing_note(reason: str) -> Message:
    """The assistant message closing a cancelled or failed run."""
    return Message(
        id=new_id(),
        role="assistant",
        parts=(
            Text(
                text=f"{CLOSING_NOTE} {reason}. The work above this point is "
                "real and done.]"
            ),
        ),
    )


def _images(output: ToolOutput) -> tuple[Image, ...]:
    """The images a tool returned, as the record keeps them."""
    return tuple(
        Image(
            data=base64.b64encode(image.data).decode("ascii"),
            media_type=f"image/{'jpeg' if image.format == 'jpg' else image.format}",
        )
        for image in output.images
    )


def _without_images(message: Message) -> Message:
    if not any(
        isinstance(p, Image) or (isinstance(p, ToolResult) and p.images)
        for p in message.parts
    ):
        return message
    return replace(
        message,
        parts=tuple(
            replace(p, images=()) if isinstance(p, ToolResult) else p
            for p in message.parts
            if not isinstance(p, Image)
        ),
    )


def _note_images(notes: Sequence[Note]) -> tuple[Image, ...]:
    """The images the notes carry, as the record keeps them, in the order
    the notes' text names them."""
    return tuple(
        Image(data=base64.b64encode(image.png).decode("ascii"), media_type="image/png")
        for image in note_images(notes)
    )


def _notes_message(
    texts: Sequence[str], notes: Sequence[Note], vision: bool
) -> Message:
    """The user message a round's notes go to the model in, after its tool
    results: a model reads that slot as someone speaking, where text
    inside a tool result reads as the tool's output, or as an injection.
    The notes' images follow their text, for a model that takes them."""
    images = _note_images(notes) if vision else ()
    return Message(
        id=new_id(), role="user", parts=(Text(text="\n\n".join(texts)), *images)
    )


@dataclass(frozen=True)
class _NoImages:
    """A provider whose model takes no images. A conversation recorded
    with one that did keeps its images; each request here leaves them
    out, as the provider would refuse it otherwise."""

    provider: Provider

    @property
    def name(self) -> str:
        return self.provider.name

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        settings: Settings = Settings(),
    ) -> AsyncIterator[ProviderEvent]:
        return self.provider.stream(
            [_without_images(m) for m in messages], tools, settings
        )

    def transient(self, error: BaseException) -> bool:
        return self.provider.transient(error)

    def describe(self, error: BaseException) -> str | None:
        describe = getattr(self.provider, "describe", None)
        return describe(error) if describe is not None else None


def _delivered(notes: Sequence[Note]) -> Delivered:
    return Delivered(notes=tuple(DeliveredNote.of(n) for n in notes))


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


class _SyncLoop:
    """The event loop the blocking front doors (``say``, ``resume``) run
    their turns on: one for the process, on a thread of its own, made
    when first needed.

    One loop, not one per call: a model's client keeps the connections it
    opened, and they belong to the loop they were opened on, so a turn on
    a fresh loop (``asyncio.run``) would find them on a closed one.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None or self._loop.is_closed():
                loop = asyncio.new_event_loop()
                threading.Thread(
                    target=loop.run_forever, name="agex-sync", daemon=True
                ).start()
                self._loop = loop
            return self._loop

    def run(self, coro: Any) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self.loop())
        try:
            return future.result()
        except BaseException:
            # interrupted while waiting (Ctrl-C): the turn is cancelled,
            # and ends cancelled on its loop as any other would
            future.cancel()
            raise


_SYNC = _SyncLoop()


def _block(coro: Any, instead: str) -> Any:
    """Run ``coro`` to its end on agex's own loop, from code that has
    none; refused where a loop is running, which this would block.
    ``instead`` names the awaitable to use there (``session.asay``)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass  # no loop here, so blocking is fine
    else:
        coro.close()
        raise RuntimeError(
            "this blocks, and this thread is running an event loop; "
            f"use `await {instead}(...)` there"
        )
    # outside the handler, so what the run raises isn't chained to it
    return _SYNC.run(coro)


_TURN_LOOP: contextvars.ContextVar[asyncio.AbstractEventLoop | None] = (
    contextvars.ContextVar("agex_turn_loop", default=None)
)
"""The loop the running turn is on, as seen from the work it does: a
tool call and a host call carry the turn's context with them."""


def _start_on_turn_loop(coro: Any, instead: str) -> concurrent.futures.Future[Any]:
    """Start ``coro`` on the running turn's loop, from host code a tool
    call is running (an agent-defined task's helper, say): a model's
    client keeps its connections on the loop it opened them on, and the
    turn's model opened them on this one. Outside a turn, on agex's own
    loop. Its future comes back rather than its result, so a caller that
    may need to cancel it (when the turn is stopped) can."""
    loop = _TURN_LOOP.get()
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if loop is None or loop.is_closed():
        if running is not None:
            coro.close()
            raise RuntimeError(
                "this blocks, and this thread is running an event loop; "
                f"use `await {instead}(...)` there"
            )
        loop = _SYNC.loop()
    elif running is loop:
        coro.close()
        raise RuntimeError(
            "this blocks, and this thread is running the turn's event loop; "
            f"use `await {instead}(...)` there"
        )
    return asyncio.run_coroutine_threadsafe(coro, loop)


Status = Literal[
    "completed", "cancelled", "interrupted", "failed", "success", "needs_input"
]
"""How a run ended: a run status (:data:`nontainer.turns.RunStatus`),
or for a task, ``success`` (it handed back its value) or
``needs_input``."""


@dataclass(frozen=True)
class Outcome:
    """How a run went.

    ``status`` is how it ended, ``text`` the model's last reply, and
    ``head`` the commit the run's workspace stands at afterwards
    (``None`` on a workspace that does not version). ``events`` are what
    the run streamed, and ``message`` says why it did not complete, when
    it did not.

    A task's outcome also carries its ``value`` (on ``success``) and,
    when its world was kept, ``ref``: the session its fork lives on.
    A session's turn ends with a run status; a task's ends ``success``,
    ``failed`` (``task.fail``, an error, or no answer), ``needs_input``
    (``task.needs_input``: ``message`` is the question, and the world is
    always kept), ``cancelled`` or ``interrupted``.
    """

    status: Status
    text: str
    run_id: str
    head: str | None
    events: tuple[TurnEvent, ...] = ()
    message: str | None = None
    value: Any = None
    ref: str | None = None
    _resume: Callable[..., Awaitable[Outcome]] | None = field(
        default=None, repr=False, compare=False
    )

    def resume(self, answer: Any, /, **live_inputs: Any) -> Outcome:
        """Answer the question a ``needs_input`` task asked, and run it
        on to its next end; the new outcome. The in-process shortcut for
        its task's ``resume``: the call's own inputs and world are used
        again, so only a live input to replace is passed. From a
        coroutine, ``await aresume``."""
        return _block(self.aresume(answer, **live_inputs), "outcome.aresume")

    async def aresume(self, answer: Any, /, **live_inputs: Any) -> Outcome:
        """:meth:`resume`, from a coroutine."""
        if self._resume is None:
            raise ValueError(
                f"only a task's needs_input outcome resumes; this one is {self.status}"
            )
        return await self._resume(answer, **live_inputs)


class Agent:
    """A loop over a model.

    ``model`` is a :class:`~agex.providers.Provider`, a model name
    pydantic-ai knows (``"openrouter:meta/muse-spark-1.3-contributor"``),
    or a pydantic-ai ``Model`` (one pointed at a local OpenAI-compatible
    endpoint, say). ``primer``
    opens every request, ahead of the workspace's own tool instructions.
    ``profile`` is the environment for worlds the agent creates itself; a
    session uses its workspace's own. ``max_steps`` bounds the model
    calls in one run, compaction's summary calls among them.
    ``max_tool_calls`` bounds the tool calls in one run, however many a
    reply makes: once it is reached the model is told to reply, each
    call past it is answered without running, and a reply that calls a
    tool after the model was told fails the run. ``compaction`` folds a
    conversation that reaches its budget into a summary, within a run as
    well (see :mod:`agex.compaction`); without one, nothing is folded,
    though a world's folds are still sent as recorded.
    """

    def __init__(
        self,
        model: Provider | Model | str,
        *,
        primer: str = "",
        profile: Profile | None = None,
        settings: Settings = Settings(),
        max_steps: int = MAX_STEPS,
        max_tool_calls: int | None = None,
        compaction: Policy | None = None,
    ) -> None:
        self.provider: Provider = (
            PydanticAIProvider(model) if isinstance(model, (str, Model)) else model
        )
        self.primer = primer
        self.profile = profile
        self.settings = settings
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.compaction = compaction

    def __repr__(self) -> str:
        return f"<Agent {self.provider.name}>"

    def session(
        self,
        ws: Workspace,
        *,
        inbox: Inbox | None = None,
        sessions: Sessions | bool | None = None,
        toolset: Toolset | None = None,
        tools: Sequence[Tool] = (),
    ) -> Session:
        """A session driving ``ws``, which may already hold an agex
        conversation (it continues) or none (it starts one).
        ``sessions`` lets it delegate; ``toolset`` and ``tools`` shape
        the tools it offers. See :class:`Session`."""
        return Session(
            self, ws, inbox=inbox, sessions=sessions, toolset=toolset, tools=tools
        )

    def task(self, fn: Callable[..., T]) -> Task[T]:
        """A task: ``fn``'s signature and docstring, run by this agent on
        a world of its own (see :mod:`agex.task`). Use it as a
        decorator; a call is typed as ``fn``'s return type."""
        from .task import Task

        # the decorating code's names: a type defined in the same
        # function resolves under postponed annotations
        return Task(self, fn, names=dict(sys._getframe(1).f_locals))


def _session_inbox(ws: Workspace) -> Inbox:
    try:
        return ws.inbox()
    except NotSupportedError:
        return Inbox()


class Session:
    """An agent driving one workspace, turn by turn.

    ``say`` runs a turn and returns its :class:`Outcome`; ``asay`` is the
    same from a coroutine; ``stream`` starts a turn and hands back its
    events as they happen (a :class:`RunStream`). ``inbox`` takes notes
    mid-turn: each is delivered with the next tool result, in a user
    message after the round's results, where a model reads it as someone
    speaking rather than as a tool's output.

    By default a session reads its workspace's named inbox when the store
    supports one. Passing an inbox selects the queue the turn reads.
    A supplied helper that posts answers into an inbox must post to the
    same queue; omitting ``inbox`` adopts that helper's inbox.

    A turn is a task of its own, so it belongs to the session, not to
    whoever watches it: leaving a stream early stops watching, and the
    turn goes on to its end; ``cancel`` stops it. One turn runs at a
    time; ``running`` says whether one is.

    ``sessions`` lets the agent delegate, through the ``sessions`` tool:
    ``True`` builds a helper whose delegates are sessions of this same
    agent (:class:`~agex.delegation.Runner`), or pass a
    :class:`nontainer.sessions.Sessions` of your own. Answers that land
    mid-turn go out with the next tool result, as a note in ``inbox``
    does; one
    that lands between turns is waiting for the next, or for ``wake``,
    a turn that opens with what is waiting. A helper the session builds
    is built by its first turn and runs the delegates on that turn's
    loop (agex's own, for ``say``), so they share the parent's; a later
    turn on another loop is refused. ``close`` closes it.

    A turn ends ``completed``, ``cancelled``, ``failed`` (an error, or
    ``max_steps`` model calls) or ``interrupted`` (a provider error worth
    retrying, see :meth:`~agex.providers.Provider.transient`), which
    ``resume`` continues in place. A cancelled or failed turn keeps its
    work with a closing note, so the model remembers what it did; none
    of the endings raise.

    **Tools.** By default the session offers the workspace's own tools
    (nontainer's :class:`~nontainer.adapters.tools.Toolset`). An
    embedder shapes them with ``toolset``, a ``Toolset`` of its own (an
    app runtime for ``test_app``, primers, ``vision``), and ``tools``,
    tools of its own in the same shape, which is MCP's: a name, a
    description, a JSON Schema for the arguments, and a call returning
    a :class:`~nontainer.adapters.tools.ToolOutput`. One named like a
    tool the toolset offers replaces it. An embedder's toolset carries
    its own ``sessions`` tool, so it takes a built ``Sessions`` (for
    delivering answers), not ``sessions=True``.

    A workspace whose conversation another harness wrote is refused: the
    runs it holds are in that harness's format.
    """

    def __init__(
        self,
        agent: Agent,
        ws: Workspace,
        *,
        inbox: Inbox | None = None,
        sessions: Sessions | bool | None = None,
        toolset: Toolset | None = None,
        tools: Sequence[Tool] = (),
    ):
        if toolset is not None and sessions is True:
            raise ValueError(
                "a toolset of your own offers its own sessions tool, so pass "
                "the Sessions it delegates through, not sessions=True"
            )
        index = conversation.index_of(ws)
        if index is not None and index.harness != HARNESS:
            raise NotSupportedError(
                f"session {ws.session!r} holds a conversation {index.harness!r} "
                "wrote; agex reads only its own"
            )
        self.agent = agent
        self.ws = ws
        if inbox is None and isinstance(sessions, Sessions):
            inbox = sessions.inbox
        self.inbox = inbox if inbox is not None else _session_inbox(ws)
        self._own_toolset = toolset
        self._extra_tools = tuple(tools)
        # a helper the session builds is built by its first turn, on that
        # turn's loop; its loop is also the sign that closing it is the
        # session's to do
        self._runner: AsyncSessionRunner | None = None
        if sessions is True:
            from .delegation import Runner

            # made now, so a world that can't delegate is refused now
            self._runner = Runner(agent, ws)
        self._sessions_loop: asyncio.AbstractEventLoop | None = None
        self.sessions: Sessions | None = None
        """The helper the agent delegates through, if it can: one built
        for ``sessions=True`` exists from the first turn on."""
        self._use(sessions if isinstance(sessions, Sessions) else None)
        self.last: Outcome | None = None
        """The outcome of the last turn that ended."""
        self._in_flight: set[asyncio.Task[Outcome]] = set()
        self._cancel_requested = False
        self._cancel_reason: str | None = None
        self._live = False
        # when the running turn started, which tells its calls in the
        # toolset's call table from an earlier turn's
        self._turn_started: float | None = None
        # the running turn's scope in the toolset's call table, which a
        # stop closes at once
        self._turn_scope: str | None = None
        # the toolset call the turn has on a worker thread now
        self._worker: _Worker | None = None

    def __repr__(self) -> str:
        return f"<Session {self.ws.session!r} of {self.agent!r}>"

    @property
    def running(self) -> bool:
        """Whether a turn is running."""
        return any(not task.done() for task in self._in_flight)

    def _track(self, task: asyncio.Task[Outcome]) -> asyncio.Task[Outcome]:
        # asyncio keeps only weak references to tasks: a turn nobody
        # watches must still run to its end, so the session holds it
        self._in_flight.add(task)
        task.add_done_callback(self._settled)
        return task

    def _settled(self, task: asyncio.Task[Outcome]) -> None:
        self._in_flight.discard(task)
        if not task.cancelled() and task.exception() is not None:
            # retrieved here, so a turn nobody watched does not log
            # "exception was never retrieved"; the stored run says how
            # it ended
            _logger.debug("turn ended with %r", task.exception())

    def _use(self, sessions: Sessions | None) -> None:
        self.sessions = sessions
        self.toolset = (
            self._own_toolset
            if self._own_toolset is not None
            else Toolset(self.ws, vision=False, sessions=sessions)
        )
        own = {t.name: t for t in self.toolset.tools()}
        self._tools: dict[str, Tool] = dict(own)
        for tool in self._extra_tools:
            self._tools[tool.name] = tool  # one named like a built-in replaces it
        # A toolset that runs calls on forks holds the workspace only to
        # start and to land a call, so a stop waits for the call itself:
        # its own tools run on a worker thread as Tool.acall runs them,
        # watched (see _Worker). In place, a call holds the workspace
        # while it runs, and a stop waits for that.
        self._forking = self.toolset.calls == "fork"
        self._watched = {
            name
            for name, tool in own.items()
            if self._forking
            and self._tools[name] is tool
            and type(tool).acall is Tool.acall
        }
        self._specs = [ToolSpec.of(t) for t in self._tools.values()]
        # a model that takes no images is never sent one, the summaries
        # compaction asks it for included
        self._provider: Provider = (
            self.agent.provider
            if self.toolset.vision
            else _NoImages(self.agent.provider)
        )

    def _bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Ready a turn about to start on ``loop``: a helper the session
        builds is built here, on the loop its first turn runs on, so the
        delegates share the parent's loop and with it the provider's
        connections, which belong to the loop that opened them."""
        if self._runner is None:
            return
        if self._sessions_loop is None:
            self._use(Sessions(self.ws, self._runner, loop=loop, inbox=self.inbox))
            self._sessions_loop = loop
        elif loop is not self._sessions_loop:
            raise RuntimeError(
                "this session's delegates run on the event loop of its first "
                "turn, and this turn is on another; drive the session from one "
                "loop (say() runs on agex's own)"
            )

    def close(self) -> None:
        """Close the ``sessions`` helper the session built, which waits
        for its delegates' runs; one passed in is its owner's to close.
        From a coroutine, ``await aclose``."""
        loop = self._sessions_loop
        if loop is None or self.sessions is None:
            return
        try:
            here: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        if loop is here:
            self.sessions.close()  # refused while runs are pending: aclose
        else:
            asyncio.run_coroutine_threadsafe(self.sessions.aclose(), loop).result()

    async def aclose(self) -> None:
        """:meth:`close`, from a coroutine."""
        loop = self._sessions_loop
        if loop is None or self.sessions is None:
            return
        if loop is asyncio.get_running_loop():
            await self.sessions.aclose()
        else:
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(self.sessions.aclose(), loop)
            )

    # -- the stored conversation ---------------------------------------------------

    @property
    def runs(self) -> list[Run]:
        """The runs the workspace holds, oldest first."""
        kv = self.ws.provider.kv
        index = conversation.read_index(kv)
        if index is None:
            return []
        bodies = conversation.read_runs(kv, index.runs, index)
        return [load_run(bodies[rid]) for rid in index.runs if rid in bodies]

    def _system(self) -> Message:
        instructions = toolkit_instructions(
            self.ws,
            split=self.toolset.split,
            turn_commits=not self.ws.autocommit,
        )
        text = "\n\n".join(t for t in (self.agent.primer, instructions) if t)
        return Message(id="system", role="system", parts=(Text(text=text),))

    # -- where a run may end (a task's loop overrides these) ------------------------

    def _after_call(self, output: str, is_error: bool) -> tuple[str, bool]:
        """A tool call's result as the model will read it."""
        return output, is_error

    def _done(self) -> bool:
        """Whether the run is over once the call just made returns,
        leaving any calls after it in the same reply unrun."""
        return False

    def _on_stop(self, reply: Message) -> Message | str | None:
        """What follows a reply that calls no tool: ``None`` ends the run
        completed, a message is sent back to the model and the run goes
        on, and text fails the run, saying why."""
        return None

    # -- the front doors ------------------------------------------------------------

    def say(self, prompt: str, *, images: Sequence[Image] = ()) -> Outcome:
        """Run one turn on ``prompt``, with ``images`` beside it; its
        outcome. From a coroutine, ``await asay``."""
        return _block(self.asay(prompt, images=images), "session.asay")

    async def asay(self, prompt: str, *, images: Sequence[Image] = ()) -> Outcome:
        """Run one turn on ``prompt``, with ``images`` beside it; its
        outcome."""
        return await self.stream(prompt, images=images).wait()

    def resume(self) -> Outcome:
        """Continue the last turn in place, which an interruption cut
        short; its outcome. From a coroutine, ``await aresume``."""
        return _block(self.aresume(), "session.aresume")

    async def aresume(self) -> Outcome:
        """Continue the last turn in place; its outcome."""
        return await self.stream(resume=True).wait()

    def abandon(
        self, reason: str, *, status: Literal["cancelled", "failed"] = "failed"
    ) -> Run:
        """End the last turn, which an interruption cut short, without
        resuming it; the run as it now stands.

        A harness that stops resuming (its retries spent, or a stop
        pressed while it waited to try again) leaves an interrupted run
        that reads as resumable, with nothing saying it stopped. This
        ends it ``status`` instead, closed with a note saying ``reason``
        as a cancelled or failed run is, so the next turn's model reads
        that its work stopped there and is real.
        """
        if status not in ("cancelled", "failed"):
            raise ValueError(
                f"an abandoned run ends cancelled or failed, not {status!r}"
            )
        prior = self._last_interrupted()
        run = replace(
            prior,
            status=status,
            messages=(*prior.messages, closing_note(reason)),
            ended_at=time.time(),
        )
        turn = self.ws.turn(prior.run_id, resume=True, harness=HARNESS)
        turn.end(status, body=dump_run(run), message=reason)
        return run

    def wake(self) -> Outcome:
        """Run a woken turn: one with no prompt, which opens with what is
        waiting to be delivered (answers the ``sessions`` helper has
        landed, notes queued in ``inbox``); its outcome. From a
        coroutine, ``await awake``."""
        return _block(self.awake(), "session.awake")

    async def awake(self) -> Outcome:
        """:meth:`wake`, from a coroutine."""
        return await self.stream(wake=True).wait()

    def stream(
        self,
        prompt: str | None = None,
        *,
        images: Sequence[Image] = (),
        resume: bool = False,
        wake: bool = False,
    ) -> RunStream:
        """Start a turn when first iterated (or waited on), and hand back
        its events as they happen: a new turn on ``prompt``, with
        ``resume`` the last turn continued in place, or with ``wake`` a
        woken turn. When it ends, ``last`` holds the outcome.

        ``images`` go on the prompt's message, after its text, for a
        model that takes images (the toolset's ``vision``). One that
        takes none is sent the text alone, so a prompt that names its
        images should say so for it."""
        if (prompt is not None) + resume + wake != 1:
            raise ValueError("a turn takes a prompt, resumes the last one, or is woken")
        if images and prompt is None:
            raise ValueError("images go with a prompt")
        return RunStream(self, prompt, images=tuple(images), resume=resume, wake=wake)

    def cancel(self, reason: str | None = None) -> bool:
        """Stop the turn that is running; whether one was.

        The turn stops at the next point it can (between model calls and
        tool calls, or by interrupting the one in flight), and ends
        ``cancelled``: its work so far is kept, with a closing note. A
        tool running on its worker thread is interrupted too
        (``ws.runtime.interrupt()``): its code stops at its next loop
        iteration or function call, or at once on dud, though a single
        long blocking call still runs out, and the helpers its
        agent-defined tasks have running are cancelled. With a toolset
        that runs calls on forks (``Toolset(calls="fork")``), each call
        the turn started that still runs is killed through the toolset's
        call table instead, which interrupts it, and a call on a fork
        then lands nothing; the helpers of the code on its fork are
        cancelled too. The turn's scope in the call table closes at once,
        so a call still starting when the stop came runs nothing. Calls
        an earlier turn left running go on. The turn ends once the calls
        it stopped have. Safe to call from any thread.

        ``reason`` is why, in the closing note and the outcome's message
        (:data:`STOPPED` when none is given): the next turn's model
        reads it, and a model told only that its turn stopped guesses
        at why. When the turn is cancelled more than once before it
        stops, the first reason given is the one it keeps.
        """
        running = [task for task in self._in_flight if not task.done()]
        if not running:
            return False
        if reason is not None and self._cancel_reason is None:
            # the first reason given stands: a later cancel without one
            # (a caller only making sure the turn stops) says nothing new
            self._cancel_reason = reason
        self._cancel_requested = True
        self._stop_calls()
        try:
            here: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        for task in running:
            loop = task.get_loop()
            if here is loop:
                self._interrupt(task)
            else:
                loop.call_soon_threadsafe(self._interrupt, task)
        return True

    def _interrupt(self, task: asyncio.Task[Outcome]) -> None:
        """On the turn's own loop: interrupt what the turn is waiting on.
        A turn not yet live, or cancelling itself (from a tool, or a
        scripted clock), stops at its next check instead."""
        if self._live and task is not asyncio.current_task() and not task.done():
            task.cancel()

    def _check_cancel(self) -> None:
        if self._cancel_requested:
            raise asyncio.CancelledError()

    def _last_interrupted(self) -> Run:
        runs = self.runs
        if not runs or runs[-1].status != "interrupted":
            ended = f"ended {runs[-1].status}" if runs else "never ran"
            raise ValueError(
                f"there is no interrupted turn to resume: the last turn {ended}"
            )
        return runs[-1]

    async def _run(
        self,
        prompt: str | None,
        emit: Callable[[TurnEvent], None],
        *,
        images: tuple[Image, ...] = (),
        resume: bool = False,
        wake: bool = False,
    ) -> Outcome:
        """One turn, start to end: every event goes to ``emit`` as it
        happens, and the outcome comes back."""
        events: list[TurnEvent] = []

        def push(event: TurnEvent) -> None:
            events.append(event)
            emit(event)

        if resume:
            prior = self._last_interrupted()
            run_id = prior.run_id
            started = prior.started_at or time.time()
            messages = list(prior.messages)
            summaries = prior.compaction
            earlier = [run.messages for run in self.runs[:-1]]
        else:
            run_id = new_id()
            started = time.time()
            # a woken turn's message is what is waiting, read once the
            # turn is open
            seen = images if self.toolset.vision else ()
            messages = (
                []
                if wake
                else [
                    Message(
                        id=new_id(),
                        role="user",
                        parts=(Text(text=prompt or ""), *seen),
                    )
                ]
            )
            summaries = None
            earlier = [run.messages for run in self.runs]
        system = self._system()
        status: RunStatus = "completed"
        message: str | None = None
        text = ""
        external: BaseException | None = None
        calls: list[ToolCall] = []
        results: list[ToolResult] = []
        # the round's notes, delivered as its results landed: they go to
        # the model in a message after the round's tool results
        held: list[str] = []
        held_notes: list[Note] = []
        # the ToolEnded a call still owes the stream: cut_off until the
        # tool returns, its own output once it has
        unended: ToolEnded | None = None
        # the call running now, whose result is cut_off if the turn ends
        cutting: ToolCall | None = None
        in_request = False
        # a delegate's answer is put in the session's inbox as it lands, so
        # the turn delivers it with the rest
        turn = self.ws.turn(run_id, resume=resume, inbox=self.inbox, harness=HARNESS)
        self._turn_started = started
        self._turn_scope = turn.scope
        self._live = True
        # the turn runs as a task of its own, so this is the turn's alone
        _TURN_LOOP.set(asyncio.get_running_loop())
        try:
            push(RunStarted(run_id=run_id))
            if not resume:
                vision = self.toolset.vision
                opening = await turn.aopening(vision=vision, woken=wake)
                if opening or wake:
                    # Keep the person's prompt separate and last. An ordinary
                    # turn takes only notes held for a turn boundary.
                    messages.insert(
                        0, _notes_message([opening or WOKEN], turn.opened, vision)
                    )
            # every model call counts against max_steps, summaries too
            made = 0
            # the tool calls this run has made, a resumed run's before
            # it stopped among them
            limit = self.agent.max_tool_calls
            spent = sum(isinstance(p, ToolCall) for m in messages for p in m.parts)
            # whether the model has been told its tool calls are spent
            told = limit is not None and any(
                m.role == "user" and m.text == _notice(limit) for m in messages
            )
            while made < self.agent.max_steps:
                self._check_cancel()
                reply: Message | None = None
                in_request = True
                prepared = await compaction.request(
                    self.ws,
                    self.agent.compaction,
                    self._provider,
                    self._specs,
                    self.agent.settings,
                    system,
                    earlier,
                    messages,
                    push,
                    spare=self.agent.max_steps - made - 1,
                )
                made += prepared.calls + 1
                if prepared.usage is not None:
                    summaries = (
                        prepared.usage
                        if summaries is None
                        else summaries + prepared.usage
                    )
                fold = prepared.fold
                # a reply to a request that carried the notice
                after_notice = told
                # the notes delivered so far go out with this request
                turn.sending()
                async for event in self._provider.stream(
                    prepared.messages, self._specs, self.agent.settings
                ):
                    self._check_cancel()
                    if isinstance(event, Reply):
                        reply = event.message
                    else:
                        push(event)
                in_request = False
                if reply is None:
                    raise RuntimeError("the provider's stream ended without a reply")
                if fold is not None:
                    reply = replace(reply, fold=fold)
                messages.append(reply)
                if reply.usage is not None:
                    push(
                        Usage(
                            input_tokens=reply.usage.input_tokens,
                            cached_tokens=reply.usage.cache_read_tokens,
                        )
                    )
                calls = [p for p in reply.parts if isinstance(p, ToolCall)]
                if not calls:
                    text = reply.text
                    after = self._on_stop(reply)
                    if isinstance(after, Message):
                        messages.append(after)
                        continue
                    if after is not None:
                        status, message = "failed", after
                    break
                results = []
                done = False
                for call in calls:
                    self._check_cancel()
                    push(
                        ToolStarted(
                            call_id=call.call_id, name=call.name, args=dict(call.args)
                        )
                    )
                    unended = ToolEnded(
                        call_id=call.call_id,
                        name=call.name,
                        result="",  # cut_off, if the turn ends in the call
                        is_error=True,
                    )
                    cutting = call
                    if limit is not None and spent >= limit:
                        called = ToolOutput(
                            text=f"not run: {limit_reached(limit)}", is_error=True
                        )
                    else:
                        spent += 1
                        called = await self._call(call)
                    output, is_error = self._after_call(called.text, called.is_error)
                    cutting = None
                    # the tool ran, and may have changed the workspace: its
                    # result stands from here, however the turn ends
                    unended = ToolEnded(
                        call_id=call.call_id,
                        name=call.name,
                        result=output,
                        is_error=is_error,
                    )
                    results.append(
                        ToolResult(
                            call_id=call.call_id,
                            name=call.name,
                            content=output,
                            is_error=is_error,
                            # what the model was sent: a model that takes
                            # no images saw none
                            images=_images(called) if self.toolset.vision else (),
                        )
                    )
                    done = self._done()
                    if not done:
                        # the model reads them only once the round ends:
                        # until then the turn counts them unsent, and they
                        # detach the round's next call
                        noted, notes = await turn.adeliver(vision=self.toolset.vision)
                        if notes:
                            push(_delivered(notes))
                            held.append(noted)
                            held_notes.extend(notes)
                    push(unended)
                    unended = None
                    if done:
                        break
                if done:
                    # the calls left in ``calls`` get their results as the
                    # run ends, as a cut-short run's do
                    break
                if after_notice:
                    # none of them ran; the run ends with their results
                    status = "failed"
                    message = (
                        f"the model kept calling tools past its {limit} tool calls"
                    )
                    break
                messages.append(Message(id=new_id(), role="tool", parts=tuple(results)))
                if held:
                    messages.append(
                        _notes_message(held, held_notes, self.toolset.vision)
                    )
                    held, held_notes = [], []
                calls = []
                if limit is not None and spent >= limit and not told:
                    # a message of the user's, not a tool's result: models
                    # read a tool's output as data, and carry on
                    messages.append(
                        Message(
                            id=new_id(), role="user", parts=(Text(text=_notice(limit)),)
                        )
                    )
                    told = True
            else:
                status = "failed"
                message = (
                    f"the model made {self.agent.max_steps} calls without "
                    "finishing the turn"
                )
        except asyncio.CancelledError as exc:
            status = "cancelled"
            if self._cancel_requested:
                message = self._cancel_reason or STOPPED
                # a stop asked for is handled here, so the task ends with
                # the outcome rather than cancelled (3.11+ counts requests)
                uncancel = getattr(asyncio.current_task(), "uncancel", None)
                if uncancel is not None:
                    uncancel()
            else:
                message = "cancelled"
                external = exc
        except Exception as exc:  # noqa: BLE001 - the outcome says how it ended
            transient = in_request and self._provider.transient(exc)
            status = "interrupted" if transient else "failed"
            describe = getattr(self._provider, "describe", None)
            message = (
                in_request and describe is not None and describe(exc)
            ) or _describe(exc)
            if not in_request:
                _logger.warning("turn %s failed", run_id, exc_info=True)
        except BaseException as exc:
            status, message, external = "cancelled", _describe(exc), exc
        finally:
            self._live = False
            if turn.open:
                if status == "cancelled" and (unended is not None or self._forking):
                    # Off the loop: a call may be waiting on it (a host
                    # object scheduling work here) and could not end
                    # while the loop waited for it. A cancel from outside
                    # has been delivered, so awaiting here works too,
                    # unless the turn is cancelled again. With calls on
                    # forks, one an earlier round left running (detached)
                    # is stopped too, whatever the turn was doing.
                    worker = self._worker if unended is not None else None
                    try:
                        await asyncio.to_thread(self._end_calls, worker)
                    except asyncio.CancelledError:
                        # ending the turn waits for a call in place, and
                        # a killed forked call lands nothing
                        pass
                note = message or status
                if unended is not None and cutting is not None:
                    unended = replace(unended, result=cut_off(note))
                if unended is not None:
                    push(unended)
                if calls:
                    # every tool call needs its result, or the next request
                    # is refused: the ones the turn never answered say so
                    answered = {r.call_id for r in results}
                    cut = cutting.call_id if cutting is not None else None
                    left = [
                        ToolResult(
                            call_id=c.call_id,
                            name=c.name,
                            content=cut_off(note)
                            if c.call_id == cut
                            else unanswered(note),
                            is_error=True,
                        )
                        for c in calls
                        if c.call_id not in answered
                    ]
                    messages.append(
                        Message(id=new_id(), role="tool", parts=(*results, *left))
                    )
                    if held:
                        # delivered: the stored run keeps them, as the
                        # turn's end settles them
                        messages.append(
                            _notes_message(held, held_notes, self.toolset.vision)
                        )
                if status in ("cancelled", "failed"):
                    messages.append(closing_note(note))
                run = Run(
                    run_id=run_id,
                    status=status,
                    messages=tuple(messages),
                    started_at=started,
                    ended_at=time.time(),
                    compaction=summaries,
                )
                turn.end(status, body=dump_run(run), message=message)
        push(RunEnded(status=status, message=message))
        self.last = Outcome(
            status=status,
            text=text,
            run_id=run_id,
            head=self.ws.head,
            events=tuple(events),
            message=message,
        )
        if external is not None:
            raise external
        return self.last

    # -- the loop's parts -----------------------------------------------------------

    async def _call(self, call: ToolCall) -> ToolOutput:
        """What the tool returned. A tool the model made up, arguments
        that do not fit, or a tool that raises is a failed call the
        model reads, not an error out of the turn."""
        if call.argument_error is not None:
            return ToolOutput(text=call.argument_error, is_error=True)
        tool = self._tools.get(call.name)
        if tool is None:
            known = ", ".join(sorted(self._tools))
            return ToolOutput(
                text=f"there is no tool named {call.name!r}; the tools are {known}",
                is_error=True,
            )
        try:
            if call.name in self._watched:
                worker = self._worker = _Worker()
                return await asyncio.to_thread(worker.run, tool.call, dict(call.args))
            return await tool.acall(**call.args)
        except Exception as exc:  # noqa: BLE001 - the model reads it
            return ToolOutput(text=f"{type(exc).__name__}: {exc}", is_error=True)

    # -- stopping the turn's calls --------------------------------------------------

    def _turn_calls(self) -> list[Call]:
        """With a toolset that runs calls on forks, the calls the running
        turn started that still run: the one it waits on, any that came
        back early (detached) and ran on, and one run in place there (a
        ws-git command). Calls an earlier turn left running go on. None
        with a toolset that runs calls in place.

        A delegate's run is a row too, but not one of these: it works on
        a branch of its own, so the turn's end need not wait for it, and
        the turn's end stops it (a turn that ends cancelled stops every
        call of its scope in the call table)."""
        since = self._turn_started
        if not self._forking or since is None:
            return []
        try:
            calls = self.toolset.call_table.calls()
        except Exception:  # noqa: BLE001 - a table that can't be read stops nothing
            _logger.warning("the call table could not be read", exc_info=True)
            return []
        return [
            c for c in calls if c.running and c.started >= since and c.child is None
        ]

    def _stop_calls(self) -> list[Call]:
        """Stop what the turn's tool calls have going; the calls killed.

        The code running in the workspace is interrupted
        (``ws.runtime.interrupt()``), which reaches no call on a fork.
        With a toolset that runs calls on forks, the turn's scope in the
        toolset's call table closes too, stopping the calls on forks in
        it, so a call whose row wasn't in yet is refused when it gets
        there rather than run, and land, after the stop. Each call the
        turn started that still runs is then killed through the table,
        which interrupts it until it ends, and a call on a fork lands
        nothing. The delegates the turn asked run on until its end,
        which stops them, and the agent hears of each in a note. Calls
        an earlier turn left running go on. Either way the helpers the
        agent-defined tasks of that code run, which aren't that code,
        are cancelled, those of the code on the forks included. Safe
        from any thread."""
        from .code_tasks import cancel_tasks

        self.ws.runtime.interrupt()
        if not self._forking:
            cancel_tasks(self.ws)
            return []
        scope = self._turn_scope
        if scope is not None:
            try:
                self.toolset.call_table.cancel(scopes=[scope], stop="forked")
            except Exception:  # noqa: BLE001 - the kills below still stop
                _logger.warning("the turn's scope could not be closed", exc_info=True)
        calls = self._turn_calls()
        for call in calls:
            try:
                self.toolset.call_table.kill(call.id)
            except Exception:  # noqa: BLE001 - the rest still stop
                _logger.warning("call %s could not be stopped", call.id, exc_info=True)
        # After the kills: a call a cancelled helper lets go of must find
        # itself killed when it ends, or its change lands.
        cancel_tasks(self.ws, forks=[c.fork for c in calls if c.fork is not None])
        return calls

    def _interrupt_code(self, forks: list[str]) -> None:
        """Interrupt the code running in the workspace again, and cancel
        the helpers the agent-defined tasks of that code and of the code
        on ``forks`` run: a call that had not reached its sandbox when
        the stop came would otherwise run to its end, and a helper
        registered after the last sweep holds its call open, which an
        interrupt of the fork's sandbox does not reach."""
        from .code_tasks import cancel_tasks

        self.ws.runtime.interrupt()
        cancel_tasks(self.ws, forks=forks)

    def _end_calls(self, worker: _Worker | None) -> None:
        """Stop what a stopped turn's tool calls have going, and wait for
        them to end: the call the turn was cut off in (``worker``), code
        holding the workspace, and every call the turn started that the
        toolset's call table kills. Ending the turn needs the workspace,
        and a forked call left running would land its change after the
        turn ended.

        The table's calls are stopped once: the turn's scope is closed,
        so none of its calls starts after, and the table interrupts a
        killed call until it ends. Between waits the helpers of the
        workspace's code and of the killed calls' forks are cancelled
        again, until every one of those calls has ended, and until the
        cut-off call returns and the workspace is free its code is
        interrupted again too."""
        from .code_tasks import cancel_tasks

        killed = self._stop_calls()
        forks = [c.fork for c in killed if c.fork is not None]
        while worker is not None and not worker.settle(_STOP_EVERY):
            self._interrupt_code(forks)
        while not self.ws.lock.acquire(timeout=_STOP_EVERY):
            self._interrupt_code(forks)
        self.ws.lock.release()
        for call in killed:
            while True:
                try:
                    if not self.toolset.call_table.wait(call.id, _STOP_EVERY).running:
                        break
                except KeyError:
                    break  # no longer kept: it ended
                # the workspace is free by now: only a helper can hold it
                cancel_tasks(self.ws, forks=forks)


class _Worker:
    """A toolset call on its worker thread, as a stop sees it: not yet
    started there, running, or returned. A stop waits for a call that
    started, and keeps one that hasn't from starting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = False
        self._abandoned = False
        self._returned = threading.Event()

    def run(
        self, call: Callable[..., ToolOutput], arguments: dict[str, Any]
    ) -> ToolOutput:
        """``call(**arguments)``, on the worker thread, unless the turn
        stopped waiting for it before it started."""
        with self._lock:
            if self._abandoned:
                return ToolOutput(text=f"not run: {STOPPED}", is_error=True)
            self._started = True
        try:
            return call(**arguments)
        finally:
            self._returned.set()

    def settle(self, timeout: float) -> bool:
        """Whether the call is done with its thread within ``timeout``
        seconds: it has returned, or it had not started and now never
        will."""
        with self._lock:
            if not self._started:
                self._abandoned = True
                return True
        return self._returned.wait(timeout)


_END: Any = object()


class RunStream:
    """One turn's events, as they happen.

    The turn is a task of its own, started by the first iteration or by
    :meth:`wait`. Iterating watches it: leaving early stops watching,
    and the turn goes on to its end, landing its commit as usual. An
    error that ended the turn is raised to whoever iterates or waits.
    """

    def __init__(
        self,
        session: Session,
        prompt: str | None,
        *,
        images: tuple[Image, ...] = (),
        resume: bool = False,
        wake: bool = False,
    ) -> None:
        self._session = session
        self._prompt = prompt
        self._images = images
        self._resume = resume
        self._wake = wake
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task: asyncio.Task[Outcome] | None = None

    def _start(self) -> asyncio.Task[Outcome]:
        if self._task is None:
            session = self._session
            loop = asyncio.get_running_loop()
            session._bind(loop)
            session._cancel_requested = False
            session._cancel_reason = None
            # until the turn has started, none of the calls running are
            # its own: a cancel before then stops no earlier turn's
            session._turn_started = None
            session._turn_scope = None
            session._worker = None
            task = loop.create_task(
                session._run(
                    self._prompt,
                    self._queue.put_nowait,
                    images=self._images,
                    resume=self._resume,
                    wake=self._wake,
                )
            )
            # the end of the stream, however the task ends: even cancelled
            # before it ran a line
            task.add_done_callback(lambda _: self._queue.put_nowait(_END))
            self._task = session._track(task)
        return self._task

    @property
    def outcome(self) -> Outcome | None:
        """The turn's outcome, once it has ended."""
        task = self._task
        if task is None or not task.done() or task.cancelled():
            return None
        return task.result() if task.exception() is None else None

    def __aiter__(self) -> RunStream:
        return self

    async def __anext__(self) -> TurnEvent:
        task = self._start()
        item = await self._queue.get()
        if item is _END:
            self._queue.put_nowait(_END)  # every later call ends too
            error = None if task.cancelled() else task.exception()
            if error is not None:
                raise error
            raise StopAsyncIteration
        return item

    async def wait(self) -> Outcome:
        """Run the turn to its end, if it is not running already, and
        return its outcome. A waiter that is cancelled leaves the turn
        running."""
        return await asyncio.shield(self._start())
