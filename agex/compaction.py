"""Compaction: agex folds its own conversations, within a run as well.

nontainer owns the record of a fold and its rules (``nontainer.
compaction``, ``docs/compaction.md`` there): a :class:`~nontainer.
compaction.Fold` in the workspace's ``__compaction__/`` plane, in force
while the message it ends at is in the history, taken back by a rewind,
carried by a full fork, and never in a stored run. How a loop folds is
its own, and this is agex's:

- **What the model is sent.** The fold in force replaces every message
  up to its anchor with the summary pair (``summary_message`` and
  ``ACK``). When the anchor is inside a run, its opening messages
  (any held notes and the person's prompt, or a task's brief) follow
  the pair so the model always has the request it is working on.
  Everything after the anchor is sent as it is,
  but for the reasoning in a reply made under another fold.
- **Reasoning across a fold.** Providers bind reasoning to the exact
  request it was written for (Claude checks each thinking block's
  signature against it), so a reply's reasoning is sent only while the
  fold its request had (``Message.fold``) is the one in force. A reply
  made under another fold, or under none, is sent without its
  reasoning, and without the item ids of its other parts, which some
  providers pair with that reasoning (OpenAI refuses a stored call
  whose reasoning item is missing).
- **When it folds.** Before each model call, when the agent has a
  :class:`~nontainer.compaction.Policy` and the request would reach its
  budget. A request is measured from the provider's report for the
  latest reply, adjusted for any change of fold since (each reply says
  which fold its request had, ``Message.fold``), plus an estimate for
  what came after it.
- **What a fold covers.** Everything before the latest step of the run
  in progress: the earlier runs, and the run's own earlier steps, so a
  long task folds within its run. A fold ends at a tool result or at the
  end of an earlier run, never between a tool call and its result.
- **Who writes the summary.** The agent's own model, sent the request
  it was about to be sent up to the fold's end, the same tools, and the
  instruction to summarise: almost all of that is in the provider's
  cache. A reply with no text, or a request that fails, falls back to a
  transcript with tool output cut down, in chunks when even that is too
  large, sent without tools. Summary calls count against the agent's
  ``max_steps`` (a fold is made only with a call to spare for the
  request after it), and their usage is streamed and stored with the
  run (``Run.compaction``).

The budget should sit well above what no fold can take out (the system
prompt, the tools, the opening message): a request still over it after
a fold folds again at the next step, a summary call each time.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from nontainer import Workspace
from nontainer.compaction import (
    ACK,
    MARK,
    Fold,
    Item,
    Policy,
    chunks,
    estimate_tokens,
    folds,
    in_force,
    record,
    reduce,
    summary_message,
    summary_request,
    transcript,
)
from nontainer.turns import Compacted, TurnEvent
from nontainer.turns import Usage as UsageEvent

from .providers import Provider, Reply, Settings, ToolSpec
from .record import Image, Message, Text, Thinking, ToolCall, ToolResult, Usage, new_id

__all__ = ["Prepared", "request"]

_SUMMARY_ID = MARK + "summary:"
_ACK_ID = MARK + "ack:"


@dataclass(frozen=True)
class _Seq:
    """The conversation as one sequence: the earlier runs' messages,
    then the run in progress's, each with the index of its run."""

    messages: list[Message]
    runs: list[int]
    current: int

    @classmethod
    def of(
        cls, earlier: Sequence[Sequence[Message]], current: Sequence[Message]
    ) -> _Seq:
        messages: list[Message] = []
        runs: list[int] = []
        for n, run in enumerate(earlier):
            messages.extend(run)
            runs.extend([n] * len(run))
        messages.extend(current)
        runs.extend([len(earlier)] * len(current))
        return cls(messages, runs, len(earlier))

    def index(self, message_id: str | None) -> int | None:
        if message_id is None:
            return None
        return next(
            (i for i, m in enumerate(self.messages) if m.id == message_id), None
        )

    def removed(self, anchor: str | None) -> set[int]:
        """What a fold ending at ``anchor`` keeps out of a request: every
        message up to it, but the opening messages of a run it ends
        inside."""
        end = self.index(anchor)
        if end is None:
            return set()
        run = [i for i, r in enumerate(self.runs) if r == self.runs[end]]
        removed = set(range(end + 1))
        if end != run[-1]:
            # Held notes can precede the prompt. Later notes between
            # tool calls belong to the steps being summarized.
            for i in run:
                if self.messages[i].role != "user":
                    break
                removed.discard(i)
        return removed

    def cut(self) -> int | None:
        """Where a new fold would end: the latest tool result before the
        run's latest step, else the end of the earlier runs."""
        current = [i for i, r in enumerate(self.runs) if r == self.current]
        replies = [i for i in current if self.messages[i].role == "assistant"]
        latest = replies[-1] if replies else None
        steps = [
            i
            for i in current[1:]
            if self.messages[i].role == "tool" and (latest is None or i < latest)
        ]
        if steps:
            return steps[-1]
        earlier = [i for i, r in enumerate(self.runs) if r != self.current]
        return earlier[-1] if earlier else None


def _pair(fold: Fold) -> list[Message]:
    return [
        Message(
            id=_SUMMARY_ID + fold.through,
            role="user",
            parts=(Text(text=summary_message(fold.summary)),),
        ),
        Message(id=_ACK_ID + fold.through, role="assistant", parts=(Text(text=ACK),)),
    ]


def _settled(message: Message, anchor: str | None) -> Message | None:
    """``message`` as it can be sent with the fold ending at ``anchor``
    in force: a reply made under another fold without its reasoning or
    its parts' item ids; ``None`` when nothing else is left of it."""
    if message.role != "assistant" or message.fold == anchor:
        return message
    parts = tuple(
        replace(p, id=None) if isinstance(p, (Text, ToolCall)) else p
        for p in message.parts
        if not isinstance(p, Thinking)
    )
    if not parts:
        return None
    if parts == message.parts:
        return message
    return replace(message, parts=parts)


def _view(seq: _Seq, fold: Fold | None, upto: int | None = None) -> list[Message]:
    """What the model is sent of the conversation with ``fold`` in force,
    up to message ``upto`` when given."""
    anchor = fold.through if fold else None
    removed = seq.removed(anchor)
    kept = [
        settled
        for i, m in enumerate(seq.messages)
        if i not in removed
        and (upto is None or i <= upto)
        and (settled := _settled(m, anchor)) is not None
    ]
    return (_pair(fold) if fold else []) + kept


def _text(message: Message) -> str:
    parts = []
    for part in message.parts:
        if isinstance(part, (Text, Thinking)):
            parts.append(part.text)
        elif isinstance(part, ToolCall):
            parts.append(
                json.dumps({"name": part.name, "args": part.args}, default=str)
            )
        elif isinstance(part, ToolResult):
            parts.append(part.content)
    return "\n".join(parts)


#: The least one image is taken to cost in a request, in tokens: about
#: the most Claude charges for one (it scales an image down to fit, and
#: charges by area), and what an image of a size its header doesn't give
#: is taken at. Text alone would leave every screenshot sent since the
#: last reported reply out of the request's size.
IMAGE_TOKENS = 1_600

#: Gemini tiles an image past 384 pixels into squares of this side, at
#: ``_GEMINI_TILE_TOKENS`` each: for a large screenshot (an ``hd`` or a
#: sized viewport) more than Claude's most.
_GEMINI_TILE = 768
_GEMINI_TILE_TOKENS = 258

#: How much of an image's base64 is read for its size: its header, and
#: for a JPEG the segments before its frame.
_HEADER_CHARS = 1 << 18


def image_size(data: bytes) -> tuple[int, int] | None:
    """An image's width and height, from its header: PNG, GIF, JPEG or
    WebP; ``None`` for anything else, or a header cut short."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        return int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        kind = data[12:16]
        if kind == b"VP8 ":
            width = int.from_bytes(data[26:28], "little") & 0x3FFF
            return width, int.from_bytes(data[28:30], "little") & 0x3FFF
        if kind == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if kind == b"VP8X":
            width = int.from_bytes(data[24:27], "little") + 1
            return width, int.from_bytes(data[27:30], "little") + 1
        return None
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 <= len(data) and data[i] == 0xFF:
            marker = data[i + 1]
            if marker == 0xFF:  # fill byte
                i += 1
                continue
            if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # no length
                i += 2
                continue
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                height = int.from_bytes(data[i + 5 : i + 7], "big")
                return int.from_bytes(data[i + 7 : i + 9], "big"), height
            i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
        return None
    return None


def image_tokens(image: Image) -> int:
    """What ``image`` is taken to cost in a request: the more of Claude's
    most and Gemini's tiles for its size. OpenAI's tile models charge
    less; its patch models (the mini and nano ones) somewhat more for a
    large image."""
    head = image.data[:_HEADER_CHARS]
    try:
        size = image_size(base64.b64decode(head[: len(head) - len(head) % 4]))
    except ValueError:  # not base64: nothing to read a size from
        size = None
    if size is None:
        return IMAGE_TOKENS
    width, height = size
    tiles = -(-width // _GEMINI_TILE) * -(-height // _GEMINI_TILE)
    return max(IMAGE_TOKENS, _GEMINI_TILE_TOKENS * tiles)


def _image_cost(message: Message) -> int:
    return sum(
        image_tokens(image)
        for p in message.parts
        for image in (p.images if isinstance(p, ToolResult) else (p,))
        if isinstance(image, Image)
    )


def _size(messages: Sequence[Message]) -> int:
    return sum(estimate_tokens(_text(m)) + 4 + _image_cost(m) for m in messages)


def _measure(
    seq: _Seq,
    fold: Fold | None,
    recorded: Sequence[Fold],
    system: Message,
    specs: Sequence[ToolSpec],
) -> int:
    """The size, in tokens, of the request ``fold`` gives: the
    provider's report for the latest reply, adjusted for the fold its
    request had and this one has, plus an estimate for the messages
    from that reply on; all estimated when no reply reported one."""
    latest = next(
        (
            i
            for i in range(len(seq.messages) - 1, -1, -1)
            if seq.messages[i].role == "assistant"
            and seq.messages[i].usage is not None
            and seq.messages[i].usage.input_tokens  # type: ignore[union-attr]
        ),
        None,
    )
    if latest is None:
        tools = json.dumps([s.parameters for s in specs], default=str)
        return _size([system, *_view(seq, fold)]) + estimate_tokens(tools)
    reply = seq.messages[latest]
    assert reply.usage is not None
    then = next((f for f in reversed(recorded) if f.through == reply.fold), None)
    gone_then = {i for i in seq.removed(reply.fold) if i < latest}
    gone_now = seq.removed(fold.through if fold else None)
    msgs = seq.messages
    size = reply.usage.input_tokens + _size(msgs[latest:])
    size -= _size([msgs[i] for i in sorted(gone_now - gone_then)])
    size += _size([msgs[i] for i in sorted(gone_then - gone_now)])
    size += _size(_pair(fold) if fold else []) - _size(_pair(then) if then else [])
    return max(size, 0)


def _items(messages: Sequence[Message]) -> list[Item]:
    items = []
    for m in messages:
        for part in m.parts:
            if isinstance(part, Text) and part.text:
                items.append(Item(m.role, part.text))
            elif isinstance(part, ToolCall):
                text = json.dumps({"name": part.name, "args": part.args}, default=str)
                items.append(Item(m.role, text, "tool_call"))
            elif isinstance(part, ToolResult):
                items.append(Item(m.role, part.content, "tool_result"))
    return items


class _Calls:
    """The summary calls a fold may make: at most ``spare``, each one's
    usage emitted as it ends and added up."""

    def __init__(
        self,
        provider: Provider,
        settings: Settings,
        spare: int,
        emit: Callable[[TurnEvent], None],
    ) -> None:
        self.provider = provider
        self.settings = settings
        self.spare = spare
        self.emit = emit
        self.made = 0
        self.usage: Usage | None = None

    async def reply(
        self, messages: Sequence[Message], specs: Sequence[ToolSpec]
    ) -> str:
        """The text of the model's reply to ``messages``; ``_Spent``
        when no call is left."""
        if self.made >= self.spare:
            raise _Spent
        self.made += 1
        async for event in self.provider.stream(messages, specs, self.settings):
            if isinstance(event, Reply):
                usage = event.message.usage
                if usage is not None:
                    self.usage = usage if self.usage is None else self.usage + usage
                    self.emit(
                        UsageEvent(
                            input_tokens=usage.input_tokens,
                            cached_tokens=usage.cache_read_tokens,
                        )
                    )
                return event.message.text.strip()
        return ""


class _Spent(Exception):
    """No model call is left for a summary."""


def _user(text: str) -> Message:
    return Message(id=new_id(), role="user", parts=(Text(text=text),))


async def _summarize(
    calls: _Calls,
    policy: Policy,
    specs: Sequence[ToolSpec],
    system: Message,
    prefix: list[Message],
    size: int,
) -> str:
    """The summary of ``prefix``, or ``""`` when none could be written
    within the calls left."""
    ask = _user(summary_request())
    if policy.fits(size + estimate_tokens(summary_request())):
        try:
            text = await calls.reply([system, *prefix, ask], specs)
        except _Spent:
            return ""
        except Exception:  # noqa: BLE001 - the reduced path is the answer
            text = ""
        if text:
            return text
    room = (policy.window or policy.budget) // 2
    parts = chunks(reduce(_items(prefix)), room)
    summary: str | None = None
    for n, part in enumerate(parts, 1):
        label = None if len(parts) == 1 else f"part {n} of {len(parts)}"
        text = summary_request(transcript(part), prior=summary, part=label)
        try:
            summary = await calls.reply([_user(text)], ()) or summary
        except Exception:  # noqa: BLE001 - no fold this time
            return ""
    return summary or ""


@dataclass(frozen=True)
class Prepared:
    """The request for the next model call, and what preparing it took:
    the anchor of the fold in force in it (``None``: none is), which the
    reply carries as its ``fold``, and the summary calls made, with
    their usage summed (``None``: none was reported)."""

    messages: list[Message]
    fold: str | None
    calls: int = 0
    usage: Usage | None = None


async def request(
    ws: Workspace,
    policy: Policy | None,
    provider: Provider,
    specs: Sequence[ToolSpec],
    settings: Settings,
    system: Message,
    earlier: Sequence[Sequence[Message]],
    current: Sequence[Message],
    emit: Callable[[TurnEvent], None],
    *,
    spare: int,
) -> Prepared:
    """The request for the next model call. Over the budget, it folds
    first, the summary written in at most ``spare`` model calls (none
    folds when they don't suffice): the fold is recorded in ``ws``
    (landing with the turn's commit) and emitted as ``Compacted``."""
    calls = _Calls(provider, settings, spare, emit)
    seq = _Seq.of(earlier, current)
    recorded = folds(ws)
    fold = in_force(recorded, [m.id for m in seq.messages])
    if policy is not None:
        size = _measure(seq, fold, recorded, system, specs)
        end = seq.cut()
        start = seq.index(fold.through) if fold else None
        if policy.due(size) and end is not None and (start is None or end > start):
            prefix = _view(seq, fold, upto=end)
            summary = await _summarize(calls, policy, specs, system, prefix, size)
            if summary:
                gone = seq.removed(seq.messages[end].id)
                new = Fold(
                    through=seq.messages[end].id,
                    summary=summary,
                    runs=len({seq.runs[i] for i in gone}),
                    tokens_before=size,
                    model=provider.name,
                )
                new = Fold(
                    **{
                        **new.to_dict(),
                        "tokens_after": _measure(
                            seq, new, [*recorded, new], system, specs
                        ),
                    }
                )
                record(ws, new)
                emit(Compacted.of(new))
                fold = new
    return Prepared(
        messages=[system, *_view(seq, fold)],
        fold=fold.through if fold else None,
        calls=calls.made,
        usage=calls.usage,
    )
