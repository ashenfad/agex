"""agex's own folding: past its budget, a conversation is folded into a
summary in what the model is sent, within a run as well, and recorded
as nontainer's fold records. nontainer's harness corpus checks the
record and its rules (tests/test_conformance.py); these check what agex
decides."""

from dataclasses import replace

import pytest
from nontainer import Store
from nontainer.compaction import Policy, folds
from nontainer.conformance.corpus import ModelStep, calls, says, summarizes
from pydantic_ai import messages as pai

from agex import Agent
from agex.providers.scripted import ScriptedProvider

BUDGET = 1000
SUMMARY = "SUMMARY: the first of two steps has run."


@pytest.fixture
def ws():
    with Store(memory=True) as store:
        ws = store.open("main")
        yield ws
        ws.close()


def python(code: str, tokens: int = 0) -> ModelStep:
    return replace(calls("run_python", code=code), input_tokens=tokens)


def texts(request: list[pai.ModelMessage]) -> str:
    return "\n".join(
        str(part.content)
        for message in request
        for part in message.parts
        if getattr(part, "content", None) is not None
    )


def agent(*steps: ModelStep, budget: int | None = BUDGET):
    provider = ScriptedProvider(list(steps))
    policy = None if budget is None else Policy(budget=budget)
    return Agent(provider, compaction=policy), provider


# the run's first two steps; the second's request reports it over budget
STEPS = (
    python("print('FIRST-OUTPUT')", tokens=100),
    python("print('SECOND-OUTPUT')", tokens=5 * BUDGET),
)


def test_a_run_over_budget_folds_its_earlier_steps(ws):
    """The fold covers the run's steps before its latest one; the
    request after it carries the summary, the run's opening message
    again, and the latest step as it is."""
    a, provider = agent(*STEPS, summarizes(SUMMARY), says("done"))
    out = a.session(ws).say("Do the work in two steps.")
    assert out.status == "completed"
    assert [e.kind for e in out.events].count("Compacted") == 1
    (fold,) = folds(ws)
    # the event carries what the fold's record holds, for a transcript
    (event,) = [e for e in out.events if e.kind == "Compacted"]
    assert (event.summary, event.tokens_before, event.tokens_after) == (
        fold.summary,
        fold.tokens_before,
        fold.tokens_after,
    )
    run = a.session(ws).runs[-1]
    assert fold.through == run.messages[2].id  # the first step's tool result
    assert (fold.runs, fold.first, fold.summary) == (1, None, SUMMARY)
    sent = texts(provider.seen[-1])
    assert SUMMARY in sent and "Do the work in two steps." in sent
    assert "SECOND-OUTPUT" in sent and "FIRST-OUTPUT" not in sent
    # the summary request: the run so far up to the fold, then the ask
    asked = texts(provider.seen[-2])
    assert "FIRST-OUTPUT" in asked and "SECOND-OUTPUT" not in asked
    assert "Reply with the summary alone" in asked


def test_a_fold_keeps_held_notes_and_the_prompt_including_its_image(ws):
    import base64

    from nontainer.adapters.tools import Toolset

    from agex.providers.pydanticai import from_messages
    from agex.record import Image

    a, provider = agent(*STEPS, summarizes(SUMMARY), says("done"))
    session = a.session(ws, toolset=Toolset(ws, vision=True))
    session.inbox.put("Calendar changed", kind="event", label="planner", hold=True)
    image = Image(
        data=base64.b64encode(_png_header(2, 2)).decode(), media_type="image/png"
    )
    assert session.say("Compare this schedule.", images=[image]).status == "completed"
    assert SUMMARY in texts(provider.seen[-1])
    sent = from_messages(provider.seen[-1])
    note, prompt = session.runs[0].messages[:2]
    assert image in prompt.parts
    assert [m.parts for m in sent if m.role == "user"][-2:] == [
        note.parts,
        prompt.parts,
    ]


def test_the_stored_run_keeps_every_message_and_the_reply_names_its_fold(ws):
    a, _ = agent(*STEPS, summarizes(SUMMARY), says("done"))
    session = a.session(ws)
    session.say("Do the work in two steps.")
    (run,) = session.runs
    assert [m.role for m in run.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert all(SUMMARY not in m.text for m in run.messages)
    (fold,) = folds(ws)
    assert run.messages[-1].fold == fold.through
    assert run.messages[1].fold is None


def test_the_fold_lands_with_the_turn_and_holds_in_the_next(ws):
    a, provider = agent(*STEPS, summarizes(SUMMARY), says("done"), says("again"))
    session = a.session(ws)
    session.say("Do the work in two steps.")
    assert folds(ws) and not ws.uncommitted
    out = session.say("And now?")
    assert "Compacted" not in [e.kind for e in out.events]
    sent = texts(provider.seen[-1])
    assert SUMMARY in sent and "Do the work in two steps." in sent
    assert "FIRST-OUTPUT" not in sent and "And now?" in sent


def test_a_run_too_small_to_fold_within_folds_the_earlier_runs(ws):
    """A run with one step has nothing of its own to fold before its
    latest step: the fold ends at the earlier runs' end."""
    a, provider = agent(
        says("noted", input_tokens=5 * BUDGET),
        summarizes(SUMMARY),
        says("done"),
    )
    session = a.session(ws)
    session.say("Remember the plan.")
    out = session.say("Now act on it.")
    assert "Compacted" in [e.kind for e in out.events]
    (fold,) = folds(ws)
    assert fold.through == session.runs[0].messages[-1].id
    sent = texts(provider.seen[-1])
    assert SUMMARY in sent and "Remember the plan." not in sent


def test_a_summary_with_no_text_falls_back_to_a_transcript(ws):
    """A summary request answered with a tool call (or that fails) is
    made again from a transcript, sent without tools."""
    a, provider = agent(
        *STEPS, calls("run_python", code="1"), summarizes(SUMMARY), says("done")
    )
    a.session(ws).say("Do the work in two steps.")
    assert folds(ws)[0].summary == SUMMARY
    transcript = texts(provider.seen[-2])
    assert "<transcript>" in transcript and "FIRST-OUTPUT" in transcript


def test_without_a_budget_nothing_is_folded_but_a_recorded_fold_is_sent(ws):
    folding, _ = agent(*STEPS, summarizes(SUMMARY), says("done"))
    folding.session(ws).say("Do the work in two steps.")
    plain, provider = agent(
        says("again", input_tokens=50 * BUDGET), says("more"), budget=None
    )
    session = plain.session(ws)
    session.say("And now?")
    session.say("And then?")
    assert len(folds(ws)) == 1
    assert SUMMARY in texts(provider.seen[-1])


def test_a_reply_under_a_fold_is_measured_as_its_request_was(ws):
    """A reply's usage counts the request it answered, which had the
    fold in force then: what that fold had already taken out isn't taken
    off again. Here the folded turn is large, and the reply after the
    fold still reports the request over budget, so it folds again."""
    a, _ = agent(
        python("print('x' * 20_000)", tokens=100),
        says("printed", input_tokens=6 * BUDGET),
        summarizes(SUMMARY),
        says("next", input_tokens=2 * BUDGET),
        summarizes("SUMMARY: both turns."),
        says("done"),
    )
    session = a.session(ws)
    for prompt in ("Print a lot.", "Go on.", "And on."):
        assert session.say(prompt).status == "completed"
    assert [f.runs for f in folds(ws)] == [1, 2]


def test_summary_calls_count_against_max_steps(ws):
    """A fold is made only with a call to spare for the request after
    it: with no call left over, the request goes unfolded, and no run
    makes more model calls than max_steps."""
    for limit, folded in ((3, False), (4, True)):
        store_ws = ws.fork(f"limit{limit}", inherit="fresh")
        provider = ScriptedProvider([*STEPS, summarizes(SUMMARY), says("done")])
        a = Agent(provider, compaction=Policy(budget=BUDGET), max_steps=limit)
        a.session(store_ws).say("Do the work in two steps.")
        assert len(provider.seen) == limit
        assert bool(folds(store_ws)) is folded
        store_ws.close()


def test_summary_calls_are_in_the_usage_streamed_and_stored(ws):
    a, _ = agent(*STEPS, replace(summarizes(SUMMARY), input_tokens=777), says("done"))
    session = a.session(ws)
    out = session.say("Do the work in two steps.")
    reported = [e.input_tokens for e in out.events if e.kind == "Usage"]
    assert 777 in reported
    (run,) = session.runs
    assert run.compaction is not None and run.compaction.input_tokens == 777
    replies = sum(m.usage.input_tokens for m in run.messages if m.usage)
    assert run.usage.input_tokens == replies + 777


def thoughts(request: list[pai.ModelMessage]) -> list[str]:
    return [
        part.content
        for message in request
        for part in message.parts
        if isinstance(part, pai.ThinkingPart)
    ]


def test_reasoning_is_sent_only_under_the_fold_it_was_written_for(ws):
    """Providers bind reasoning to the request it was written for, so a
    fold drops the reasoning of the replies it keeps; a reply made
    under the fold keeps its reasoning while that fold holds."""
    a, provider = agent(
        replace(STEPS[0], thinking="FIRST-THOUGHT"),
        replace(STEPS[1], thinking="KEPT-THOUGHT"),
        summarizes(SUMMARY),
        replace(says("done"), thinking="LATE-THOUGHT"),
        says("again"),
    )
    session = a.session(ws)
    session.say("Do the work in two steps.")
    # before any fold, reasoning goes back as it is
    assert thoughts(provider.seen[1]) == ["FIRST-THOUGHT"]
    # the summary request is the request before the fold, reasoning and all
    assert thoughts(provider.seen[2]) == ["FIRST-THOUGHT"]
    # after it: the kept step is sent, its reasoning is not
    after = provider.seen[3]
    assert "SECOND-OUTPUT" in texts(after) and thoughts(after) == []
    # the reply made under the fold keeps its reasoning in the next turn
    session.say("And now?")
    assert thoughts(provider.seen[-1]) == ["LATE-THOUGHT"]


def test_a_reply_settled_for_another_fold_loses_its_item_ids():
    """Some providers pair a reply's items with its reasoning (OpenAI
    refuses a stored call whose reasoning item is missing): without the
    reasoning, the items go without their ids."""
    from agex.compaction import _settled
    from agex.record import Message, Text, Thinking, ToolCall

    reply = Message(
        id="m",
        role="assistant",
        parts=(
            Thinking(text="t", signature="sig", id="rs_1"),
            Text(text="checking", id="msg_1"),
            ToolCall(call_id="c", name="f", id="fc_1", details={"keep": 1}),
        ),
        fold="old",
    )
    assert _settled(reply, "old") is reply
    settled = _settled(reply, "new")
    assert settled is not None
    assert [type(p).__name__ for p in settled.parts] == ["Text", "ToolCall"]
    assert all(p.id is None for p in settled.parts)
    assert settled.parts[1].details == {"keep": 1}
    only = Message(id="n", role="assistant", parts=(Thinking(text="t"),))
    assert _settled(only, "new") is None


def _png_header(width: int, height: int) -> bytes:
    """A PNG's signature and IHDR: all a size is read from."""
    import struct

    return b"\x89PNG\r\n\x1a\n" + struct.pack(
        ">I4sIIBBBBB", 13, b"IHDR", width, height, 8, 2, 0, 0, 0
    )


def test_an_image_counts_toward_a_requests_size():
    """A screenshot a tool returned since the last reported reply counts
    toward the request: Claude's most for a desktop one, Gemini's tiles
    for a large one, and Claude's most for one whose size isn't known."""
    import base64

    from agex.compaction import IMAGE_TOKENS, _size, image_tokens
    from agex.record import Image, Message, ToolResult

    def result(*images):
        part = ToolResult(call_id="c1", name="test_app", content="PASS", images=images)
        return Message(id="m1", role="user", parts=(part,))

    def png(width, height):
        return Image(
            data=base64.b64encode(_png_header(width, height)).decode(),
            media_type="image/png",
        )

    desktop, large = png(1280, 800), png(3840, 2400)
    assert image_tokens(desktop) == IMAGE_TOKENS
    assert image_tokens(large) == 258 * 5 * 4
    assert (
        image_tokens(Image(data="not an image", media_type="image/png")) == IMAGE_TOKENS
    )
    assert (
        _size([result(desktop, large)]) == _size([result()]) + IMAGE_TOKENS + 258 * 20
    )


def test_an_images_size_is_read_from_its_header():
    import struct

    from agex.compaction import image_size

    gif = b"GIF89a" + struct.pack("<HH", 640, 480)
    vp8x = (
        b"RIFF\0\0\0\0WEBPVP8X"
        + b"\0" * 8
        + (1279).to_bytes(3, "little")
        + (799).to_bytes(3, "little")
    )
    vp8l_bits = (1279) | (799 << 14)
    vp8l = (
        b"RIFF\0\0\0\0WEBPVP8L\0\0\0\0\x2f"
        + vp8l_bits.to_bytes(4, "little")
        + b"\0" * 5
    )
    vp8 = (
        b"RIFF\0\0\0\0WEBPVP8 \0\0\0\0"
        + b"\0\0\0\x9d\x01\x2a"
        + struct.pack("<HH", 1280, 800)
    )
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + b"\0" * 9
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, 800, 1280, 3)
    jpeg = b"\xff\xd8" + app0 + sof0 + b"\0" * 9
    assert image_size(_png_header(1280, 800)) == (1280, 800)
    assert image_size(gif) == (640, 480)
    assert image_size(vp8x) == (1280, 800)
    assert image_size(vp8l) == (1280, 800)
    assert image_size(vp8) == (1280, 800)
    assert image_size(jpeg) == (1280, 800)
    assert image_size(b"\x89PNG\r\n") is None
    assert image_size(b"plain text") is None
