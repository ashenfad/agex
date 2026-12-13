"""Notes reach the model in a user message after the round's tool
results, with the images they carry, and a delivered note counts as
waiting until the model is sent it."""

import base64

import pytest
from nontainer import Store
from nontainer.adapters.tools import Toolset
from nontainer.conformance.corpus import says, writes
from nontainer.inbox import NoteImage
from nontainer.turns import Turn
from pydantic_ai import messages as pai

from agex import Agent
from agex.compaction import _size
from agex.providers.pydanticai import from_messages, to_messages
from agex.providers.scripted import ScriptedProvider
from agex.record import Image, Message, Run, Text, dump_run, load_run

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d494844520000000100000001080200000090"
    "7753de0000000c49444154089963f8cfc000000301010018dd8db0000000"
    "0049454e44ae426082"
)


@pytest.fixture
def ws():
    store = Store(memory=True)
    ws = store.open("s")
    yield ws
    ws.close()
    store.close()


def agent(*steps):
    return Agent(ScriptedProvider(list(steps)))


def test_a_notes_images_go_on_its_message_for_a_model_that_takes_them(ws):
    session = agent(writes("/workspace/a.txt", "A"), says("ok")).session(
        ws, toolset=Toolset(ws, vision=True)
    )
    session.inbox.put("compare with mine", images=[NoteImage(PNG, "sketch")])
    session.say("write a")
    notes = session.runs[0].messages[3]
    assert notes.role == "user"
    assert "[1 image (sketch) comes with this note]" in notes.text
    (image,) = [p for p in notes.parts if isinstance(p, Image)]
    assert base64.b64decode(image.data) == PNG and image.media_type == "image/png"
    sent = session.agent.provider.seen[-1][-1].parts[1]
    assert isinstance(sent, pai.UserPromptPart)
    text, binary = sent.content
    assert text == notes.text and binary.data == PNG


def test_a_model_without_vision_is_told_a_notes_images_were_left_out(ws):
    session = agent(writes("/workspace/a.txt", "A"), says("ok")).session(ws)
    session.inbox.put("look", images=[NoteImage(PNG, "sketch")])
    session.say("write a")
    notes = session.runs[0].messages[3]
    assert "left out because this model takes no images" in notes.text
    assert not any(isinstance(p, Image) for p in notes.parts)


def test_a_woken_turn_opens_with_the_notes_images(ws):
    session = agent(says("seen it")).session(ws, toolset=Toolset(ws, vision=True))
    session.inbox.put(
        "Call t3 finished.",
        kind="mechanism",
        label="ws-ps",
        images=[NoteImage(PNG, "capture 1")],
    )
    assert session.wake().status == "completed"
    opening = session.runs[0].messages[0]
    assert opening.role == "user" and "Call t3 finished." in opening.text
    assert [
        base64.b64decode(p.data) for p in opening.parts if isinstance(p, Image)
    ] == [PNG]


def _png_part() -> Image:
    return Image(data=base64.b64encode(PNG).decode(), media_type="image/png")


def test_a_prompts_images_go_on_its_message_for_a_model_that_takes_them(ws):
    """An embedder opening a turn on text that names images (a report a
    detached call returned with its captures) sends them with it."""
    session = agent(says("seen it")).session(ws, toolset=Toolset(ws, vision=True))
    assert session.say("here is the capture", images=[_png_part()]).text == "seen it"
    opening = session.runs[0].messages[0]
    assert opening.role == "user" and opening.text == "here is the capture"
    assert [p for p in opening.parts if isinstance(p, Image)] == [_png_part()]
    sent = session.agent.provider.seen[-1][-1].parts[-1]
    assert isinstance(sent, pai.UserPromptPart)
    text, binary = sent.content
    assert text == "here is the capture" and binary.data == PNG


def test_a_model_without_vision_is_sent_a_prompt_without_its_images(ws):
    session = agent(says("ok")).session(ws)
    session.say("look", images=[_png_part()])
    opening = session.runs[0].messages[0]
    assert opening.text == "look"
    assert not any(isinstance(p, Image) for p in opening.parts)


def test_images_go_with_a_prompt_only(ws):
    session = agent(says("ok")).session(ws, toolset=Toolset(ws, vision=True))
    with pytest.raises(ValueError, match="images go with a prompt"):
        session.stream(wake=True, images=[_png_part()])


def test_notes_of_one_round_go_out_in_one_message(ws):
    from dataclasses import replace

    from nontainer.conformance.corpus import ModelStep, ToolCall

    def write(path, content):
        return ToolCall(name="file_write", args={"path": path, "content": content})

    both = ModelStep(
        tool_calls=(write("/workspace/a.txt", "A"), write("/workspace/b.txt", "B"))
    )
    toolset = Toolset(ws)
    (builtin,) = [t for t in toolset.tools() if t.name == "file_write"]

    def file_write(**args):
        out = builtin.call(**args)
        session.inbox.put(f"after {args['path']}")
        return out

    session = agent(both, says("ok")).session(
        ws, toolset=toolset, tools=[replace(builtin, call=file_write)]
    )
    session.say("write both")
    roles = [m.role for m in session.runs[0].messages]
    assert roles == ["user", "assistant", "tool", "user", "assistant"]
    text = session.runs[0].messages[3].text
    assert text.index("after /workspace/a.txt") < text.index("after /workspace/b.txt")


def test_a_delivered_note_waits_until_the_next_request(ws, monkeypatch):
    session = agent(writes("/workspace/a.txt", "A"), says("ok")).session(ws)
    unsent = []
    sending = Turn.sending

    def spy(turn: Turn) -> None:
        unsent.append(set(turn.unsent))
        sending(turn)

    monkeypatch.setattr(Turn, "sending", spy)
    note = session.inbox.put("hello")
    session.say("write a")
    assert unsent == [set(), {note.id}]


def test_a_user_messages_images_survive_the_record_and_the_provider():
    message = Message(
        id="m1",
        role="user",
        parts=(
            Text(text="look"),
            Image(data=base64.b64encode(PNG).decode(), media_type="image/png"),
        ),
    )
    run = load_run(dump_run(Run(run_id="r", messages=(message,))))
    assert run.messages == (message,)
    (back,) = from_messages(to_messages([message]))
    assert back.parts == message.parts
    assert (
        _size([message])
        > _size([Message(id="m2", role="user", parts=(Text(text="look"),))]) + 100
    )


def test_held_events_precede_the_prompt_once_without_a_tool_call(ws):
    session = agent(says("ok"), says("again")).session(ws)
    session.inbox.put("Calendar changed", kind="event", label="planner", hold=True)
    assert session.say("check slots").status == "completed"
    note, prompt, _ = session.runs[0].messages
    assert "event from planner" in note.text and "Calendar changed" in note.text
    assert prompt.text == "check slots"
    assert not session.inbox.pending() and not session.inbox.delivered()
    assert session.say("all done").status == "completed"
    assert session.runs[1].messages[0].text == "all done"
