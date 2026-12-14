"""Task helpers run with the caller's selected grants on environment-aware SDKs."""

import pytest
from nontainer import HostObject, Profile, PythonConfig, Store
from nontainer.conformance.corpus import calls

from agex import Agent
from agex.code_tasks import agent_tasks
from agex.providers.scripted import ScriptedProvider

pytestmark = pytest.mark.skipif(
    not hasattr(Profile, "selected"), reason="requires nontainer environment support"
)


def run(code):
    return calls("run_python", code=code)


@pytest.mark.parametrize("isolation", ["none", "process"])
def test_agent_task_scratch_narrows_selected_objects_and_rebinds_factories(isolation):
    from nontainer.environments import draft_workspace

    report = run(
        "names = dir(__import__('host'))\n"
        "task.success([label, identity] + [n for n in names if n in ('agex', 'extra')])"
    )
    helper = Agent(ScriptedProvider([report, report]))
    grants = {
        "agex": agent_tasks(helper, scratch=True),
        "extra": "not requested",
        "identity": HostObject(factory=lambda ws: ws.session, type=str),
    }
    python = PythonConfig(
        isolation=isolation,
        environments={
            "live": lambda ctx: {**grants, "label": "live"},
            "test": lambda ctx: {**grants, "label": "test"},
        },
    )
    with Store(memory=True) as store, store.open("lead", python=python) as ws:
        code = '''@agex.task(objects=("label", "identity"))
def describe() -> list[str]:
    """Report the label and helper identity."""

answer = describe()
'''
        first = ws.run_python(code, keep=("answer",))
        assert first, first.error
        assert first.namespace["answer"][0] == "live"
        with draft_workspace(ws, "test") as draft:
            result = draft.run_python(code, keep=("answer",))
            assert result, result.error
            label, identity = result.namespace["answer"]
            assert label == "test" and identity != draft.session
        assert store.sessions() == ["lead"]


def test_world_task_borrows_selected_grants_through_resume():
    from nontainer.environments import draft_workspace

    agent = Agent(
        ScriptedProvider(
            [
                run("task.needs_input(label)"),
                run("task.success(label + word)"),
            ]
        )
    )

    @agent.task
    def describe(word: str) -> str:
        """Ask, then report the selected label and word."""

    opened = []

    def grants(ctx):
        opened.append((ctx.target, ctx.environment))
        return {"label": ctx.environment}

    python = PythonConfig(environments={"live": grants, "test": grants})
    with Store(memory=True) as store, store.open("lead", python=python) as ws:
        with draft_workspace(ws, "test") as draft:
            out = describe.run("!", world=draft)
            assert out.status == "needs_input" and out.message == "test", out
            answer = describe.resume(out.ref, "go", world=draft)
            assert answer.status == "success" and answer.value == "test!", answer
        assert opened == [("lead", "live"), ("lead", "test")]
        assert store.sessions() == ["lead"]
