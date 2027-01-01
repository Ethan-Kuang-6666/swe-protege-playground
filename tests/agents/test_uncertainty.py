from pathlib import Path

import pytest
import yaml

from minisweagent.agents.uncertainty import UncertaintyAgent, _without_reasoning
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError
from minisweagent.models.test_models import DeterministicModel, make_output

SUBMIT = "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"


class UnparsableExpert(DeterministicModel):
    """An expert whose replies never parse, as when it spends `max_tokens` on reasoning and returns an empty
    `content`. The call is billed before parsing fails, so the FormatError carries its cost."""

    def query(self, messages, **kwargs):
        self.current_index += 1
        raise FormatError({"role": "user", "content": "Format error", "extra": {"cost": 0.25}})


@pytest.fixture
def agent_config():
    config = yaml.safe_load(Path("src/minisweagent/config/default.yaml").read_text())["agent"]
    return config | {
        "expert_call_limit": 18,
        "expert_steps": 3,
        "interval": 2,
        "cutoff": -0.01,
        "confident_steps": 3,
        "last_n_observations": 0,
    }


def _as_student_reply(output: dict) -> dict:
    """A reasoning model's reply as litellm hands it back: `compute_certainty` reads the raw provider response,
    and the chain of thought is carried twice, under `reasoning_content` and inside `provider_specific_fields`."""
    output["extra"]["response"] = {"choices": [{"logprobs": {"content": [{"logprob": -0.05}]}}]}
    output["reasoning_content"] = "REASONING"
    output["provider_specific_fields"] = {"reasoning": "REASONING", "citations": None}
    return output


def student(n_steps: int) -> DeterministicModel:
    """A student that runs `n_steps` plain commands and then submits."""
    outputs = [_as_student_reply(make_output(f"step {i}", [{"command": f"echo 'step{i}'"}])) for i in range(n_steps)]
    return DeterministicModel(outputs=outputs + [_as_student_reply(make_output("finishing", [{"command": SUBMIT}]))])


def test_unparsable_expert_does_not_kill_the_episode(agent_config):
    """Before the fix, a failed expert call left `expert_steps_left` untouched, so the expert was asked again
    and again until `max_consecutive_format_errors` ended the run with no patch. The handover step must be
    spent and control handed back, so the episode still submits."""
    agent = UncertaintyAgent(
        model=student(8), expert_model=UnparsableExpert(outputs=[]), env=LocalEnvironment(), **agent_config
    )
    info = agent.run("fail every handover")
    assert info["exit_status"] == "Submitted"
    assert agent.expert_calls_used > agent_config["expert_steps"], "the expert kept being offered later steps"
    assert agent.cost >= 0.25 * agent.expert_calls_used, "billed expert calls must still be charged"


def test_expert_budget_is_spent_not_refunded_on_failure(agent_config):
    """A handover is three steps whether or not they parse, so failures exhaust it rather than retrying inside
    it. The student therefore keeps acting, and every one of its scripted steps is executed."""
    model = student(9)
    agent = UncertaintyAgent(
        model=model, expert_model=UnparsableExpert(outputs=[]), env=LocalEnvironment(), **agent_config
    )
    assert agent.run("every handover wasted")["exit_status"] == "Submitted"
    assert model.current_index == len(model.config.outputs) - 1, "the student lost a step to the expert"
    assert 0 <= agent.expert_steps_left < agent_config["expert_steps"]


@pytest.mark.parametrize(("interval", "n_student_steps"), [(2, 6), (12, 4)])
def test_expert_fires_only_after_interval_student_steps(agent_config, interval, n_student_steps):
    """The trigger counts student steps, so a short episode never reaches a long interval at all."""
    agent = UncertaintyAgent(
        model=student(n_student_steps),
        expert_model=UnparsableExpert(outputs=[]),
        env=LocalEnvironment(),
        **(agent_config | {"interval": interval}),
    )
    agent.run("interval check")
    assert (agent.expert_calls_used > 0) == (n_student_steps >= interval)


def test_student_reasoning_never_reaches_the_expert():
    """Anthropic blocks a request that replays another model's chain of thought, so none of the fields that
    carry it may survive into the expert's context - `provider_specific_fields` holds a second copy."""
    sent = _without_reasoning(
        [
            {
                "role": "assistant",
                "content": "THOUGHT: x",
                "reasoning_content": "SECRET",
                "thinking_blocks": [{"thinking": "SECRET"}],
                "provider_specific_fields": {"reasoning": "SECRET", "citations": None},
                "extra": {"cost": 1.0},
            },
            {"role": "user", "content": "<returncode>0</returncode>"},
        ]
    )
    assert "SECRET" not in str(sent)
    assert [m["content"] for m in sent] == ["THOUGHT: x", "<returncode>0</returncode>"]
    assert sent[0]["extra"] == {"cost": 1.0}, "only reasoning is dropped"


@pytest.mark.parametrize(("strip", "leaks"), [(True, False), (False, True)])
def test_strip_student_reasoning_switch(agent_config, strip, leaks):
    """The switch decides what the expert is shown; the student's own context is never touched either way."""
    seen: list[list[dict]] = []

    class RecordingExpert(UnparsableExpert):
        def query(self, messages, **kwargs):
            seen.append(messages)
            return super().query(messages, **kwargs)

    agent = UncertaintyAgent(
        model=student(4),
        expert_model=RecordingExpert(outputs=[]),
        env=LocalEnvironment(),
        **(agent_config | {"strip_student_reasoning": strip}),
    )
    agent.messages = []
    agent.run("reasoning visibility")
    assert seen, "the expert was never called"
    assert any("REASONING" in str(m) for m in seen) == leaks


def test_a_failed_handover_does_not_retry_every_step(agent_config):
    """The streak must reset when a handover is spent, successfully or not. Otherwise it stays above
    `interval`, the expert re-arms on the very next step, and one bad reply becomes a call per step."""
    config = agent_config | {"interval": 3, "expert_steps": 2, "expert_call_limit": 18}
    agent = UncertaintyAgent(
        model=student(14), expert_model=UnparsableExpert(outputs=[]), env=LocalEnvironment(), **config
    )
    agent.run("one failing handover must not become fifteen")
    # 15 student steps, a handover due every 3 of them: at most 5 handovers of 2 calls each.
    assert agent.expert_calls_used <= 2 * (15 // config["interval"]), agent.expert_calls_used
