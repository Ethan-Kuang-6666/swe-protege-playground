import time

from minisweagent import Environment, Model
from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.exceptions import FormatError, LimitsExceeded, TimeExceeded
from minisweagent.utils.log import logger


class UncertaintyAgentConfig(AgentConfig):
    expert_call_limit: int
    """Total steps the expert may take in an episode, across all handovers."""
    expert_steps: int = 3
    """Consecutive steps the expert takes each time it is handed control. The budget is spent either
    way, so this trades many isolated interventions for a few sustained ones."""
    cutoff: float
    confident_steps: int = 1
    """Consecutive steps at or above `cutoff` before handing over. One step is weak evidence: the model
    is legitimately certain about an obvious action, such as running a script it has just written."""
    last_n_observations: int
    """Only the last n observations are sent to the model in full; the content of older ones is replaced by a placeholder."""
    interval: int
    """Fixed-interval trigger: a handover starts after every `interval` student steps, whatever the student's
    certainty. `cutoff` and `confident_steps` are not used for triggering; certainty is still recorded."""
    strip_student_reasoning: bool = True
    """Drop the student's chain of thought from the context handed to the expert. Turning this off sends it,
    which an Anthropic expert refuses outright once enough has accumulated (see `_without_reasoning`); it is
    a switch because whether the expert acts better with or without the student's reasoning is a question
    worth asking where the provider tolerates it."""


class UncertaintyAgent(DefaultAgent):
    def __init__(
        self,
        model: Model,
        expert_model: Model,
        env: Environment,
        *,
        config_class: type = UncertaintyAgentConfig,
        **kwargs,
    ):
        super().__init__(model, env, config_class=config_class, **kwargs)
        self.expert_model = expert_model
        self.expert_calls_used = 0
        self.expert_steps_left = 0
        self.certainty = None
        self.streak = 0

    def query(self) -> dict:
        """Query the model and return model messages. Override to add hooks."""
        if 0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded(
                {
                    "role": "exit",
                    "content": "TimeExceeded",
                    "extra": {"exit_status": "TimeExceeded", "submission": ""},
                }
            )
        self.n_calls += 1

        handed_over = self.should_call_expert()
        if (message := self.expert_step() if handed_over else None) is not None:
            # The expert's logprobs are its own, not the student's, and its steps are the fresh start
            # the streak was counting towards, so the student begins again once control returns.
            self.certainty, self.streak = None, 0
        else:
            message = self.model.query(self.get_context())
            self.certainty = compute_certainty(message)
            # A handover that failed still happened: without this the streak stays above `interval`, so the
            # expert is re-offered on every later step and one bad reply turns into a call per step.
            self.streak = 0 if handed_over else self.streak + 1
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self.add_messages(message)

        return message

    def expert_step(self) -> dict | None:
        """The expert's step, or None when its reply does not parse, in which case the student takes the step.
        The handover step is spent either way: `expert_steps_left` surviving a failure meant the expert was
        asked again until `max_consecutive_format_errors` ended the episode with no patch."""
        self.expert_calls_used += 1
        self.expert_steps_left -= 1
        try:
            context = self.get_context()
            if self.config.strip_student_reasoning:
                context = _without_reasoning(context)
            return self.expert_model.query(context)
        except FormatError as e:
            extra = e.messages[0].get("extra", {})
            self.cost += extra.get("cost", 0.0)  # billed before parsing failed
            logger.warning(f"Expert reply did not parse, handing back: {_why_unparsable(extra)}")
            return None

    def should_call_expert(self) -> bool:
        """Whether the expert takes this step. A handover starts once the student has taken `interval` steps
        since the last one and lasts `expert_steps` steps, or until the budget runs out."""
        if self.expert_steps_left == 0 and self.streak >= self.config.interval:
            self.expert_steps_left = self.config.expert_steps
        if self.expert_steps_left and self.expert_calls_used < self.config.expert_call_limit:
            return True
        self.expert_steps_left = 0  # the budget ran out mid-handover
        return False

    def get_context(self) -> list[dict]:
        """Messages as sent to the model: all but the last n observations have their content elided."""
        observations = [i for i, m in enumerate(self.messages) if i > 1 and m["role"] == "user"]
        elided = set(observations[: -self.config.last_n_observations])
        return [{**m, "content": "(lines omitted)"} if i in elided else m for i, m in enumerate(self.messages)]


def _why_unparsable(extra: dict) -> str:
    """A one-line cause for the log, since the failed reply never enters the trajectory: a provider refusal
    and a model that simply wrote prose need different answers, and the counts alone cannot tell them apart."""
    response = extra.get("response")
    if not isinstance(response, dict):
        return f"n_actions={extra.get('n_actions')}, no response recorded"
    choice = (response.get("choices") or [{}])[0]
    fields = str(choice.get("message", {}).get("provider_specific_fields") or "")
    reason = next((w for w in ("reasoning_extraction", "refusal") if w in fields), "")
    chars = len(extra.get("model_response") or "")
    return (
        f"finish_reason={choice.get('finish_reason')}, n_actions={extra.get('n_actions')}, "
        f"reply_chars={chars}, completion_tokens={(response.get('usage') or {}).get('completion_tokens')}"
        + (f", {reason}" if reason else "")
    )


def _without_reasoning(messages: list[dict]) -> list[dict]:
    """The student's own chain of thought, replayed to a different provider, reads as an attempt to extract
    another model's reasoning: Anthropic blocks those requests outright (`finish_reason: content_filter`,
    `stop_reason: refusal`, zero completion tokens), which the scaffold then sees as an unparsable reply.
    The expert needs only what the student said and did.

    `provider_specific_fields` matters as much as the named fields: litellm round-trips the reasoning text
    there a second time, under its own `reasoning` key, on most of the student's messages."""
    dropped = ("reasoning_content", "thinking_blocks", "reasoning", "provider_specific_fields")
    return [{k: v for k, v in m.items() if k not in dropped} for m in messages]


def compute_certainty(message: dict) -> float | None:
    """Mean token log-probability of the reply: 0 is fully certain, more negative is less certain."""
    tokens = (message["extra"]["response"]["choices"][0].get("logprobs") or {}).get("content") or []
    return sum(t["logprob"] for t in tokens) / len(tokens) if tokens else None
