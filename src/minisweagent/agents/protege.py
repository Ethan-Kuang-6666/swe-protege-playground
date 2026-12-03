"""The protege agent."""

import json

from minisweagent import Environment, Model
from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.models.expert_model import ExpertModel
from minisweagent.utils.log import logger


def _tagged(tag: str, text: str) -> dict:
    """Shaped like an environment result, so the student reads it exactly as it reads a command's output.
    Only the quota notice and a failed call get a tag other than <expert_llm_guidance>, so neither can be
    mistaken for advice, and the three outcomes stay countable apart in the trajectories."""
    return {"output": f"<{tag}>\n{text}\n</{tag}>", "returncode": 0, "exception_info": ""}


class ProtegeAgentConfig(AgentConfig):
    expert_call_limit: int
    expert_context_window: int = 10
    expert_system_template: str
    """Template for the expert system message (First expert message)"""
    expert_quota_template: str = (
        "You have used all {{expert_call_limit}} of your expert calls, so no more are available for this task. "
        "Continue on your own and submit your best solution."
    )
    """Returned in place of guidance once the call limit is reached. The episode continues: spending the budget
    is not a failure, and ending the run here would make over-asking and under-asking look the same."""
    expert_error_template: str = "The expert could not be reached for that question. You may ask again."
    """Returned when the expert replies with nothing at all (e.g. all reasoning and no text). Separate from the
    quota notice because that one says no calls remain, which is false here: the slot is refunded."""
    expert_interval: int = 0
    """Ask the expert every N student steps whether or not the student asks; 0 keeps escalation endogenous.
    The expert only advises: unlike the trigger arms it never takes over the student's turn, so this isolates
    follow-through (can the student act on advice?) from initiation (does it ever ask?)."""
    expert_prompt_template: str = (
        "We are checking in on the agent periodically; it has not asked for help itself. Look over what it has "
        "done so far and give it concrete next steps. If it is already on the right track, say so briefly "
        "rather than redirecting it."
    )
    """The question for an interval-fired call, which has none of its own. Deliberately does not claim the
    agent is stuck: the interval fires regardless of state, so on most calls nothing is wrong, and an expert
    told otherwise would invent a correction. Says nothing about loops either, to keep this arm independent
    of the stall signal it would otherwise be entangled with."""


class ProtegeAgent(DefaultAgent):
    def __init__(
        self,
        model: Model,
        expert_model: ExpertModel,
        env: Environment,
        *,
        config_class: type = ProtegeAgentConfig,
        **kwargs,
    ):
        super().__init__(model, env, config_class=config_class, **kwargs)
        self.expert_model = expert_model
        self.expert_calls_used = 0

    def get_expert_context(self) -> str:
        """SWE-Protege's context packet: the task, plus a window of recent messages with the system prompt and
        the initial task message dropped, since the task is already given separately."""
        tail = self.messages[max(2, len(self.messages) - self.config.expert_context_window) :]
        context = [{"role": m.get("role", ""), "content": m.get("content", "")} for m in tail]
        return (
            f"Task: \n{self.extra_template_vars.get('task', '')}\n\n"
            f"Recent agent's conversation in JSON:\n{json.dumps(context, indent=2)}"
        )

    def ask_expert(self, question: str) -> dict:
        if self.expert_calls_used >= self.config.expert_call_limit:
            return _tagged("expert_llm_unavailable", self._render_template(self.config.expert_quota_template))

        self.expert_calls_used += 1
        context = self.get_expert_context()
        ground_truth_patch = self.extra_template_vars.get("ground_truth_patch", "")
        if ground_truth_patch:
            context = context + f"\n\n<ground_truth_patch>\n{ground_truth_patch}\n</ground_truth_patch>"
        expert_messages = [
            {"role": "system", "content": self.config.expert_system_template},
            {"role": "user", "content": context + "\n\nQuestion:\n" + question},
        ]
        response = self.expert_model.query(expert_messages)
        self.cost += response.get("extra", {}).get("cost", 0.0)
        if not (answer := (response.get("content") or "").strip()):
            # The call was billed but produced nothing, so the student keeps the quota slot: a broken call is
            # not the student over-asking, and charging it would make the two indistinguishable.
            logger.warning("Expert returned no guidance; not charging the call against the quota.")
            self.expert_calls_used -= 1
            return _tagged("expert_llm_error", self._render_template(self.config.expert_error_template))
        return _tagged("expert_llm_guidance", answer)

    def get_template_vars(self, **kwargs) -> dict:
        return super().get_template_vars(expert_calls_used=self.expert_calls_used, **kwargs)

    def step(self) -> list[dict]:
        if self.config.expert_interval and self.n_calls and not self.n_calls % self.config.expert_interval:
            # Unsolicited, so it arrives as a plain message rather than an observation: the student ran no
            # command to get it, and the observation template would report a returncode it never had.
            guidance = self.ask_expert(self._render_template(self.config.expert_prompt_template))["output"]
            self.add_messages(self.model.format_message(role="user", content=guidance))
        return super().step()

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions in message, add observation messages, return them."""
        actions = message.get("extra", {}).get("actions", [])
        outputs = []
        for action in actions:
            if action.get("tool_name") == "ask_expert_llm":
                outputs.append(self.ask_expert(action["question"]))
            else:
                outputs.append(self.env.execute(action))

        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))
