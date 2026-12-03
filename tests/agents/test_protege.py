"""Expert calls in the protege agent: routing, and what happens once the budget is spent."""

import json

from minisweagent.agents.protege import ProtegeAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output

GUIDANCE = [{"role": "assistant", "content": "look at loader.py", "extra": {"cost": 0.25}}] * 5


def agent(**overrides) -> ProtegeAgent:
    return ProtegeAgent(
        DeterministicModel(outputs=[make_output("s", [{"tool_name": "bash", "command": "true"}])] * 5, cost_per_call=0),
        DeterministicModel(outputs=GUIDANCE),
        LocalEnvironment(),
        system_template="SYSTEM",
        instance_template="TASK",
        expert_system_template="EXPERT SYSTEM",
        **({"expert_call_limit": 2} | overrides),
    )


def test_guidance_comes_back_tagged_and_billed():
    a = agent()
    assert a.ask_expert("why?") == {
        "output": "<expert_llm_guidance>\nlook at loader.py\n</expert_llm_guidance>",
        "returncode": 0,
        "exception_info": "",
    }
    assert (a.expert_calls_used, a.cost) == (1, 0.25)


def test_the_episode_continues_once_the_budget_is_spent():
    a = agent(expert_call_limit=2)
    replies = [a.ask_expert("q")["output"] for _ in range(4)]

    # the first two are answered, the rest are refused without raising and without billing
    assert [r.startswith("<expert_llm_guidance>") for r in replies] == [True, True, False, False]
    # the refusal is not dressed as advice, and it says the budget is gone rather than that something broke
    assert replies[-1] == (
        "<expert_llm_unavailable>\nYou have used all 2 of your expert calls, so no more are available for "
        "this task. Continue on your own and submit your best solution.\n</expert_llm_unavailable>"
    )
    assert (a.expert_calls_used, a.cost) == (2, 0.5)


def test_a_refusal_does_not_end_the_run_or_set_an_exit_status():
    a = agent(expert_call_limit=0)
    a.messages = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "TASK"}]
    observations = a.execute_actions(
        {"role": "assistant", "content": "t", "extra": {"actions": [{"tool_name": "ask_expert_llm", "question": "q"}]}}
    )
    assert [m["role"] for m in observations] == ["user"]
    assert "<expert_llm_unavailable>" in observations[-1]["content"]


def test_bash_actions_still_reach_the_shell_and_the_expert_is_left_alone():
    a = agent()
    a.messages = []
    observations = a.execute_actions(
        {"role": "assistant", "content": "t", "extra": {"actions": [{"tool_name": "bash", "command": "echo hi"}]}}
    )
    assert "hi" in observations[-1]["content"]
    assert a.expert_calls_used == 0


def test_the_expert_packet_drops_the_system_prompt_and_the_duplicated_task():
    a = agent(expert_context_window=3)
    a.extra_template_vars = {"task": "fix the loader"}
    a.messages = [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "TASK: fix the loader"},
        {"role": "assistant", "content": "step one"},
        {"role": "user", "content": "observation one"},
    ]
    packet = a.get_expert_context()

    # the task is stated once, by us, and the window never reaches back into the prompt that repeats it
    assert packet.count("fix the loader") == 1
    assert "SYSTEM" not in packet
    assert [m["content"] for m in json.loads(packet.split("JSON:\n")[1])] == ["step one", "observation one"]


def test_the_expert_packet_respects_the_window_on_a_long_episode():
    a = agent(expert_context_window=2)
    a.messages = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "TASK"}] + [
        {"role": "assistant", "content": f"step {i}"} for i in range(10)
    ]
    assert [m["content"] for m in json.loads(a.get_expert_context().split("JSON:\n")[1])] == ["step 8", "step 9"]


def test_an_empty_expert_reply_is_not_dressed_as_guidance_and_keeps_the_quota_slot():
    a = agent(expert_call_limit=1)
    a.expert_model = DeterministicModel(outputs=[{"role": "assistant", "content": "  \n ", "extra": {"cost": 0.25}}])
    reply = a.ask_expert("why?")

    assert reply["output"] == (
        "<expert_llm_error>\nThe expert could not be reached for that question. You may ask again.\n</expert_llm_error>"
    )
    # billed, because the call happened, but the slot is kept: a broken call is not the student over-asking
    assert (a.expert_calls_used, a.cost) == (0, 0.25)


def test_interval_calls_the_expert_unasked_and_leaves_the_student_in_charge():
    a = agent(expert_interval=2, expert_call_limit=6, step_limit=5, cost_limit=0)
    a.run("fix the loader")

    # fires before the steps after n_calls 2 and 4, and the guidance arrives as a plain message
    assert a.expert_calls_used == 2
    guidance = [m for m in a.messages if "<expert_llm_guidance>" in str(m.get("content", ""))]
    assert [m["role"] for m in guidance] == ["user", "user"]
    # not dressed as a command result: the student ran nothing to get it
    assert "<returncode>" not in guidance[0]["content"]
    # and the student kept every turn: the expert advised, it never acted
    assert [m["role"] for m in a.messages].count("assistant") == 5


def test_no_interval_means_no_unasked_calls():
    a = agent(step_limit=5, cost_limit=0)
    a.run("fix the loader")
    assert a.expert_calls_used == 0
