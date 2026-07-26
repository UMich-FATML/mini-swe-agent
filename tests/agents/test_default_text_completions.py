import json
from pathlib import Path

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.agents.default_text_completions import DefaultTextCompletionsAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError
from minisweagent.models.test_models import (
    DeterministicModel,
    DeterministicResponseAPIToolcallModel,
    DeterministicToolcallModel,
    make_output,
    make_response_api_output,
    make_toolcall_output,
)

_SUBMIT_COMMAND = "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nresumed\\n'"


class PromptModel:
    def __init__(self):
        self.messages = []
        self.kwargs = {}

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.messages = list(messages)
        self.kwargs = kwargs
        return {
            "role": "assistant",
            "content": "done",
            "extra": {"actions": [], "cost": 0.25},
        }


class FormatErrorModel(DeterministicModel):
    def query(self, messages: list[dict], **kwargs) -> dict:
        raise FormatError(
            {
                "role": "user",
                "content": "Invalid model response",
                "extra": {"interrupt_type": "FormatError", "cost": 0.25},
            }
        )


def make_agent(agent_class: type[DefaultAgent], model, **kwargs) -> DefaultAgent:
    return agent_class(
        model,
        LocalEnvironment(),
        system_template="system",
        instance_template="task: {{ task }}",
        cost_limit=10,
        **kwargs,
    )


@pytest.fixture(params=[DefaultAgent, DefaultTextCompletionsAgent])
def resume_agent_class(request) -> type[DefaultAgent]:
    return request.param


def write_trajectory(path: Path, *, messages: list[dict] | None = None, cost=1.0, n_calls=1) -> dict:
    trajectory = {
        "info": {
            "model_stats": {"instance_cost": cost, "api_calls": n_calls},
            "exit_status": "",
            "submission": "",
        },
        "messages": messages or [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}],
        "trajectory_format": "mini-swe-agent-1.1",
    }
    path.write_text(json.dumps(trajectory))
    return trajectory


def test_default_text_completions_agent_accepts_any_model_and_uses_default_query():
    assert isinstance(
        DefaultTextCompletionsAgent(
            DeterministicModel(outputs=[]),
            LocalEnvironment(),
            system_template="system",
            instance_template="instance",
        ).model,
        DeterministicModel,
    )

    model = PromptModel()
    agent = DefaultTextCompletionsAgent(
        model,
        LocalEnvironment(),
        system_template="system",
        instance_template="instance",
    )
    agent.messages = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "task", "extra": {"marker": "kept"}},
    ]

    assert agent.query()["content"] == "done"
    assert model.messages == agent.messages[:-1]
    assert model.kwargs == {}
    assert agent.messages[-1]["role"] == "assistant"
    assert agent.cost == 0.25
    assert agent.n_calls == 1


@pytest.mark.parametrize(
    ("model_class", "initial_output", "resumed_output"),
    [
        (
            DeterministicModel,
            make_output("first", [{"command": "printf prior"}]),
            make_output("done", [{"command": _SUBMIT_COMMAND}]),
        ),
        (
            DeterministicToolcallModel,
            make_toolcall_output(
                "first",
                [
                    {
                        "id": "call_initial",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "printf prior"}'},
                    }
                ],
                [{"command": "printf prior", "tool_call_id": "call_initial"}],
            ),
            make_toolcall_output(
                "done",
                [
                    {
                        "id": "call_resumed",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": _SUBMIT_COMMAND})},
                    }
                ],
                [{"command": _SUBMIT_COMMAND, "tool_call_id": "call_resumed"}],
            ),
        ),
        (
            DeterministicResponseAPIToolcallModel,
            make_response_api_output("first", [{"command": "printf prior", "tool_call_id": "call_initial"}]),
            make_response_api_output(
                "done",
                [{"command": _SUBMIT_COMMAND, "tool_call_id": "call_resumed"}],
            ),
        ),
    ],
)
def test_resume_continues_incomplete_trajectory(
    tmp_path, resume_agent_class, model_class, initial_output, resumed_output
):
    source_path = tmp_path / "source.traj.json"
    output_path = tmp_path / "resumed.traj.json"
    source_agent = make_agent(resume_agent_class, model_class(outputs=[initial_output]))
    source_agent.add_messages(
        source_agent.model.format_message(role="system", content="system"),
        source_agent.model.format_message(role="user", content="task"),
    )
    source_agent.step()
    source_agent.save(source_path)
    source_text = source_path.read_text()
    source_messages = json.loads(source_text)["messages"]

    agent = make_agent(
        resume_agent_class,
        model_class(outputs=[resumed_output]),
        output_path=output_path,
        wall_time_limit_seconds=1,
    )
    agent._start_time = 0

    assert agent.resume(source_path) == {"exit_status": "Submitted", "submission": "resumed\n"}
    assert agent.messages[: len(source_messages)] == source_messages
    assert agent.n_calls == 2
    assert agent.cost == 2.0
    assert json.loads(output_path.read_text())["info"]["model_stats"] == {
        "instance_cost": 2.0,
        "api_calls": 2,
    }
    assert source_path.read_text() == source_text


def test_resume_restores_current_limits(tmp_path, resume_agent_class):
    trajectory_path = tmp_path / "incomplete.traj.json"
    write_trajectory(trajectory_path, cost=0.5, n_calls=2)
    model = DeterministicModel(outputs=[])
    agent = make_agent(resume_agent_class, model, step_limit=2)

    assert agent.resume(trajectory_path)["exit_status"] == "LimitsExceeded"
    assert model.current_index == -1
    assert agent.n_calls == 2
    assert agent.cost == 0.5


def test_resume_restores_trailing_format_errors(tmp_path, resume_agent_class):
    trajectory_path = tmp_path / "incomplete.traj.json"
    write_trajectory(
        trajectory_path,
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {
                "role": "user",
                "content": "Invalid model response",
                "extra": {"interrupt_type": "FormatError", "cost": 0.25},
            },
        ],
        cost=0.25,
    )
    agent = make_agent(resume_agent_class, FormatErrorModel(outputs=[]), max_consecutive_format_errors=2)

    assert agent.resume(trajectory_path)["exit_status"] == "RepeatedFormatError"
    assert agent.n_consecutive_format_errors == 2
    assert agent.n_calls == 2
    assert agent.cost == 0.5


@pytest.mark.parametrize(
    ("filename", "case", "error"),
    [
        ("run.json", "valid", r"\.traj\.json suffix"),
        ("run.traj.json", "root", "trajectory format"),
        ("run.traj.json", "format", "trajectory format"),
        ("run.traj.json", "messages", "messages list"),
        ("run.traj.json", "missing_exit_status", "exit status"),
        ("run.traj.json", "exit_status", "exit status"),
        ("run.traj.json", "exit_message", "exit message"),
        ("run.traj.json", "model_stats", "model stats"),
        ("run.traj.json", "cost", "valid cost"),
        ("run.traj.json", "api_calls", "valid cost"),
    ],
)
def test_resume_rejects_invalid_or_finished_trajectories(tmp_path, resume_agent_class, filename, case, error):
    trajectory_path = tmp_path / filename
    trajectory = write_trajectory(trajectory_path)
    match case:
        case "root":
            trajectory = []
        case "format":
            trajectory["trajectory_format"] = "mini-swe-agent-1.0"
        case "messages":
            trajectory["messages"] = [None]
        case "missing_exit_status":
            trajectory["info"].pop("exit_status")
        case "exit_status":
            trajectory["info"]["exit_status"] = "CustomExit"
        case "exit_message":
            trajectory["messages"].insert(
                1,
                {
                    "role": "exit",
                    "content": "",
                    "extra": {"exit_status": "", "submission": ""},
                },
            )
        case "model_stats":
            trajectory["info"].pop("model_stats")
        case "cost":
            trajectory["info"]["model_stats"]["instance_cost"] = "unknown"
        case "api_calls":
            trajectory["info"]["model_stats"]["api_calls"] = 1.5
    trajectory_path.write_text(json.dumps(trajectory))
    model = DeterministicModel(outputs=[])
    agent = make_agent(resume_agent_class, model)

    with pytest.raises(ValueError, match=error):
        agent.resume(trajectory_path)
    assert model.current_index == -1
    assert agent.messages == []
