import json
from pathlib import Path

import pytest

from minisweagent.agents.default import DefaultAgent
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


class FormatErrorModel(DeterministicModel):
    def query(self, messages: list[dict], **kwargs) -> dict:
        raise FormatError(
            {
                "role": "user",
                "content": "Invalid model response",
                "extra": {"interrupt_type": "FormatError", "cost": 0.25},
            }
        )


class RecordingToolcallModel(DeterministicToolcallModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.query_kwargs: list[dict] = []

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.query_kwargs.append(kwargs)
        return super().query(messages, **kwargs)


class FormatErrorThenModel(DeterministicModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.query_kwargs: list[dict] = []

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.query_kwargs.append(kwargs)
        if len(self.query_kwargs) == 1:
            raise FormatError(
                {
                    "role": "user",
                    "content": "Invalid model response",
                    "extra": {"interrupt_type": "FormatError", "cost": 0.25},
                }
            )
        return super().query(messages, **kwargs)


def make_agent(model, **kwargs) -> DefaultAgent:
    return DefaultAgent(
        model,
        LocalEnvironment(),
        system_template="system",
        instance_template="task: {{ task }}",
        cost_limit=10,
        **kwargs,
    )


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
def test_resume_continues_incomplete_trajectory(tmp_path, model_class, initial_output, resumed_output):
    source_path = tmp_path / "source.traj.json"
    output_path = tmp_path / "resumed.traj.json"
    source_agent = make_agent(model_class(outputs=[initial_output]))
    source_agent.add_messages(
        source_agent.model.format_message(role="system", content="system"),
        source_agent.model.format_message(role="user", content="task"),
    )
    source_agent.step()
    source_agent.save(source_path)
    source_text = source_path.read_text()
    source_messages = json.loads(source_text)["messages"]

    agent = make_agent(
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


def test_resume_completes_partial_assistant_message_once(tmp_path):
    trajectory_path = tmp_path / "partial.traj.json"
    output_path = tmp_path / "resumed.traj.json"
    write_trajectory(
        trajectory_path,
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "reasoning_content": "Check missing cases.",
                "content": "I will ",
                "extra": {"seed": True, "details": {"seed": True}},
            },
        ],
        cost=0.5,
        n_calls=4,
    )
    continued = make_toolcall_output(
        "test them.",
        [
            {
                "id": "call_continued",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command": "printf checked"}'},
            }
        ],
        [{"command": "printf checked", "tool_call_id": "call_continued"}],
    )
    continued["extra"] |= {"response": {"id": "continued"}, "details": {"response": True}}
    model = RecordingToolcallModel(
        outputs=[
            continued,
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
        ]
    )
    agent = make_agent(model, output_path=output_path)

    assert agent.resume(trajectory_path, add_generation_prompt=False) == {
        "exit_status": "Submitted",
        "submission": "resumed\n",
    }
    assert model.query_kwargs == [{"add_generation_prompt": False}, {}]
    assert [message["role"] for message in agent.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "exit",
    ]
    assert agent.messages[2]["reasoning_content"] == "Check missing cases."
    assert agent.messages[2]["content"] == "I will test them."
    assert agent.messages[2]["tool_calls"] == continued["tool_calls"]
    assert agent.messages[2]["extra"]["actions"] == continued["extra"]["actions"]
    assert agent.messages[2]["extra"]["response"] == {"id": "continued"}
    assert agent.messages[2]["extra"]["details"] == {"seed": True, "response": True}
    assert agent.messages[3]["tool_call_id"] == "call_continued"
    assert agent.n_calls == 6
    assert agent.cost == 2.5
    assert json.loads(output_path.read_text())["messages"] == agent.messages


@pytest.mark.parametrize(
    ("add_generation_prompt", "expected_kwargs"),
    [(True, {}), (False, {"add_generation_prompt": False})],
)
def test_resume_generation_prompt_option_without_partial_assistant(tmp_path, add_generation_prompt, expected_kwargs):
    trajectory_path = tmp_path / "incomplete.traj.json"
    write_trajectory(trajectory_path)
    model = RecordingToolcallModel(
        outputs=[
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
            )
        ]
    )

    assert (
        make_agent(model).resume(trajectory_path, add_generation_prompt=add_generation_prompt)["exit_status"]
        == "Submitted"
    )
    assert model.query_kwargs == [expected_kwargs]


def test_resume_resets_partial_completion_after_format_error(tmp_path):
    trajectory_path = tmp_path / "partial.traj.json"
    write_trajectory(
        trajectory_path,
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "reasoning_content": "Check missing cases.", "content": ""},
        ],
    )
    model = FormatErrorThenModel(outputs=[make_output("done", [{"command": _SUBMIT_COMMAND}])])
    agent = make_agent(model)

    assert agent.resume(trajectory_path, add_generation_prompt=False)["exit_status"] == "Submitted"
    assert model.query_kwargs == [{"add_generation_prompt": False}, {}]
    assert [message["role"] for message in agent.messages[-3:]] == ["user", "assistant", "exit"]
    assert agent.messages[-3]["extra"]["interrupt_type"] == "FormatError"


def test_resume_restores_current_limits(tmp_path):
    trajectory_path = tmp_path / "incomplete.traj.json"
    write_trajectory(trajectory_path, cost=0.5, n_calls=2)
    model = DeterministicModel(outputs=[])
    agent = make_agent(model, step_limit=2)

    assert agent.resume(trajectory_path)["exit_status"] == "LimitsExceeded"
    assert model.current_index == -1
    assert agent.n_calls == 2
    assert agent.cost == 0.5


def test_resume_restores_trailing_format_errors(tmp_path):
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
    agent = make_agent(FormatErrorModel(outputs=[]), max_consecutive_format_errors=2)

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
def test_resume_rejects_invalid_or_finished_trajectories(tmp_path, filename, case, error):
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
    agent = make_agent(model)

    with pytest.raises(ValueError, match=error):
        agent.resume(trajectory_path)
    assert model.current_index == -1
    assert agent.messages == []
