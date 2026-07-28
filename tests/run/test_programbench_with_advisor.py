import json

import pytest
from typer.testing import CliRunner

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from minisweagent.run.benchmarks.programbench_with_advisor import (
    advisor_decision,
    app,
    classify_evaluation,
    evaluation_command,
    rewind_trajectory,
    snapshot_attempt,
)


class RecordingToolcallModel(DeterministicToolcallModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.query_kwargs: list[dict] = []

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.query_kwargs.append(kwargs)
        return super().query(messages, **kwargs)


def write_evaluation(path, *, test_results, **kwargs):
    from programbench.eval.eval import EvaluationResult

    path.write_text(EvaluationResult(test_results=test_results, **kwargs).model_dump_json(indent=2))


def test_rewind_trajectory_seeds_partial_assistant_and_resumes(tmp_path):
    trajectory_path = tmp_path / "instance.traj.json"
    trajectory_path.write_text(
        json.dumps(
            {
                "info": {
                    "model_stats": {"instance_cost": 1.25, "api_calls": 4},
                    "exit_status": "Submitted",
                    "submission": "done",
                },
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "task"},
                    {
                        "role": "assistant",
                        "reasoning_content": "submit",
                        "content": "",
                        "extra": {"cost": 0.4, "actions": [{"command": "submit"}]},
                    },
                    {
                        "role": "exit",
                        "content": "Submitted",
                        "extra": {"exit_status": "Submitted", "submission": "done"},
                    },
                ],
                "trajectory_format": "mini-swe-agent-1.1",
            }
        )
    )

    rewind_trajectory(trajectory_path, ["check a", "check b", "check c", "check d"])

    trajectory = json.loads(trajectory_path.read_text())
    assert trajectory["messages"][-1] == {
        "role": "assistant",
        "reasoning_content": (
            "Let me perform a few final checks to make sure everything is in order:\n1. check a\n2. check b\n3. check c"
        ),
        "content": "",
    }
    assert trajectory["info"]["exit_status"] == ""
    assert trajectory["info"]["submission"] == ""
    assert trajectory["info"]["model_stats"]["api_calls"] == 3
    assert trajectory["info"]["model_stats"]["instance_cost"] == pytest.approx(0.85)

    model = RecordingToolcallModel(
        outputs=[
            make_toolcall_output(
                "checked",
                [
                    {
                        "id": "call_check",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "printf checked"}'},
                    }
                ],
                [{"command": "printf checked", "tool_call_id": "call_check"}],
            ),
            make_toolcall_output(
                "done",
                [
                    {
                        "id": "call_submit",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps(
                                {"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nresumed\\n'"}
                            ),
                        },
                    }
                ],
                [
                    {
                        "command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nresumed\\n'",
                        "tool_call_id": "call_submit",
                    }
                ],
            ),
        ]
    )
    agent = DefaultAgent(
        model,
        LocalEnvironment(),
        system_template="system",
        instance_template="task",
        output_path=trajectory_path,
        cost_limit=10,
    )

    assert agent.resume(trajectory_path, add_generation_prompt=False)["exit_status"] == "Submitted"
    assert model.query_kwargs == [{"add_generation_prompt": False}, {}]
    assert agent.messages[2]["reasoning_content"].startswith("Let me perform a few final checks")
    assert agent.messages[2]["content"] == "checked"


def test_rewind_trajectory_preserves_invalid_file(tmp_path):
    trajectory_path = tmp_path / "invalid.traj.json"
    trajectory_path.write_text(
        json.dumps(
            {
                "messages": [{"role": "exit", "extra": {"exit_status": "Submitted"}}],
                "info": {"exit_status": "Submitted"},
            }
        )
    )
    original = trajectory_path.read_text()

    with pytest.raises(ValueError, match="submitted assistant"):
        rewind_trajectory(trajectory_path, ["hint"])
    assert trajectory_path.read_text() == original


def test_classify_evaluation_filters_inactive_and_ignored_tests(tmp_path):
    from programbench.eval.eval import TestResult

    evaluation_path = tmp_path / "instance.eval.json"
    write_evaluation(
        evaluation_path,
        test_results=[
            TestResult(name="passing", branch="main", status="passed", extra={}),
            TestResult(name="ignored", branch="main", status="failure", extra={"hint": "ignore me"}),
            TestResult(name="inactive", branch="old", status="failure", extra={"hint": "ignore branch"}),
        ],
        test_branches=["main", "old"],
    )
    instance = {
        "branches": {
            "main": {"ignored": False, "ignored_tests": [{"name": "ignored"}]},
            "old": {"ignored": True},
        }
    }

    assert classify_evaluation(evaluation_path, instance) == ("pass", [])


def test_classify_evaluation_returns_first_three_unique_hints(tmp_path):
    from programbench.eval.eval import TestResult

    evaluation_path = tmp_path / "instance.eval.json"
    write_evaluation(
        evaluation_path,
        test_results=[
            TestResult(name="a", branch="main", status="failure", extra={"hint": "first"}),
            TestResult(name="b", branch="main", status="error", extra={"hint": "first"}),
            TestResult(name="c", branch="main", status="failure", extra={"hint": "second"}),
            TestResult(name="d", branch="main", status="failure", extra={"hint": "third"}),
            TestResult(name="e", branch="main", status="failure", extra={"hint": "fourth"}),
        ],
        test_branches=["main"],
    )

    assert classify_evaluation(evaluation_path, {"branches": {"main": {"ignored": False}}}) == (
        "fail",
        ["first", "second", "third"],
    )


@pytest.mark.parametrize(
    ("test_results", "extra"),
    [
        ([], {"error_code": "compile_failed"}),
        ([{"name": "a", "branch": "main", "status": "system_error", "extra": {}}], {}),
        ([{"name": "a", "branch": "main", "status": "failure", "extra": {}}], {}),
        (
            [{"name": "a", "branch": "main", "status": "failure", "extra": {"hint": "actionable"}}],
            {"test_branch_errors": {"main": [{"error_code": "harness", "error_details": "failed"}]}},
        ),
    ],
)
def test_classify_evaluation_stops_on_inconclusive_results(tmp_path, test_results, extra):
    from programbench.eval.eval import TestResult

    evaluation_path = tmp_path / "instance.eval.json"
    write_evaluation(
        evaluation_path,
        test_results=[TestResult.model_validate(result) for result in test_results],
        test_branches=["main"],
        **extra,
    )

    assert classify_evaluation(evaluation_path, {"branches": {"main": {"ignored": False}}}) == (
        "inconclusive",
        [],
    )


@pytest.mark.parametrize(
    ("attempt", "exit_status", "evaluation_status", "expected"),
    [
        (1, "Submitted", "pass", "AdvisorPassed"),
        (1, "LimitsExceeded", "fail", "LimitsExceeded"),
        (1, "Submitted", "inconclusive", "AdvisorEvaluationInconclusive"),
        (1, "Submitted", "fail", "resume"),
        (2, "Submitted", "fail", "resume"),
        (3, "Submitted", "fail", "resume"),
        (4, "Submitted", "fail", "AdvisorLimitReached"),
    ],
)
def test_advisor_decision_allows_three_resumes(attempt, exit_status, evaluation_status, expected):
    assert advisor_decision(attempt, exit_status, evaluation_status) == expected


def test_evaluation_command_isolated_by_instance_and_runtime(tmp_path):
    docker = evaluation_command(
        tmp_path,
        "owner__name.abc+123",
        {"environment_class": "docker", "executable": "podman"},
    )
    singularity = evaluation_command(
        tmp_path,
        "owner__name.abc+123",
        {"environment_class": "singularity", "executable": "apptainer"},
    )

    assert docker[:5] == ["pixi", "run", "--as-is", "programbench", "eval"]
    assert docker[docker.index("--filter") + 1] == r"^owner__name\.abc\+123$"
    assert docker[docker.index("--runtime") + 1] == "docker"
    assert docker[docker.index("--container-executable") + 1] == "podman"
    assert singularity[singularity.index("--runtime") + 1] == "apptainer"


def test_snapshot_attempt_keeps_four_immutable_bundles(tmp_path):
    instance_id = "owner__name.commit"
    instance_dir = tmp_path / instance_id
    instance_dir.mkdir()

    for attempt in range(1, 5):
        (instance_dir / f"{instance_id}.traj.json").write_text(f"trajectory {attempt}")
        (instance_dir / f"{instance_id}.eval.json").write_text(f"evaluation {attempt}")
        (instance_dir / "submission.tar.gz").write_text(f"submission {attempt}")
        snapshot_attempt(instance_dir, instance_id, attempt)

    for attempt in range(1, 5):
        attempt_dir = instance_dir / "attempts" / f"{attempt:03d}"
        assert (attempt_dir / f"{instance_id}.traj.json").read_text() == f"trajectory {attempt}"
        assert (attempt_dir / f"{instance_id}.eval.json").read_text() == f"evaluation {attempt}"
        assert (attempt_dir / "submission.tar.gz").read_text() == f"submission {attempt}"
    assert (instance_dir / f"{instance_id}.traj.json").read_text() == "trajectory 4"


def test_snapshot_attempt_does_not_copy_stale_artifacts_after_export_failure(tmp_path):
    instance_id = "owner__name.commit"
    instance_dir = tmp_path / instance_id
    instance_dir.mkdir()
    (instance_dir / f"{instance_id}.traj.json").write_text("new trajectory")
    (instance_dir / f"{instance_id}.eval.json").write_text("old evaluation")
    (instance_dir / "submission.tar.gz").write_text("old submission")

    attempt_dir = snapshot_attempt(
        instance_dir,
        instance_id,
        2,
        include_submission=False,
        include_evaluation=False,
    )

    assert (attempt_dir / f"{instance_id}.traj.json").read_text() == "new trajectory"
    assert not (attempt_dir / f"{instance_id}.eval.json").exists()
    assert not (attempt_dir / "submission.tar.gz").exists()


def test_advisor_cli_does_not_expose_resume_or_redo():
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "--redo-existing" not in result.stdout
    assert "--resume" not in result.stdout
