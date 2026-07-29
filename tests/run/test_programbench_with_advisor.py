import json
import tarfile

import pytest
from typer.testing import CliRunner

from minisweagent import package_dir
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from minisweagent.run.benchmarks.programbench_with_advisor import (
    advisor_decision,
    app,
    classify_evaluation,
    copy_resume_attempt,
    evaluation_command,
    process_instance,
    rewind_trajectory,
    snapshot_attempt,
    validate_resume_artifacts,
)
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager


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


def write_saved_attempt(root, instance_id, *, evaluation=True):
    from programbench.eval.eval import TestResult

    instance_dir = root / instance_id
    instance_dir.mkdir(parents=True)
    trajectory_path = instance_dir / f"{instance_id}.traj.json"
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
                    {"role": "assistant", "content": "done", "extra": {"cost": 0.4}},
                    {"role": "exit", "extra": {"exit_status": "Submitted"}},
                ],
                "trajectory_format": "mini-swe-agent-1.1",
                "instance_id": instance_id,
            }
        )
    )
    source = root / "source"
    source.mkdir(exist_ok=True)
    (source / "compile.sh").write_text("#!/bin/sh\n")
    (source / "executable").write_text("saved candidate")
    with tarfile.open(instance_dir / "submission.tar.gz", "w:gz") as archive:
        archive.add(source / "compile.sh", arcname="./compile.sh")
    with tarfile.open(instance_dir / "workspace.tar.gz", "w:gz") as archive:
        archive.add(source / "compile.sh", arcname="./compile.sh")
        archive.add(source / "executable", arcname="./executable")
    if evaluation:
        write_evaluation(
            instance_dir / f"{instance_id}.eval.json",
            test_results=[TestResult(name="passing", branch="main", status="passed", extra={})],
            test_branches=["main"],
        )
    return instance_dir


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


def test_rewind_trajectory_does_not_inject_workspace_commentary(tmp_path):
    trajectory_path = tmp_path / "instance.traj.json"
    trajectory_path.write_text(
        json.dumps(
            {
                "info": {
                    "model_stats": {"instance_cost": 1.0, "api_calls": 1},
                    "exit_status": "Submitted",
                    "submission": "done",
                },
                "messages": [
                    {"role": "assistant", "content": "done", "extra": {"cost": 0.25}},
                    {"role": "exit", "extra": {"exit_status": "Submitted"}},
                ],
            }
        )
    )

    rewind_trajectory(trajectory_path, ["fix the parser"])

    reasoning = json.loads(trajectory_path.read_text())["messages"][-1]["reasoning_content"]
    assert reasoning == (
        "Let me perform a few final checks to make sure everything is in order:\n1. fix the parser"
    )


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
        (instance_dir / "workspace.tar.gz").write_text(f"workspace {attempt}")
        snapshot_attempt(instance_dir, instance_id, attempt)

    for attempt in range(1, 5):
        attempt_dir = instance_dir / "attempts" / f"{attempt:03d}"
        assert (attempt_dir / f"{instance_id}.traj.json").read_text() == f"trajectory {attempt}"
        assert (attempt_dir / f"{instance_id}.eval.json").read_text() == f"evaluation {attempt}"
        assert (attempt_dir / "submission.tar.gz").read_text() == f"submission {attempt}"
        assert (attempt_dir / "workspace.tar.gz").read_text() == f"workspace {attempt}"
    assert (instance_dir / f"{instance_id}.traj.json").read_text() == "trajectory 4"


def test_snapshot_attempt_does_not_copy_stale_artifacts_after_export_failure(tmp_path):
    instance_id = "owner__name.commit"
    instance_dir = tmp_path / instance_id
    instance_dir.mkdir()
    (instance_dir / f"{instance_id}.traj.json").write_text("new trajectory")
    (instance_dir / f"{instance_id}.eval.json").write_text("old evaluation")
    (instance_dir / "submission.tar.gz").write_text("old submission")
    (instance_dir / "workspace.tar.gz").write_text("old workspace")

    attempt_dir = snapshot_attempt(
        instance_dir,
        instance_id,
        2,
        include_submission=False,
        include_workspace=False,
        include_evaluation=False,
    )

    assert (attempt_dir / f"{instance_id}.traj.json").read_text() == "new trajectory"
    assert not (attempt_dir / f"{instance_id}.eval.json").exists()
    assert not (attempt_dir / "submission.tar.gz").exists()
    assert not (attempt_dir / "workspace.tar.gz").exists()


def test_copy_resume_attempt_requires_artifacts_and_leaves_source_immutable(tmp_path):
    instance_id = "owner__name.commit"
    source_root = tmp_path / "source-results"
    source_dir = write_saved_attempt(source_root, instance_id, evaluation=False)
    source_contents = {path.name: path.read_bytes() for path in source_dir.iterdir()}
    destination = tmp_path / "advisor-results" / instance_id
    destination.mkdir(parents=True)

    assert copy_resume_attempt(source_root, destination, instance_id) == ("Submitted", False)
    assert (destination / f"{instance_id}.traj.json").is_file()
    assert (destination / "submission.tar.gz").is_file()
    assert (destination / "workspace.tar.gz").is_file()
    assert not (destination / f"{instance_id}.eval.json").exists()
    assert {path.name: path.read_bytes() for path in source_dir.iterdir()} == source_contents

    with pytest.raises(RuntimeError, match="missing__instance"):
        validate_resume_artifacts(source_root, "missing__instance")

    (source_dir / "workspace.tar.gz").unlink()
    with pytest.raises(RuntimeError, match="workspace"):
        validate_resume_artifacts(source_root, instance_id)


def test_seeded_passing_attempt_skips_model_and_environment_creation(tmp_path):
    instance_id = "owner__name.commit"
    source_root = tmp_path / "source-results"
    source_dir = write_saved_attempt(source_root, instance_id)
    source_contents = {path.name: path.read_bytes() for path in source_dir.iterdir()}
    output_dir = tmp_path / "advisor-results"
    status_path = tmp_path / "statuses.yaml"

    process_instance(
        {"instance_id": instance_id, "image_name": "unused/image"},
        {"instance_id": instance_id, "branches": {"main": {"ignored": False}}},
        output_dir,
        {
            "agent": {"agent_class": "does-not-exist"},
            "environment": {"environment_class": "does-not-exist"},
            "model": {"model_class": "does-not-exist"},
        },
        RunBatchProgressManager(1, status_path),
        source_root,
    )

    destination = output_dir / instance_id
    assert (destination / "attempts" / "001" / f"{instance_id}.traj.json").read_bytes() == source_contents[
        f"{instance_id}.traj.json"
    ]
    assert (destination / "attempts" / "001" / "submission.tar.gz").read_bytes() == source_contents[
        "submission.tar.gz"
    ]
    assert (destination / "attempts" / "001" / "workspace.tar.gz").read_bytes() == source_contents[
        "workspace.tar.gz"
    ]
    assert "AdvisorPassed" in status_path.read_text()
    assert {path.name: path.read_bytes() for path in source_dir.iterdir()} == source_contents


def test_seeded_malformed_evaluation_is_not_silently_rerun(tmp_path):
    instance_id = "owner__name.commit"
    source_root = tmp_path / "source-results"
    source_dir = write_saved_attempt(source_root, instance_id)
    evaluation_path = source_dir / f"{instance_id}.eval.json"
    evaluation_path.write_text("malformed")
    source_contents = {path.name: path.read_bytes() for path in source_dir.iterdir()}
    output_dir = tmp_path / "advisor-results"
    status_path = tmp_path / "statuses.yaml"

    process_instance(
        {"instance_id": instance_id, "image_name": "unused/image"},
        {"instance_id": instance_id, "branches": {"main": {"ignored": False}}},
        output_dir,
        {
            "agent": {"agent_class": "does-not-exist"},
            "environment": {"environment_class": "does-not-exist"},
            "model": {"model_class": "does-not-exist"},
        },
        RunBatchProgressManager(1, status_path),
        source_root,
    )

    destination = output_dir / instance_id
    assert (destination / f"{instance_id}.eval.json").read_text() == "malformed"
    assert (destination / "attempts" / "001" / f"{instance_id}.eval.json").read_text() == "malformed"
    assert json.loads((destination / f"{instance_id}.traj.json").read_text())["info"]["evaluation_error"]
    assert "AdvisorEvaluationInconclusive" in status_path.read_text()
    assert {path.name: path.read_bytes() for path in source_dir.iterdir()} == source_contents


@pytest.mark.parametrize(
    ("script_name", "default_resume_dir"),
    [
        ("programbench_advisor_glm52.sbatch", "programbench_results_glm52"),
        ("programbench_advisor_kimi_k3.sbatch", "programbench_results_kimi_k3"),
    ],
)
def test_advisor_launchers_resume_from_configurable_generation_results(script_name, default_resume_dir):
    script = (package_dir.parent.parent / "scripts" / script_name).read_text()

    assert f'PROGRAMBENCH_RESUME_DIR:-${{ADVISOR_ROOT}}/{default_resume_dir}' in script
    assert '--resume-from "${RESUME_DIR}"' in script
    assert '"${ATTEMPT_DIR}/workspace.tar.gz"' in script


@pytest.mark.parametrize(
    ("script_name", "workspace_path"),
    [
        ("programbench_glm52.sbatch", "${RUN_DIR}/${INSTANCE_ID}/workspace.tar.gz"),
        ("programbench_kimi_k3.sbatch", "${RUN_DIR}/${INSTANCE_ID}/workspace.tar.gz"),
        ("programbench_advisor_glm52.sbatch", "${INSTANCE_DIR}/workspace.tar.gz"),
        ("programbench_advisor_kimi_k3.sbatch", "${INSTANCE_DIR}/workspace.tar.gz"),
    ],
)
def test_programbench_launchers_validate_workspace_archive(script_name, workspace_path):
    script = (package_dir.parent.parent / "scripts" / script_name).read_text()

    assert f'WORKSPACE="{workspace_path}"' in script
    assert "validate_generation_artifacts(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))" in script
    assert '"${TRAJECTORY}" "${SUBMISSION}" "${WORKSPACE}"' in script


def test_advisor_cli_exposes_resume_from_but_not_redo():
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "--redo-existing" not in result.stdout
    assert "--resume-from" in result.stdout
