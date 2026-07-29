import asyncio
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths
from typer.testing import CliRunner

from minisweagent.exceptions import Submitted
from minisweagent.run.benchmarks.frontierbench import (
    BridgeConfig,
    FrontierBenchAgent,
    FrontierBenchApptainerEnvironment,
    HarborEnvironmentBridge,
    app,
    load_image_manifest,
    select_tasks,
    validate_image_manifest,
)
from minisweagent.run.utilities.mini_extra import subcommands


def _git(checkout: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_task(checkout: Path, name: str, *, gpus: int = 0, compose: bool = False) -> None:
    task = checkout / "tasks" / name
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text(f"[environment]\ngpus = {gpus}\n")
    (task / "environment" / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n")
    if compose:
        (task / "environment" / "docker-compose.yaml").write_text("services: {}\n")


def _init_checkout(tmp_path: Path) -> Path:
    checkout = tmp_path / "frontier-bench"
    checkout.mkdir()
    _git(checkout, "init", "-q")
    _git(checkout, "config", "user.name", "Test")
    _git(checkout, "config", "user.email", "test@example.com")
    _write_task(checkout, "alpha")
    _git(checkout, "add", "tasks")
    _git(checkout, "commit", "-qm", "test dataset")
    return checkout


def _write_manifest(checkout: Path, image_path: str = ".sif-cache/alpha.sif", *, tree: str | None = None) -> Path:
    manifest_path = checkout / ".sif-cache" / "manifest.json"
    manifest_path.parent.mkdir(exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_commit": _git(checkout, "rev-parse", "HEAD"),
                "images": {
                    "alpha": {
                        "path": image_path,
                        "environment_tree": tree or _git(checkout, "rev-parse", "HEAD:tasks/alpha/environment"),
                    }
                },
            }
        )
    )
    return manifest_path


def test_select_tasks_excludes_compose_and_gpu_before_slicing(tmp_path):
    checkout = tmp_path / "frontier-bench"
    _write_task(checkout, "alpha")
    _write_task(checkout, "beta", gpus=1)
    _write_task(checkout, "compose", compose=True)
    _write_task(checkout, "gamma")

    selection = select_tasks(checkout, slice_spec="1:")

    assert selection.task_names == ["gamma"]
    assert selection.unsupported == {
        "beta": "GPU tasks are not supported",
        "compose": "Docker Compose environments are not supported",
    }
    assert select_tasks(checkout, shuffle=True).task_names == select_tasks(checkout, shuffle=True).task_names


def test_select_tasks_reports_unsupported_only_match(tmp_path):
    checkout = tmp_path / "frontier-bench"
    _write_task(checkout, "gpu", gpus=1)

    with pytest.raises(ValueError, match="unsupported matches.*GPU tasks"):
        select_tasks(checkout, filter_spec="gpu")


def test_validate_image_manifest_checks_git_identity_and_selected_files(tmp_path):
    checkout = _init_checkout(tmp_path)
    image = checkout / ".sif-cache" / "alpha.sif"
    image.parent.mkdir(exist_ok=True)
    image.write_bytes(b"sif")
    manifest_path = _write_manifest(checkout)

    manifest, images = validate_image_manifest(checkout, manifest_path, ["alpha"], inspect=False)

    assert manifest == load_image_manifest(manifest_path)
    assert images == {"alpha": str(image.resolve())}

    (checkout / "tasks" / "alpha" / "task.toml").write_text("[environment]\ngpus = 0\ncpus = 2\n")
    with pytest.raises(ValueError, match="task files are dirty"):
        validate_image_manifest(checkout, manifest_path, ["alpha"], inspect=False)


def test_validate_image_manifest_rejects_path_escape_and_stale_tree(tmp_path):
    checkout = _init_checkout(tmp_path)
    outside = checkout / "outside.sif"
    outside.write_bytes(b"sif")

    with pytest.raises(ValueError, match="inside"):
        validate_image_manifest(checkout, _write_manifest(checkout, "../outside.sif"), ["alpha"], inspect=False)

    image = checkout / ".sif-cache" / "alpha.sif"
    image.write_bytes(b"sif")
    with pytest.raises(ValueError, match="environment tree"):
        validate_image_manifest(checkout, _write_manifest(checkout, tree="stale"), ["alpha"], inspect=False)


class RecordingEnvironment:
    def __init__(self):
        self.calls: list[dict] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append({"command": command, "cwd": cwd, "env": env, "timeout_sec": timeout_sec})
        return ExecResult(stdout="out", stderr="err", return_code=7)


@pytest.mark.asyncio
async def test_environment_bridge_executes_on_harbor_loop():
    environment = RecordingEnvironment()
    bridge = HarborEnvironmentBridge(
        environment,  # type: ignore[arg-type]
        asyncio.get_running_loop(),
        BridgeConfig(cwd="/app", timeout=17, env={"KEY": "value"}),
    )

    assert await asyncio.to_thread(bridge.execute, {"command": "work"}) == {
        "output": "out\nerr",
        "returncode": 7,
        "exception_info": "",
    }
    assert environment.calls == [{"command": "work", "cwd": "/app", "env": {"KEY": "value"}, "timeout_sec": 17}]


@pytest.mark.asyncio
async def test_environment_bridge_recognizes_submission():
    class SubmissionEnvironment:
        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            return ExecResult(stdout="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nanswer", return_code=0)

    bridge = HarborEnvironmentBridge(
        SubmissionEnvironment(),  # type: ignore[arg-type]
        asyncio.get_running_loop(),
        BridgeConfig(),
    )

    with pytest.raises(Submitted):
        await asyncio.to_thread(bridge.execute, {"command": "submit"})


@pytest.mark.asyncio
async def test_environment_bridge_cancels_in_flight_execution():
    class BlockingEnvironment:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            self.started.set()
            await self.release.wait()
            return ExecResult(stdout="", return_code=0)

    environment = BlockingEnvironment()
    bridge = HarborEnvironmentBridge(
        environment,  # type: ignore[arg-type]
        asyncio.get_running_loop(),
        BridgeConfig(),
    )
    execution = asyncio.create_task(asyncio.to_thread(bridge.execute, {"command": "wait"}))
    await environment.started.wait()

    bridge.cancel()

    with pytest.raises(RuntimeError, match="cancelled"):
        await execution


class AgentEnvironment:
    def __init__(self, logs_dir: Path, archive_return_code: int = 0):
        self.logs_dir = logs_dir
        self.archive_return_code = archive_return_code
        self.commands: list[str] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append(command)
        if "workspace.tar.gz" in command:
            if self.archive_return_code:
                return ExecResult(stderr="archive failed", return_code=self.archive_return_code)
            with tarfile.open(self.logs_dir / "workspace.tar.gz", "w:gz"):
                pass
            return ExecResult(stdout="", return_code=0)
        return ExecResult(stdout="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", return_code=0)


def _mini_config(outputs: list[dict]) -> dict:
    return {
        "agent": {
            "system_template": "system",
            "instance_template": "{{ task }}",
            "step_limit": 2,
            "cost_limit": 0,
        },
        "environment": {"cwd": "/app", "timeout": 10},
        "model": {
            "model_name": "deterministic",
            "model_class": "deterministic",
            "outputs": outputs,
        },
    }


@pytest.mark.asyncio
async def test_frontierbench_agent_writes_native_trajectory_and_workspace(tmp_path):
    logs_dir = tmp_path / "agent"
    logs_dir.mkdir()
    environment = AgentEnvironment(logs_dir)
    agent = FrontierBenchAgent(
        logs_dir=logs_dir,
        model_name="deterministic",
        mini_config=_mini_config(
            [
                {
                    "role": "assistant",
                    "content": "done",
                    "extra": {
                        "actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}],
                        "cost": 0.25,
                    },
                }
            ]
        ),
    )
    context = AgentContext()

    await agent.run("solve it", environment, context)  # type: ignore[arg-type]

    trajectory = json.loads((logs_dir / "mini-swe-agent.traj.json").read_text())
    assert trajectory["trajectory_format"] == "mini-swe-agent-1.1"
    assert trajectory["info"]["exit_status"] == "Submitted"
    assert context.cost_usd == 0.25
    assert context.metadata == {
        "api_calls": 1,
        "exit_status": "Submitted",
        "trajectory": "mini-swe-agent.traj.json",
        "workspace": "workspace.tar.gz",
    }
    assert (logs_dir / "workspace.tar.gz").is_file()
    assert any("tar -czf" in command and "-C /app ." in command for command in environment.commands)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outputs", "error_type", "message"),
    [
        (
            [{"role": "assistant", "content": "done", "extra": {"actions": [{"command": "submit"}]}}],
            RuntimeError,
            "Failed to archive",
        ),
        ([], IndexError, "list index out of range"),
    ],
)
async def test_workspace_failure_only_overrides_a_successful_agent_run(tmp_path, outputs, error_type, message):
    logs_dir = tmp_path / "agent"
    logs_dir.mkdir()
    agent = FrontierBenchAgent(
        logs_dir=logs_dir,
        model_name="deterministic",
        mini_config=_mini_config(outputs),
    )

    with pytest.raises(error_type, match=message):
        await agent.run("solve it", AgentEnvironment(logs_dir, archive_return_code=2), AgentContext())  # type: ignore[arg-type]


def test_apptainer_environment_injects_selected_sif(tmp_path):
    environment_dir = tmp_path / "environment"
    environment_dir.mkdir()
    (environment_dir / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n")
    sif = tmp_path / "alpha.sif"
    sif.write_bytes(b"sif")

    environment = FrontierBenchApptainerEnvironment(
        environment_dir=environment_dir,
        environment_name="alpha",
        session_id="test",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(),
        sif_images={"alpha": str(sif)},
        manifest_digest="digest",
        source_commit="commit",
    )

    assert environment.task_env_config.docker_image == str(sif)
    assert environment.manifest_digest == "digest"
    assert environment.source_commit == "commit"


@pytest.mark.skipif(
    not os.getenv("FRONTIERBENCH_TEST_SIF") or not shutil.which("apptainer"),
    reason="FRONTIERBENCH_TEST_SIF and apptainer are required",
)
def test_supplied_sif_is_inspectable_by_apptainer():
    subprocess.run(
        [shutil.which("apptainer"), "inspect", os.environ["FRONTIERBENCH_TEST_SIF"]],
        check=True,
        capture_output=True,
        text=True,
    )


def test_frontierbench_cli_is_registered_and_has_expected_options():
    assert any(aliases == ["frontierbench"] for _, aliases, _ in subcommands)
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert all(option in result.stdout for option in ("--dataset-path", "--image-manifest", "--no-save-workspace"))
