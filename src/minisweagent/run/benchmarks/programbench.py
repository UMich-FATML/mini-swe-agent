"""Run mini-SWE-agent on ProgramBench instances in batch mode."""

import concurrent.futures
import copy
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import traceback
from functools import cache
from pathlib import Path, PurePosixPath

import typer
from rich.live import Live

from minisweagent.agents import get_agent_class
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager
from minisweagent.run.benchmarks.utils.common import ProgressTrackingAgent
from minisweagent.utils.log import add_file_handler, logger
from minisweagent.utils.serialize import UNSET, recursive_merge

_HELP_TEXT = """Run mini-SWE-agent on ProgramBench instances.

Requires [bold green]programbench[/bold green] to be installed ([bold]pip install programbench[/bold]).
Output is compatible with [bold green]programbench eval[/bold green].
"""

DEFAULT_CONFIG_FILE = builtin_config_dir / "benchmarks" / "programbench.yaml"
_IMAGE_TAG = "task_cleanroom_v6"

app = typer.Typer(rich_markup_mode="rich", add_completion=False)


class ProgramBenchAgent(ProgressTrackingAgent):
    """Drops ``raw_output`` from tool-result messages to avoid bloating trajectories."""

    def serialize(self, *extra_dicts) -> dict:
        data = super().serialize(*extra_dicts)
        for msg in data.get("messages", []):
            extra = msg.get("extra", {})
            extra.pop("raw_output", None)
            for obs in extra.get("observations", []):
                obs.pop("raw_output", None)
        return data


@cache
def get_programbench_agent_class(agent_class: type) -> type:
    if agent_class is DefaultAgent:
        return ProgramBenchAgent
    return type(f"ProgramBench{agent_class.__name__}", (ProgramBenchAgent, agent_class), {"__module__": __name__})


def _copy_workspace_archive(env, dest: Path, *, src: str, exclude_executable: bool) -> None:
    container_id = getattr(env, "container_id", None)
    executable = getattr(getattr(env, "config", None), "executable", None)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    os.close(fd)
    temp_dest = Path(temp_name)
    try:
        if container_id and executable:
            container_tar = f"/tmp/_{dest.name}"
            exclude = "--exclude='./executable' " if exclude_executable else ""
            result = env.execute({"command": f"tar {exclude}-czf {container_tar} -C {src} ."})
            if result["returncode"] != 0:
                raise RuntimeError(f"Failed to archive workspace: {result['output']}")
            subprocess.run(
                [executable, "cp", f"{container_id}:{container_tar}", str(temp_dest)],
                check=True,
                capture_output=True,
                text=True,
            )
        elif sandbox_dir := getattr(env, "sandbox_dir", None):
            workspace = Path(sandbox_dir) / src.lstrip("/")
            subprocess.run(
                [
                    "tar",
                    *(["--exclude=./executable"] if exclude_executable else []),
                    "-czf",
                    str(temp_dest),
                    "-C",
                    str(workspace),
                    ".",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            raise RuntimeError("Workspace export requires a Docker container_id or Singularity sandbox_dir")
        temp_dest.replace(dest)
    finally:
        temp_dest.unlink(missing_ok=True)


def copy_submission(env, dest: Path, *, src: str = "/workspace") -> None:
    """Archive the evaluator input without the root executable."""
    _copy_workspace_archive(env, dest, src=src, exclude_executable=True)


def copy_workspace(env, dest: Path, *, src: str = "/workspace") -> None:
    """Archive the complete workspace for an exact advisor resume."""
    _copy_workspace_archive(env, dest, src=src, exclude_executable=False)


def _validate_workspace_archive(source: Path, *, exclude_executable: bool) -> None:
    with tarfile.open(source, "r:gz") as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe workspace archive path: {member.name}")
            parts = tuple(part for part in path.parts if part != ".")
            if exclude_executable and parts and parts[0] == "executable":
                raise ValueError("Submission archive must not contain the root executable")


def validate_submission_archive(source: Path) -> None:
    """Reject unsafe submissions and submissions containing the root executable."""
    _validate_workspace_archive(source, exclude_executable=True)


def validate_workspace_archive(source: Path) -> None:
    """Reject workspace archives that can escape the restored workspace."""
    _validate_workspace_archive(source, exclude_executable=False)


def restore_workspace(env, source: Path, *, dest: str = "/workspace") -> None:
    """Replace the clean workspace with a complete saved workspace."""
    validate_workspace_archive(source)
    container_id = getattr(env, "container_id", None)
    executable = getattr(getattr(env, "config", None), "executable", None)
    if container_id and executable:
        container_archive = "/tmp/_resume_workspace.tar.gz"
        container_workspace = "/tmp/_resume_workspace"
        subprocess.run(
            [executable, "cp", str(source.resolve()), f"{container_id}:{container_archive}"],
            check=True,
            capture_output=True,
            text=True,
        )
        result = env.execute(
            {
                "command": (
                    f"rm -rf {container_workspace} && mkdir {container_workspace} && "
                    f"tar -xzf {container_archive} -C {container_workspace} && "
                    f"mkdir -p {dest} && "
                    f"find {dest} -mindepth 1 -maxdepth 1 -exec rm -rf -- {{}} + && "
                    f"cp -a {container_workspace}/. {dest}/ && "
                    f"rm -rf {container_workspace} {container_archive}"
                )
            }
        )
        if result["returncode"] != 0:
            raise RuntimeError(f"Failed to restore workspace: {result['output']}")
    elif sandbox_dir := getattr(env, "sandbox_dir", None):
        workspace = Path(sandbox_dir) / dest.lstrip("/")
        workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".resume-workspace.", dir=sandbox_dir) as temporary:
            restored = Path(temporary)
            subprocess.run(
                ["tar", "-xzf", str(source.resolve()), "-C", str(restored)],
                check=True,
                capture_output=True,
                text=True,
            )
            for path in workspace.iterdir():
                shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
            shutil.copytree(restored, workspace, dirs_exist_ok=True, symlinks=True)
    else:
        raise RuntimeError("Workspace restore requires a Docker container_id or Singularity sandbox_dir")


def image_for_environment(instance: dict, environment_config: dict) -> str:
    """Return the runtime-specific ProgramBench cleanroom image reference."""
    image = f"{instance['image_name']}:{_IMAGE_TAG}"
    if environment_config.get("environment_class") == "singularity" and "://" not in image:
        image = f"docker://{image}"
    return image


def validate_generation_artifacts(trajectory_path: Path, submission_path: Path, workspace_path: Path) -> None:
    """Raise when generation failed at the harness or archive-export layer."""
    if not trajectory_path.is_file() or not submission_path.is_file() or not workspace_path.is_file():
        raise RuntimeError("Generation did not produce trajectory, submission, and workspace files")
    trajectory = json.loads(trajectory_path.read_text())
    info = trajectory.get("info", {})
    errors = {
        key: info[key]
        for key in ("traceback", "exception_str", "submission_copy_error", "workspace_copy_error")
        if info.get(key)
    }
    if errors:
        raise RuntimeError(f"Generation harness failed: {errors}")
    if not info.get("exit_status"):
        raise RuntimeError("Generation trajectory has no exit_status")
    validate_submission_archive(submission_path)
    validate_workspace_archive(workspace_path)


def process_instance(
    instance: dict,
    output_dir: Path,
    config: dict,
    progress_manager: RunBatchProgressManager,
) -> None:
    """Process a single ProgramBench instance."""
    iid = instance["instance_id"]
    instance_dir = output_dir / iid
    for filename in (f"{iid}.traj.json", "submission.tar.gz", "workspace.tar.gz"):
        (instance_dir / filename).unlink(missing_ok=True)

    progress_manager.on_instance_start(iid)
    progress_manager.update_instance_status(iid, "Starting environment")

    inst_config = copy.deepcopy(config)
    environment_config = inst_config.setdefault("environment", {})
    environment_config["image"] = image_for_environment(instance, environment_config)

    agent = None
    exit_status = None
    extra_info: dict = {}

    try:
        agent_config = dict(inst_config.get("agent", {}))
        model = get_model(config=inst_config.get("model", {}))
        env = get_environment(inst_config.get("environment", {}), default_type="docker")
        env.execute(
            {"command": 'git config user.name "mini-swe-agent" && git config user.email "mini-swe-agent@proton.me"'}
        )

        agent_class = get_agent_class(agent_config.pop("agent_class", "default"))
        agent_config["output_path"] = str(instance_dir / f"{iid}.traj.json")
        agent = get_programbench_agent_class(agent_class)(
            model,
            env,
            progress_manager=progress_manager,
            instance_id=iid,
            **agent_config,
        )
        agent.extra_template_vars = {"instance": instance}
        info = agent.run()
        exit_status = info.get("exit_status")
    except Exception as e:
        logger.error(f"Error processing instance {iid}: {e}", exc_info=True)
        exit_status = type(e).__name__
        extra_info = {"traceback": traceback.format_exc(), "exception_str": str(e)}
    finally:
        if agent is not None:
            try:
                copy_submission(agent.env, instance_dir / "submission.tar.gz")
            except Exception as e:
                logger.error(f"Failed to copy submission for {iid}: {e}", exc_info=True)
                extra_info["submission_copy_error"] = str(e)
            try:
                copy_workspace(agent.env, instance_dir / "workspace.tar.gz")
            except Exception as e:
                logger.error(f"Failed to copy workspace for {iid}: {e}", exc_info=True)
                extra_info["workspace_copy_error"] = str(e)
            traj_path = instance_dir / f"{iid}.traj.json"
            agent.save(traj_path, {"info": {"exit_status": exit_status, **extra_info}, "instance_id": iid})
            logger.info(f"Saved trajectory to '{traj_path}'")
        progress_manager.on_instance_end(iid, exit_status)


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    slice_spec: str = typer.Option("", "--slice", help="Slice specification (e.g., '0:5' for first 5 instances)", rich_help_panel="Data selection"),
    filter_spec: str = typer.Option("", "--filter", help="Filter instance IDs by regex", rich_help_panel="Data selection"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle instances", rich_help_panel="Data selection"),
    output: str = typer.Option("", "-o", "--output", help="Output directory", rich_help_panel="Basic"),
    workers: int = typer.Option(1, "-w", "--workers", help="Number of worker threads for parallel processing", rich_help_panel="Basic"),
    model: str | None = typer.Option(None, "-m", "--model", help="Model to use", rich_help_panel="Basic"),
    model_class: str | None = typer.Option(None, "--model-class", help="Model class to use", rich_help_panel="Advanced"),
    agent_class: str | None = typer.Option(None, "--agent-class", help="Agent class to use", rich_help_panel="Advanced"),
    redo_existing: bool = typer.Option(False, "--redo-existing", help="Redo existing instances", rich_help_panel="Data selection"),
    config_spec: list[str] = typer.Option([str(DEFAULT_CONFIG_FILE)], "-c", "--config", help="Config files (merged left to right)", rich_help_panel="Basic"),
    environment_class: str | None = typer.Option(None, "--environment-class", help="Environment type (e.g., docker, singularity)", rich_help_panel="Advanced"),
) -> None:
    # fmt: on
    from programbench.utils.instance_filters import filter_instances  # pylint: disable=import-error
    from programbench.utils.load_data import load_all_instances  # pylint: disable=import-error

    output_path = Path(output) if output else Path(f"programbench_results_{int(time.time())}")
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to {output_path}")
    add_file_handler(output_path / "minisweagent.log")

    instances = load_all_instances(include_tests=False)
    instances = filter_instances(instances, filter_spec=filter_spec, slice_spec=slice_spec, shuffle=shuffle)

    if not redo_existing:
        existing = set()
        for instance in instances:
            instance_dir = output_path / instance["instance_id"]
            try:
                validate_generation_artifacts(
                    instance_dir / f"{instance['instance_id']}.traj.json",
                    instance_dir / "submission.tar.gz",
                    instance_dir / "workspace.tar.gz",
                )
            except Exception:
                continue
            existing.add(instance["instance_id"])
        if existing:
            logger.info(f"Skipping {len(existing)} existing instances")
            instances = [i for i in instances if i["instance_id"] not in existing]

    logger.info(f"Running on {len(instances)} instances...")

    configs = [get_config_from_spec(spec) for spec in config_spec]
    configs.append({
        "agent": {"agent_class": agent_class or UNSET},
        "environment": {"environment_class": environment_class or UNSET},
        "model": {"model_name": model or UNSET, "model_class": model_class or UNSET},
    })
    config = recursive_merge(*configs)

    progress_manager = RunBatchProgressManager(len(instances), output_path / f"exit_statuses_{int(time.time())}.yaml")

    def process_futures(futures: dict[concurrent.futures.Future, str]):
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except concurrent.futures.CancelledError:
                pass
            except Exception as e:
                instance_id = futures[future]
                logger.error(f"Error in future for instance {instance_id}: {e}", exc_info=True)
                progress_manager.on_uncaught_exception(instance_id, e)

    with Live(progress_manager.render_group, refresh_per_second=4):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_instance, instance, output_path, config, progress_manager): instance[
                    "instance_id"
                ]
                for instance in instances
            }
            try:
                process_futures(futures)
            except KeyboardInterrupt:
                logger.info("Cancelling all pending jobs. Press ^C again to exit immediately.")
                for future in futures:
                    if not future.running() and not future.done():
                        future.cancel()
                process_futures(futures)


if __name__ == "__main__":
    app()
