"""Run mini-SWE-agent on ProgramBench with evaluation-guided resumptions."""

import concurrent.futures
import copy
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path
from typing import Literal

import typer
from rich.live import Live

from minisweagent.agents import get_agent_class
from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.run.benchmarks.programbench import (
    DEFAULT_CONFIG_FILE,
    copy_submission,
    copy_workspace,
    get_programbench_agent_class,
    image_for_environment,
    restore_workspace,
    validate_generation_artifacts,
)
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager
from minisweagent.utils.log import add_file_handler, logger
from minisweagent.utils.serialize import UNSET, recursive_merge

_HELP_TEXT = """Run mini-SWE-agent on ProgramBench with evaluation-guided resumptions.

Requires [bold green]programbench[/bold green] and [bold green]pixi[/bold green].
"""
_MAX_RESUMES = 3

app = typer.Typer(rich_markup_mode="rich", add_completion=False)
EvaluationStatus = Literal["pass", "fail", "inconclusive"]


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(temp_name)
    try:
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def rewind_trajectory(trajectory_path: Path, hints: list[str]) -> None:
    """Replace a submitted assistant turn with a partial reasoning turn."""
    if not hints:
        raise ValueError("Cannot rewind a trajectory without hints")
    trajectory = json.loads(trajectory_path.read_text())
    messages = trajectory.get("messages", [])
    if (
        len(messages) < 2
        or messages[-2].get("role") != "assistant"
        or messages[-1].get("role") != "exit"
        or messages[-1].get("extra", {}).get("exit_status") != "Submitted"
    ):
        raise ValueError("Trajectory must end with a submitted assistant turn and exit message")
    info = trajectory.get("info", {})
    if info.get("exit_status") != "Submitted":
        raise ValueError("Trajectory exit status must be Submitted")
    model_stats = info.get("model_stats", {})
    n_calls = model_stats.get("api_calls")
    cost = model_stats.get("instance_cost")
    removed_cost = messages[-2].get("extra", {}).get("cost", 0.0)
    if not isinstance(n_calls, int) or isinstance(n_calls, bool) or n_calls < 1:
        raise ValueError("Trajectory must contain at least one API call")
    if (
        not isinstance(cost, (int, float))
        or isinstance(cost, bool)
        or not math.isfinite(cost)
        or not isinstance(removed_cost, (int, float))
        or isinstance(removed_cost, bool)
        or not math.isfinite(removed_cost)
        or removed_cost < 0
        or removed_cost > cost
    ):
        raise ValueError("Trajectory must contain valid model costs")
    trajectory["messages"] = messages[:-2] + [
        {
            "role": "assistant",
            "reasoning_content": (
                "Let me perform a few final checks to make sure everything is in order:\n"
                + "\n".join(f"{i}. {hint}" for i, hint in enumerate(hints[:3], 1))
            ),
            "content": "",
        }
    ]
    model_stats["api_calls"] = n_calls - 1
    model_stats["instance_cost"] = cost - removed_cost
    info["exit_status"] = ""
    info["submission"] = ""
    _write_json_atomic(trajectory_path, trajectory)


def classify_evaluation(evaluation_path: Path, instance: dict) -> tuple[EvaluationStatus, list[str]]:
    """Classify an evaluation and return up to three unique actionable hints."""
    from programbench.eval.eval import EvaluationResult
    from programbench.utils.load_data import get_active_branches, get_ignored_tests

    result = EvaluationResult.model_validate_json(evaluation_path.read_text())
    result = result.for_branches(get_active_branches(instance)).without_ignored(get_ignored_tests(instance))
    if result.error_code or result.test_branch_errors or result.n_system_errors or not len(result):
        return "inconclusive", []
    if result.score == 1.0:
        return "pass", []
    hints = []
    for test in result.test_results:
        hint = test.extra.get("hint")
        if (
            test.status in {"failure", "error"}
            and isinstance(hint, str)
            and (hint := hint.strip())
            and hint not in hints
        ):
            hints.append(hint)
            if len(hints) == 3:
                break
    return ("fail", hints) if hints else ("inconclusive", [])


def advisor_decision(attempt: int, exit_status: str | None, evaluation_status: EvaluationStatus) -> str:
    if evaluation_status == "pass":
        return "AdvisorPassed"
    if exit_status != "Submitted":
        return exit_status or "Unknown"
    if evaluation_status == "inconclusive":
        return "AdvisorEvaluationInconclusive"
    if attempt > _MAX_RESUMES:
        return "AdvisorLimitReached"
    return "resume"


def evaluation_command(output_dir: Path, instance_id: str, environment_config: dict) -> list[str]:
    environment_class = environment_config.get("environment_class", "docker")
    if environment_class not in {"docker", "singularity"}:
        raise ValueError("ProgramBench evaluation requires a docker or singularity environment")
    command = [
        "pixi",
        "run",
        "--as-is",
        "programbench",
        "eval",
        str(output_dir.resolve()),
        "--filter",
        f"^{re.escape(instance_id)}$",
        "--force",
        "--workers",
        "1",
        "--runtime",
        "apptainer" if environment_class == "singularity" else "docker",
    ]
    if executable := environment_config.get("executable"):
        command.extend(["--container-executable", executable])
    return command


def evaluate_submission(
    output_dir: Path,
    instance_id: str,
    instance: dict,
    environment_config: dict,
) -> tuple[EvaluationStatus, list[str]]:
    evaluation_path = output_dir / instance_id / f"{instance_id}.eval.json"
    evaluation_path.unlink(missing_ok=True)
    result = subprocess.run(
        evaluation_command(output_dir, instance_id, environment_config),
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        logger.info(result.stdout.rstrip())
    if result.stderr:
        logger.info(result.stderr.rstrip())
    if not evaluation_path.is_file():
        raise RuntimeError("ProgramBench evaluation did not produce an eval.json")
    return classify_evaluation(evaluation_path, instance)


def snapshot_attempt(
    instance_dir: Path,
    instance_id: str,
    attempt: int,
    *,
    include_submission: bool = True,
    include_workspace: bool = True,
    include_evaluation: bool = True,
) -> Path:
    attempt_dir = instance_dir / "attempts" / f"{attempt:03d}"
    attempt_dir.mkdir(parents=True)
    sources = [instance_dir / f"{instance_id}.traj.json"]
    if include_submission:
        sources.append(instance_dir / "submission.tar.gz")
    if include_workspace:
        sources.append(instance_dir / "workspace.tar.gz")
    if include_evaluation:
        sources.append(instance_dir / f"{instance_id}.eval.json")
    for source in sources:
        if source.is_file():
            shutil.copy2(source, attempt_dir / source.name)
    return attempt_dir


def validate_resume_artifacts(resume_from: Path, instance_id: str) -> tuple[Path, Path, Path, Path]:
    source_dir = resume_from / instance_id
    trajectory_path = source_dir / f"{instance_id}.traj.json"
    submission_path = source_dir / "submission.tar.gz"
    workspace_path = source_dir / "workspace.tar.gz"
    evaluation_path = source_dir / f"{instance_id}.eval.json"
    try:
        validate_generation_artifacts(trajectory_path, submission_path, workspace_path)
    except Exception as e:
        raise RuntimeError(f"Invalid resume artifacts for {instance_id} in {source_dir}: {e}") from e
    trajectory = json.loads(trajectory_path.read_text())
    if trajectory.get("instance_id") not in {None, instance_id}:
        raise RuntimeError(
            f"Invalid resume artifacts for {instance_id}: trajectory belongs to {trajectory['instance_id']}"
        )
    return trajectory_path, submission_path, workspace_path, evaluation_path


def copy_resume_attempt(resume_from: Path, instance_dir: Path, instance_id: str) -> tuple[str | None, bool]:
    trajectory_path, submission_path, workspace_path, evaluation_path = validate_resume_artifacts(
        resume_from, instance_id
    )
    if trajectory_path.parent.resolve() == instance_dir.resolve():
        raise ValueError("Resume source and output directories must differ")
    shutil.copy2(trajectory_path, instance_dir / trajectory_path.name)
    shutil.copy2(submission_path, instance_dir / submission_path.name)
    shutil.copy2(workspace_path, instance_dir / workspace_path.name)
    if evaluation_path.is_file():
        shutil.copy2(evaluation_path, instance_dir / evaluation_path.name)
    return json.loads(trajectory_path.read_text()).get("info", {}).get("exit_status"), evaluation_path.is_file()


def _update_trajectory_info(trajectory_path: Path, info: dict) -> None:
    trajectory = json.loads(trajectory_path.read_text())
    trajectory.setdefault("info", {}).update(info)
    _write_json_atomic(trajectory_path, trajectory)


def process_instance(
    instance: dict,
    evaluation_instance: dict,
    output_dir: Path,
    config: dict,
    progress_manager: RunBatchProgressManager,
    resume_from: Path | None = None,
) -> None:
    """Process one ProgramBench instance in an isolated advisor loop."""
    instance_id = instance["instance_id"]
    instance_dir = output_dir / instance_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = instance_dir / f"{instance_id}.traj.json"
    for path in (
        trajectory_path,
        instance_dir / f"{instance_id}.eval.json",
        instance_dir / "submission.tar.gz",
        instance_dir / "workspace.tar.gz",
    ):
        path.unlink(missing_ok=True)
    if (attempts_dir := instance_dir / "attempts").exists():
        shutil.rmtree(attempts_dir)

    progress_manager.on_instance_start(instance_id)
    progress_manager.update_instance_status(
        instance_id,
        "Loading saved attempt" if resume_from else "Starting environment",
    )

    instance_config = copy.deepcopy(config)
    environment_config = instance_config.setdefault("environment", {})
    environment_config["image"] = image_for_environment(instance, environment_config)
    agent = None
    batch_status = None

    try:
        start_attempt = 1
        if resume_from:
            exit_status, reused_evaluation = copy_resume_attempt(resume_from, instance_dir, instance_id)
            attempt_info: dict = {}
            try:
                if reused_evaluation:
                    progress_manager.update_instance_status(instance_id, "Reusing evaluation for attempt 1")
                    evaluation_status, hints = classify_evaluation(
                        instance_dir / f"{instance_id}.eval.json",
                        evaluation_instance,
                    )
                else:
                    progress_manager.update_instance_status(instance_id, "Evaluating attempt 1")
                    evaluation_status, hints = evaluate_submission(
                        output_dir,
                        instance_id,
                        evaluation_instance,
                        environment_config,
                    )
            except Exception as e:
                logger.error(f"Failed to evaluate saved submission for {instance_id}: {e}", exc_info=True)
                attempt_info = {
                    "evaluation_error": str(e),
                    "evaluation_traceback": traceback.format_exc(),
                }
                evaluation_status, hints = "inconclusive", []
                _update_trajectory_info(trajectory_path, attempt_info)
            snapshot_attempt(instance_dir, instance_id, 1)
            decision = advisor_decision(1, exit_status, evaluation_status)
            if decision != "resume":
                batch_status = decision
                return
            rewind_trajectory(trajectory_path, hints)
            start_attempt = 2

        progress_manager.update_instance_status(instance_id, "Starting environment")
        agent_config = dict(instance_config.get("agent", {}))
        model = get_model(config=instance_config.get("model", {}))
        environment = get_environment(environment_config, default_type="docker")
        if resume_from:
            progress_manager.update_instance_status(instance_id, "Restoring saved workspace")
            restore_workspace(environment, instance_dir / "workspace.tar.gz")
        environment.execute(
            {"command": 'git config user.name "mini-swe-agent" && git config user.email "mini-swe-agent@proton.me"'}
        )
        agent_class = get_agent_class(agent_config.pop("agent_class", "default"))
        agent_config["output_path"] = str(trajectory_path)
        agent = get_programbench_agent_class(agent_class)(
            model,
            environment,
            progress_manager=progress_manager,
            instance_id=instance_id,
            **agent_config,
        )
        agent.extra_template_vars = {"instance": instance}

        for attempt in range(start_attempt, _MAX_RESUMES + 2):
            progress_manager.update_instance_status(instance_id, f"Running attempt {attempt}")
            attempt_info: dict = {}
            try:
                info = agent.run() if attempt == 1 else agent.resume(trajectory_path, add_generation_prompt=False)
                exit_status = info.get("exit_status")
            except Exception as e:
                logger.error(f"Agent attempt failed for {instance_id}: {e}", exc_info=True)
                exit_status = type(e).__name__
                attempt_info = {"traceback": traceback.format_exc(), "exception_str": str(e)}

            agent.save(
                trajectory_path,
                {"info": {"exit_status": exit_status, **attempt_info}, "instance_id": instance_id},
            )
            (instance_dir / f"{instance_id}.eval.json").unlink(missing_ok=True)
            (instance_dir / "submission.tar.gz").unlink(missing_ok=True)
            (instance_dir / "workspace.tar.gz").unlink(missing_ok=True)
            try:
                progress_manager.update_instance_status(instance_id, f"Exporting attempt {attempt}")
                copy_submission(agent.env, instance_dir / "submission.tar.gz")
            except Exception as e:
                logger.error(f"Failed to copy submission for {instance_id}: {e}", exc_info=True)
                attempt_info["submission_copy_error"] = str(e)
                agent.save(
                    trajectory_path,
                    {"info": {"exit_status": exit_status, **attempt_info}, "instance_id": instance_id},
                )
                snapshot_attempt(
                    instance_dir,
                    instance_id,
                    attempt,
                    include_submission=False,
                    include_workspace=False,
                    include_evaluation=False,
                )
                batch_status = "SubmissionCopyError"
                break
            try:
                copy_workspace(agent.env, instance_dir / "workspace.tar.gz")
            except Exception as e:
                logger.error(f"Failed to copy workspace for {instance_id}: {e}", exc_info=True)
                attempt_info["workspace_copy_error"] = str(e)
                agent.save(
                    trajectory_path,
                    {"info": {"exit_status": exit_status, **attempt_info}, "instance_id": instance_id},
                )
                snapshot_attempt(
                    instance_dir,
                    instance_id,
                    attempt,
                    include_workspace=False,
                    include_evaluation=False,
                )
                batch_status = "WorkspaceCopyError"
                break

            try:
                progress_manager.update_instance_status(instance_id, f"Evaluating attempt {attempt}")
                evaluation_status, hints = evaluate_submission(
                    output_dir,
                    instance_id,
                    evaluation_instance,
                    environment_config,
                )
            except Exception as e:
                logger.error(f"Failed to evaluate submission for {instance_id}: {e}", exc_info=True)
                attempt_info |= {
                    "evaluation_error": str(e),
                    "evaluation_traceback": traceback.format_exc(),
                }
                evaluation_status, hints = "inconclusive", []
                agent.save(
                    trajectory_path,
                    {"info": {"exit_status": exit_status, **attempt_info}, "instance_id": instance_id},
                )

            snapshot_attempt(instance_dir, instance_id, attempt)
            decision = advisor_decision(attempt, exit_status, evaluation_status)
            if decision != "resume":
                batch_status = decision
                break
            rewind_trajectory(trajectory_path, hints)
    except Exception as e:
        logger.error(f"Error processing instance {instance_id}: {e}", exc_info=True)
        batch_status = type(e).__name__
        if agent is not None:
            agent.save(
                trajectory_path,
                {
                    "info": {
                        "exit_status": agent.messages[-1].get("extra", {}).get("exit_status", batch_status)
                        if agent.messages
                        else batch_status,
                        "traceback": traceback.format_exc(),
                        "exception_str": str(e),
                    },
                    "instance_id": instance_id,
                },
            )
        elif trajectory_path.is_file():
            _update_trajectory_info(
                trajectory_path,
                {
                    "exit_status": batch_status,
                    "traceback": traceback.format_exc(),
                    "exception_str": str(e),
                },
            )
    finally:
        progress_manager.on_instance_end(instance_id, batch_status)


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    slice_spec: str = typer.Option("", "--slice", help="Slice specification (e.g., '0:5' for first 5 instances)", rich_help_panel="Data selection"),
    filter_spec: str = typer.Option("", "--filter", help="Filter instance IDs by regex", rich_help_panel="Data selection"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle instances", rich_help_panel="Data selection"),
    output: str = typer.Option("", "-o", "--output", help="Output directory", rich_help_panel="Basic"),
    resume_from: str = typer.Option("", "--resume-from", help="Use saved trajectories, submissions, and workspaces as attempt 1", rich_help_panel="Basic"),
    workers: int = typer.Option(1, "-w", "--workers", help="Number of worker threads for parallel processing", rich_help_panel="Basic"),
    model: str | None = typer.Option(None, "-m", "--model", help="Model to use", rich_help_panel="Basic"),
    model_class: str | None = typer.Option(None, "--model-class", help="Model class to use", rich_help_panel="Advanced"),
    agent_class: str | None = typer.Option(None, "--agent-class", help="Agent class to use", rich_help_panel="Advanced"),
    config_spec: list[str] = typer.Option([str(DEFAULT_CONFIG_FILE)], "-c", "--config", help="Config files (merged left to right)", rich_help_panel="Basic"),
    environment_class: str | None = typer.Option(None, "--environment-class", help="Environment type (e.g., docker, singularity)", rich_help_panel="Advanced"),
) -> None:
    # fmt: on
    from programbench.utils.instance_filters import filter_instances
    from programbench.utils.load_data import load_all_instances

    output_path = Path(output) if output else Path(f"programbench_results_{int(time.time())}")
    resume_path = Path(resume_from).resolve() if resume_from else None
    if resume_path and output_path.resolve() == resume_path:
        raise typer.BadParameter("--resume-from and --output must be different directories")
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to {output_path}")
    add_file_handler(output_path / "minisweagent.log")

    instances = filter_instances(
        load_all_instances(include_tests=False),
        filter_spec=filter_spec,
        slice_spec=slice_spec,
        shuffle=shuffle,
    )
    existing = {
        instance["instance_id"]
        for instance in instances
        if all(
            (output_path / instance["instance_id"] / filename).exists()
            for filename in (
                f"{instance['instance_id']}.traj.json",
                "submission.tar.gz",
                "workspace.tar.gz",
            )
        )
    }
    if existing:
        logger.info(f"Skipping {len(existing)} existing instances")
        instances = [instance for instance in instances if instance["instance_id"] not in existing]
    if resume_path:
        for instance in instances:
            validate_resume_artifacts(resume_path, instance["instance_id"])
    logger.info(f"Running on {len(instances)} instances...")

    selected_ids = {instance["instance_id"] for instance in instances}
    evaluation_instances = {
        instance["instance_id"]: instance
        for instance in load_all_instances()
        if instance["instance_id"] in selected_ids
    }
    configs = [get_config_from_spec(spec) for spec in config_spec]
    configs.append(
        {
            "agent": {"agent_class": agent_class or UNSET},
            "environment": {"environment_class": environment_class or UNSET},
            "model": {"model_name": model or UNSET, "model_class": model_class or UNSET},
        }
    )
    config = recursive_merge(*configs)
    progress_manager = RunBatchProgressManager(
        len(instances),
        output_path / f"exit_statuses_{int(time.time())}.yaml",
    )

    def process_futures(futures: dict[concurrent.futures.Future, str]) -> None:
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
                executor.submit(
                    process_instance,
                    instance,
                    evaluation_instances[instance["instance_id"]],
                    output_path,
                    config,
                    progress_manager,
                    resume_path,
                ): instance["instance_id"]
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
