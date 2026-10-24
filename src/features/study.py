"""Run the feature study from a rosbag through figures and analysis text.

    .venv/bin/python -m features.study

Extracts each bag under ``data/`` into ``out/source``, writes the six-axis and
combined simulations under ``out/simulation``, scores ORB, SIFT, HOG, and BFM
into ``out/feature``, and copies the figures to ``out/feature/figures``.
Extraction, simulation, and scoring each run ``--jobs`` pieces at once. Each
worker keeps OpenCV on one thread so the processes do not fight over the same
cores. Existing extracts, simulations, and scores are kept. ``--force`` rebuilds
the simulations and scores. The text and figures are the input for a later
report; this command does not write that report.
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TypeVar

from simulate.sweep import AxisMotion, axis_motions, combined_motion, pick_frames, write_batch

from .errors import FeatureError
from .progress import Progress
from .recordings import discover, load_recording, write_recordings_report
from .simulator import run_manifest
from .transport import find_batches, load_trials, write_transport_report

_ROOT = Path(__file__).resolve().parents[2]
_AXIS_FIGURES = (
    "precision_by_axis.svg",
    "selected_precision_by_axis.svg",
    "correct_retention_by_axis.svg",
    "keypoint_retention_by_axis.svg",
    "vo_success_by_axis.svg",
    "vo_rotation_error_by_axis.svg",
    "vo_translation_error_by_axis.svg",
    "vo_direction_error_by_axis.svg",
    "vo_inliers_by_axis.svg",
    "vo_reprojection_by_axis.svg",
    "vo_depth_check_by_axis.svg",
)
_COMBINED_FIGURES = (
    "precision_by_recording.svg",
    "selected_precision_by_recording.svg",
    "vo_success_by_recording.svg",
    "vo_rotation_error_by_recording.svg",
    "vo_translation_error_by_recording.svg",
    "precision_vs_real_rotation.svg",
)
_Job = TypeVar("_Job")


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Run the feature study from bags to figures.")
    parser.add_argument("--frames", type=int, default=30, help="Source frames per recording")
    parser.add_argument(
        "--jobs",
        type=int,
        default=_default_jobs(),
        help="How many extracts, simulations, or scores run at once (default: one per CPU)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild simulations and scores even when they already exist",
    )
    parser.add_argument("--root", type=Path, default=_ROOT, help=argparse.SUPPRESS)
    namespace = parser.parse_args(arguments)
    root = namespace.root
    frames = namespace.frames
    jobs = namespace.jobs
    force = namespace.force
    if not isinstance(root, Path) or not isinstance(frames, int) or not isinstance(jobs, int):
        print("error: invalid arguments", file=sys.stderr)
        return 1
    if not isinstance(force, bool) or frames <= 0 or jobs <= 0:
        print("error: --frames and --jobs must be > 0", file=sys.stderr)
        return 1

    progress = Progress()
    try:
        _one_thread_per_process()
        bags = _bags(root)
        motions = len(axis_motions())
        total = len(bags) * (3 + 2 * motions) + 3
        progress.start(total)
        done = _extract_bags(root, bags, jobs, progress, 0)
        done = _simulate(root, bags, frames, force, jobs, progress, done)
        done = _score_axes(root, jobs, force, progress, done, len(bags) * motions)
        done = _write_axes(root, progress, done)
        done = _score_combined(root, bags, jobs, force, progress, done)
        done = _write_combined(root, progress, done)
        _copy_figures(root)
        progress.update(total, "copying figures")
        if done + 1 != total:
            progress.update(total, "done")
    except FeatureError as exc:
        progress.close()
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("wrote:")
    print(f"  {root / 'out' / 'source'}")
    print(f"  {root / 'out' / 'simulation'}")
    print(f"  {root / 'out' / 'feature'}")
    print(f"  {root / 'out' / 'feature' / 'figures'}")
    return 0


def _extract_bags(
    root: Path,
    bags: list[str],
    jobs: int,
    progress: Progress,
    done: int,
) -> int:
    python = _python(root)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    log_dir = root / "out" / "feature" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        bag for bag in bags if not (root / "out" / "source" / bag / "rgb_timestamps.csv").is_file()
    ]
    skipped = len(bags) - len(pending)
    if skipped:
        done += skipped
        progress.update(done, "extracts already present")
    if not pending:
        return done
    start = done

    def run(bag: str) -> None:
        _extract(root, python, env, bag, log_dir / f"{bag}.log")

    _map_threads(
        pending,
        jobs,
        run,
        lambda finished, _total: progress.update(start + finished, "extracting bags"),
    )
    return done + len(pending)


def _simulate(
    root: Path,
    bags: list[str],
    frames: int,
    force: bool,
    jobs: int,
    progress: Progress,
    done: int,
) -> int:
    motions = axis_motions()
    axis_jobs: list[tuple[str, str, str, tuple[int, ...], float]] = []
    axis_skipped = 0
    for bag in bags:
        folder = root / "out" / "simulation" / "axis" / bag
        if force and folder.exists():
            shutil.rmtree(folder)
        picked = _picked_frames(root / "out" / "source" / bag, frames)
        for motion in motions:
            destination = folder / motion.name
            if (destination / "simulation_ground_truth.json").is_file():
                axis_skipped += 1
                continue
            axis_jobs.append(
                (str(root / "out" / "source" / bag), str(destination), motion.name, picked, 1.0)
            )
    if axis_skipped:
        done += axis_skipped
        progress.update(done, "axis simulations already present")
    if axis_jobs:
        start = done
        _map_processes(
            axis_jobs,
            jobs,
            _simulate_job,
            lambda finished, _total: progress.update(start + finished, "simulating axis batches"),
        )
        done += len(axis_jobs)

    combined_jobs: list[tuple[str, str, str, tuple[int, ...], float]] = []
    combined_skipped = 0
    for bag in bags:
        destination = root / "out" / "simulation" / "combined" / bag
        if force and destination.exists():
            shutil.rmtree(destination)
        if (destination / "simulation_ground_truth.json").is_file():
            combined_skipped += 1
            continue
        picked = _picked_frames(root / "out" / "source" / bag, frames)
        combined_jobs.append(
            (str(root / "out" / "source" / bag), str(destination), "combined", picked, 1.0)
        )
    if combined_skipped:
        done += combined_skipped
        progress.update(done, "combined simulations already present")
    if combined_jobs:
        start = done
        _map_processes(
            combined_jobs,
            jobs,
            _simulate_job,
            lambda finished, _total: progress.update(
                start + finished, "simulating combined batches"
            ),
        )
        done += len(combined_jobs)
    return done


def _score_axes(
    root: Path,
    jobs: int,
    force: bool,
    progress: Progress,
    done: int,
    expected: int,
) -> int:
    sweep = root / "out" / "simulation" / "axis"
    batches = find_batches(sweep)
    if len(batches) != expected:
        raise FeatureError(f"expected {expected} axis batches under {sweep}, found {len(batches)}")
    pending = [
        (path, _axis_score(root, recording, motion))
        for recording, motion, path in batches
        if force or not _axis_score(root, recording, motion).is_file()
    ]
    skipped = len(batches) - len(pending)
    if skipped:
        done += skipped
        progress.update(done, "axis scores already present")
    if pending:
        start = done

        def on_progress(finished: int, _total: int) -> None:
            progress.update(start + finished, "scoring axis batches")

        _score_jobs(pending, jobs, on_progress)
        done += len(pending)
    return done


def _write_axes(root: Path, progress: Progress, done: int) -> int:
    progress.update(done, "writing six-axis figures")
    batches = find_batches(root / "out" / "simulation" / "axis")

    def results_csv(recording: str, motion: str, _path: Path) -> Path:
        return _axis_score(root, recording, motion)

    trials = load_trials(batches, results_csv)
    first = trials[0]
    per_batch = len(
        {
            trial.source_frame
            for trial in trials
            if trial.recording == first.recording
            and trial.axis == first.axis
            and trial.level == first.level
            and trial.method == first.method
        }
    )
    write_transport_report(
        trials,
        root / "out" / "feature" / "axis",
        "python3 -m features.study",
        per_batch,
    )
    done += 1
    progress.update(done, "writing six-axis figures")
    return done


def _score_combined(
    root: Path,
    bags: list[str],
    jobs: int,
    force: bool,
    progress: Progress,
    done: int,
) -> int:
    pending = [
        (root / "out" / "simulation" / "combined" / bag, _combined_score(root, bag))
        for bag in bags
        if force or not _combined_score(root, bag).is_file()
    ]
    skipped = len(bags) - len(pending)
    if skipped:
        done += skipped
        progress.update(done, "combined scores already present")
    if not pending:
        return done
    start = done

    def on_progress(finished: int, _total: int) -> None:
        progress.update(start + finished, "scoring combined batches")

    _score_jobs(pending, jobs, on_progress)
    return done + len(pending)


def _write_combined(root: Path, progress: Progress, done: int) -> int:
    progress.update(done, "writing combined figures")
    recordings = [
        load_recording(sim, extract, _combined_score(root, sim.name.removeprefix("sim_")))
        for sim, extract in discover(
            root / "out" / "simulation" / "combined",
            root / "out" / "source",
        )
    ]
    write_recordings_report(
        recordings,
        root / "out" / "feature" / "combined",
        "python3 -m features.study",
        block=1,
    )
    done += 1
    progress.update(done, "writing combined figures")
    return done


def _copy_figures(root: Path) -> None:
    figures = root / "out" / "feature" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    copies = [
        *((root / "out" / "feature" / "axis" / name, figures / name) for name in _AXIS_FIGURES),
        *(
            (root / "out" / "feature" / "combined" / name, figures / name)
            for name in _COMBINED_FIGURES
        ),
    ]
    for source, target in copies:
        if not source.is_file():
            raise FeatureError(f"missing figure: {source}")
        shutil.copy2(source, target)


def _extract(root: Path, python: Path, env: dict[str, str], bag: str, log: Path) -> None:
    output = root / "out" / "source" / bag
    if (output / "rgb_timestamps.csv").is_file():
        return
    db3 = root / "data" / f"{bag}.db3"
    if not db3.is_file():
        raise FeatureError(f"missing recording: {db3}")
    _run(python, ["-m", "extract_bag", str(db3), "--output", str(output)], root, env, log)


def _score_jobs(
    jobs: list[tuple[Path, Path]],
    workers: int,
    on_progress: Callable[[int, int], None],
) -> None:
    _map_processes(jobs, workers, _score_job, on_progress)


def _score_job(job: tuple[Path, Path]) -> str:
    """Score one batch into an explicit CSV. Top-level so workers can import it."""
    _one_thread_per_process()
    manifest, output = job
    output.parent.mkdir(parents=True, exist_ok=True)
    run_manifest(manifest, output, quiet=True)
    return output.name


def _run(python: Path, args: list[str], cwd: Path, env: dict[str, str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [str(python), *args]
    with log.open("a") as handle:
        handle.write("$ " + shlex.join(command) + "\n")
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        tail = log.read_text(errors="replace")[-2000:]
        raise FeatureError(f"{shlex.join(command)} failed (exit {completed.returncode})\n{tail}")


def _axis_score(root: Path, recording: str, motion: str) -> Path:
    return root / "out" / "feature" / "axis" / "batches" / recording / motion / "results.csv"


def _combined_score(root: Path, bag: str) -> Path:
    return root / "out" / "feature" / "combined" / "batches" / bag / "results.csv"


def _simulate_job(job: tuple[str, str, str, tuple[int, ...], float]) -> str:
    """Write one motion batch. Top-level so worker processes can import it."""
    _one_thread_per_process()
    dataset_s, out_s, motion_name, frames, height = job
    dataset = Path(dataset_s)
    try:
        write_batch(dataset, Path(out_s), list(frames), _motion(motion_name), height, dataset.name)
    except (OSError, ValueError) as exc:
        raise FeatureError(f"simulation failed for {out_s}: {exc}") from exc
    return out_s


def _map_threads(
    items: list[str],
    workers: int,
    function: Callable[[str], None],
    on_progress: Callable[[int, int], None],
) -> None:
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        _await([pool.submit(function, item) for item in items], on_progress)


def _map_processes(
    jobs: list[_Job],
    workers: int,
    function: Callable[[_Job], object],
    on_progress: Callable[[int, int], None],
) -> None:
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        _await([pool.submit(function, job) for job in jobs], on_progress)


def _await(futures: list[Future[object]], on_progress: Callable[[int, int], None]) -> None:
    try:
        for finished, future in enumerate(as_completed(futures), start=1):
            future.result()
            on_progress(finished, len(futures))
    except Exception:
        for future in futures:
            future.cancel()
        raise


def _motion(name: str) -> AxisMotion:
    if name == "combined":
        return combined_motion()
    for motion in axis_motions():
        if motion.name == name:
            return motion
    raise FeatureError(f"unknown motion {name}")


def _picked_frames(dataset: Path, count: int) -> tuple[int, ...]:
    table = dataset / "rgb_timestamps.csv"
    if not table.is_file():
        raise FeatureError(f"missing RGB table: {table}")
    with table.open(newline="") as handle:
        available = sum(1 for _ in csv.DictReader(handle))
    try:
        return tuple(pick_frames(count, available))
    except ValueError as exc:
        raise FeatureError(str(exc)) from exc


def _one_thread_per_process() -> None:
    """Keep numeric libraries on one thread. The process pool owns the parallelism."""
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, "1")
    import cv2

    cv2.setNumThreads(1)


def _default_jobs() -> int:
    count = os.cpu_count()
    return count if count is not None and count > 0 else 8


def _python(root: Path) -> Path:
    python = root / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FeatureError(f"missing {python}; run sh scripts/bootstrap_venv.sh")
    return python


def _bags(root: Path) -> list[str]:
    names = sorted(path.stem for path in (root / "data").glob("*.db3"))
    if not names:
        raise FeatureError(f"no bags in {root / 'data'}")
    return names


if __name__ == "__main__":
    raise SystemExit(main())
