"""Run the feature study from a rosbag through figures and analysis text.

    .venv/bin/python -m features.study
    .venv/bin/python -m features.study --bag 20260926_102608b --frames 3

Extracts each bag under ``data/`` into ``out/source``, writes the six-axis and
combined simulations under ``out/simulation``, scores ORB, SIFT, HOG, and BFM
into ``out/feature``, and copies the figures to ``out/feature/figures``.
``--bag`` runs one recording into ``out/simulation/single/<bag>`` and
``out/feature/single/<bag>`` so it never mixes with or overwrites the full study.
Extraction, simulation, and scoring each run ``--jobs`` pieces at once. Each
worker keeps OpenCV on one thread so the processes do not fight over the same
cores. Existing extracts, simulations, and scores are kept while they still
match the request. ``--force`` rebuilds the simulations and scores. The text and
figures are the input for a later report; this command does not write that report.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar, cast

from simulate.sweep import AxisMotion, axis_motions, combined_motion, pick_frames, write_batch

from .errors import FeatureError
from .progress import Progress
from .recordings import load_recording, write_recordings_report
from .simulator import run_manifest
from .transport import load_trials, write_transport_report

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
_EPILOG = """\
inputs:
  <data>/<bag>.db3            raw recordings (default: data/ in the repo)

outputs (default --out: out/ in the repo):
  <extracts>/<bag>/           RGB, depth, timestamps, gyro, accel (default: <out>/source)
  full study:
    <out>/simulation/{axis,combined}/<bag>/
    <out>/feature/{axis,combined}/analysis.md, figures/, logs/
  --bag <id>:
    <out>/simulation/single/<id>/{axis,combined}/<id>/
    <out>/feature/single/<id>/{axis,combined}/analysis.md, figures/, logs/

reuse:
  extract     kept when <extracts>/<bag>/rgb_timestamps.csv exists; --force keeps it too
  simulation  kept when its ground truth uses the same source frames as --frames
  score       kept when results.csv is newer than its simulation
  reports     always rewritten from the selected bags only
  --force     rebuilds simulations and scores for the selected bags

examples:
  python -m features.study --bag 20260926_102608b --frames 3
  python -m features.study --jobs 4
  python -m features.study --bag 20260926_102608b --extracts dataset
"""
_Job = TypeVar("_Job")


@dataclass(frozen=True)
class Layout:
    """Where one study run reads and writes."""

    data: Path
    source: Path
    simulation: Path
    feature: Path

    def axis_batch(self, bag: str, motion: str) -> Path:
        return self.simulation / "axis" / bag / motion

    def combined_batch(self, bag: str) -> Path:
        return self.simulation / "combined" / bag

    def axis_score(self, bag: str, motion: str) -> Path:
        return self.feature / "axis" / "batches" / bag / motion / "results.csv"

    def combined_score(self, bag: str) -> Path:
        return self.feature / "combined" / "batches" / bag / "results.csv"


def study_layout(out: Path, data: Path, extracts: Path | None, bag: str | None) -> Layout:
    """Full runs write ``<out>/simulation`` and ``<out>/feature``; ``bag`` adds ``single/<bag>``."""
    source = extracts if extracts is not None else out / "source"
    simulation = out / "simulation"
    feature = out / "feature"
    if bag is not None:
        simulation = simulation / "single" / bag
        feature = feature / "single" / bag
    return Layout(data, source, simulation, feature)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m features.study",
        description=(
            "Run the feature study from recordings to scores, analysis text, and figures. "
            "Without --bag every data/*.db3 is used."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--bag",
        metavar="ID",
        help="Run only this recording (data/<ID>.db3 or an existing extract), "
        "into an isolated single/<ID> output",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=30,
        help="Evenly spaced source frames per recording (default: 30)",
    )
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
    parser.add_argument(
        "--data", type=Path, help="Folder holding <bag>.db3 recordings (default: data/)"
    )
    parser.add_argument(
        "--out", type=Path, help="Root for source/, simulation/, and feature/ (default: out/)"
    )
    parser.add_argument(
        "--extracts",
        type=Path,
        help="Folder holding <bag> extracts, for example dataset (default: <out>/source)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Folder of existing extracts. Same as --extracts.",
    )
    parser.add_argument("--list", action="store_true", help="List bags in the data directory.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Score every bag. This is already the default when --bag is omitted.",
    )
    parser.add_argument("--root", type=Path, default=_ROOT, help=argparse.SUPPRESS)
    namespace = parser.parse_args(arguments)
    root = namespace.root
    frames = namespace.frames
    jobs = namespace.jobs
    force = namespace.force
    bag_arg = namespace.bag
    data_arg = namespace.data
    out_arg = namespace.out
    extracts_arg = namespace.extracts if namespace.extracts is not None else namespace.input
    if namespace.list:
        data = data_arg if isinstance(data_arg, Path) else root / "data"
        found = sorted(path.stem for path in data.glob("*.db3"))
        if not found:
            print(f"No bags in {data}")
        for name in found:
            print(name)
        return 0
    if namespace.all and bag_arg:
        print("error: Use either --all or --bag.", file=sys.stderr)
        return 2
    if not isinstance(root, Path) or not isinstance(frames, int) or not isinstance(jobs, int):
        print("error: invalid arguments", file=sys.stderr)
        return 1
    if not isinstance(force, bool) or frames <= 0 or jobs <= 0:
        print("error: --frames and --jobs must be > 0", file=sys.stderr)
        return 1
    if (
        (bag_arg is not None and not isinstance(bag_arg, str))
        or (data_arg is not None and not isinstance(data_arg, Path))
        or (out_arg is not None and not isinstance(out_arg, Path))
        or (extracts_arg is not None and not isinstance(extracts_arg, Path))
    ):
        print("error: invalid arguments", file=sys.stderr)
        return 1
    bag = None if bag_arg is None else _bag_id(bag_arg)
    layout = study_layout(
        out_arg if out_arg is not None else root / "out",
        data_arg if data_arg is not None else root / "data",
        extracts_arg,
        bag,
    )
    command = shlex.join(["python", "-m", "features.study", *arguments])

    progress = Progress()
    try:
        bags = _bags(layout) if bag is None else [_one_bag(layout, bag)]
        _one_thread_per_process()
        motions = len(axis_motions())
        total = len(bags) * (3 + 2 * motions) + 3
        progress.start(total)
        done = _extract_bags(root, layout, bags, jobs, progress, 0)
        done = _simulate(layout, bags, frames, force, jobs, progress, done)
        done = _score_axes(layout, bags, jobs, force, progress, done)
        done = _write_axes(layout, bags, command, progress, done)
        done = _score_combined(layout, bags, jobs, force, progress, done)
        done = _write_combined(layout, bags, command, progress, done)
        _copy_figures(layout)
        progress.update(total, "copying figures")
        if done + 1 != total:
            progress.update(total, "done")
    except FeatureError as exc:
        progress.close()
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _print_results(layout, bags)
    return 0


def _print_results(layout: Layout, bags: list[str]) -> None:
    extracts = layout.source / bags[0] if len(bags) == 1 else layout.source
    print(f"recordings: {len(bags)}" + (f" ({bags[0]})" if len(bags) == 1 else ""))
    print("wrote:")
    print(f"  extracts:           {extracts}")
    print(f"  simulations:        {layout.simulation}")
    print(f"  one-axis analysis:  {layout.feature / 'axis' / 'analysis.md'}")
    print(f"  combined analysis:  {layout.feature / 'combined' / 'analysis.md'}")
    print(f"  figures:            {layout.feature / 'figures'}")
    print(f"  logs:               {layout.feature / 'logs'}")


def _extract_bags(
    root: Path,
    layout: Layout,
    bags: list[str],
    jobs: int,
    progress: Progress,
    done: int,
) -> int:
    pending = [bag for bag in bags if not _extracted(layout, bag)]
    skipped = len(bags) - len(pending)
    if skipped:
        done += skipped
        progress.update(done, "extracts already present")
    if not pending:
        return done
    python = _python(root)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    log_dir = layout.feature / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    start = done

    def run(bag: str) -> None:
        _extract(root, layout, python, env, bag, log_dir / f"{bag}.log")

    _map_threads(
        pending,
        jobs,
        run,
        lambda finished, _total: progress.update(start + finished, "extracting bags"),
    )
    return done + len(pending)


def _simulate(
    layout: Layout,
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
        picked = _picked_frames(layout.source / bag, frames)
        for motion in motions:
            destination = layout.axis_batch(bag, motion.name)
            if not force and _simulation_matches(destination, picked):
                axis_skipped += 1
                continue
            _discard(destination, layout.axis_score(bag, motion.name))
            axis_jobs.append((str(layout.source / bag), str(destination), motion.name, picked, 1.0))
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
        destination = layout.combined_batch(bag)
        picked = _picked_frames(layout.source / bag, frames)
        if not force and _simulation_matches(destination, picked):
            combined_skipped += 1
            continue
        _discard(destination, layout.combined_score(bag))
        combined_jobs.append((str(layout.source / bag), str(destination), "combined", picked, 1.0))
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


def _axis_batches(layout: Layout, bags: list[str]) -> list[tuple[str, str, Path]]:
    batches: list[tuple[str, str, Path]] = []
    for bag in bags:
        for motion in axis_motions():
            path = layout.axis_batch(bag, motion.name)
            truth = path / "simulation_ground_truth.json"
            if not truth.is_file():
                raise FeatureError(f"missing axis simulation: {truth}")
            batches.append((bag, motion.name, path))
    return batches


def _score_axes(
    layout: Layout,
    bags: list[str],
    jobs: int,
    force: bool,
    progress: Progress,
    done: int,
) -> int:
    batches = _axis_batches(layout, bags)
    pending = [
        (path, layout.axis_score(recording, motion))
        for recording, motion, path in batches
        if force or not _score_current(path, layout.axis_score(recording, motion))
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


def _write_axes(
    layout: Layout, bags: list[str], command: str, progress: Progress, done: int
) -> int:
    progress.update(done, "writing six-axis figures")
    batches = _axis_batches(layout, bags)

    def results_csv(recording: str, motion: str, _path: Path) -> Path:
        return layout.axis_score(recording, motion)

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
    write_transport_report(trials, layout.feature / "axis", command, per_batch)
    done += 1
    progress.update(done, "writing six-axis figures")
    return done


def _score_combined(
    layout: Layout,
    bags: list[str],
    jobs: int,
    force: bool,
    progress: Progress,
    done: int,
) -> int:
    pending = [
        (layout.combined_batch(bag), layout.combined_score(bag))
        for bag in bags
        if force or not _score_current(layout.combined_batch(bag), layout.combined_score(bag))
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


def _write_combined(
    layout: Layout, bags: list[str], command: str, progress: Progress, done: int
) -> int:
    progress.update(done, "writing combined figures")
    recordings = [
        load_recording(layout.combined_batch(bag), layout.source / bag, layout.combined_score(bag))
        for bag in bags
    ]
    write_recordings_report(recordings, layout.feature / "combined", command, block=1)
    done += 1
    progress.update(done, "writing combined figures")
    return done


def _copy_figures(layout: Layout) -> None:
    figures = layout.feature / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    copies = [
        *((layout.feature / "axis" / name, figures / name) for name in _AXIS_FIGURES),
        *((layout.feature / "combined" / name, figures / name) for name in _COMBINED_FIGURES),
    ]
    for source, target in copies:
        if not source.is_file():
            raise FeatureError(f"missing figure: {source}")
        shutil.copy2(source, target)


def _extracted(layout: Layout, bag: str) -> bool:
    return (layout.source / bag / "rgb_timestamps.csv").is_file()


def _extract(
    root: Path, layout: Layout, python: Path, env: dict[str, str], bag: str, log: Path
) -> None:
    output = layout.source / bag
    if _extracted(layout, bag):
        return
    db3 = layout.data / f"{bag}.db3"
    if not db3.is_file():
        raise FeatureError(f"missing recording: {db3}")
    _run(python, ["-m", "extract_bag", str(db3), "--output", str(output)], root, env, log)


def _simulation_matches(batch: Path, picked: tuple[int, ...]) -> bool:
    """True when ``batch`` exists and was built from exactly these source frames."""
    truth = batch / "simulation_ground_truth.json"
    if not truth.is_file():
        return False
    try:
        loaded: object = json.loads(truth.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(loaded, list):
        return False
    frames: list[object] = []
    for item in cast(list[object], loaded):
        if not isinstance(item, dict):
            return False
        entry = cast(dict[str, object], item)
        if entry.get("source") is True:
            frames.append(entry.get("source_frame"))
    return frames == list(picked)


def _score_current(batch: Path, score: Path) -> bool:
    truth = batch / "simulation_ground_truth.json"
    if not score.is_file() or not truth.is_file():
        return False
    return score.stat().st_mtime >= truth.stat().st_mtime


def _discard(batch: Path, score: Path) -> None:
    """Remove a simulation that will be rebuilt, and the score computed from it."""
    if batch.exists():
        shutil.rmtree(batch)
    if score.exists():
        score.unlink()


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


def _bag_id(value: str) -> str:
    """Accept ``20260926_102608b``, ``20260926_102608b.db3``, or ``data/20260926_102608b.db3``."""
    return Path(value).name.removesuffix(".db3")


def _bags(layout: Layout) -> list[str]:
    names = sorted(path.stem for path in layout.data.glob("*.db3"))
    if not names:
        raise FeatureError(f"no bags in {layout.data}")
    return names


def _one_bag(layout: Layout, bag: str) -> str:
    if (layout.data / f"{bag}.db3").is_file() or _extracted(layout, bag):
        return bag
    available = sorted(path.stem for path in layout.data.glob("*.db3"))
    hint = ", ".join(available[:5]) + (", ..." if len(available) > 5 else "")
    raise FeatureError(
        f"no recording {bag!r}: neither {layout.data / (bag + '.db3')} nor "
        f"{layout.source / bag / 'rgb_timestamps.csv'} exists"
        + (f"; available in {layout.data}: {hint}" if available else "")
    )


if __name__ == "__main__":
    raise SystemExit(main())
