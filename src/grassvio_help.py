"""List GrassVIO commands. This module does not run the commands."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO / "completions" / "easy-complete"


@dataclass(frozen=True)
class Command:
    name: str
    summary: str
    options: tuple[tuple[str, str], ...] = ()


COMMANDS: tuple[Command, ...] = (
    Command(
        "grassvio-help",
        "List the installed commands and what each one does.",
        (("--completions", "Write Easy Complete specs from this list."),),
    ),
    Command(
        "grassvio-extract",
        "Extract RGB, depth, IMU, calibration, and timestamps from a bag into out/source.",
        (
            ("--list", "List bags."),
            ("--bag", "Recording id. Repeat to extract more than one."),
            ("--all", "Extract every bag."),
            ("--out", "Output root. Each recording is written to <out>/<id>."),
            ("--input", "One .db3 file, or a directory of .db3 files."),
            ("--preview", "Also write preview.mp4."),
        ),
    ),
    Command(
        "grassvio-rgb-match",
        "Match two RGB frames and save Lowe ratio-test coordinates.",
        (
            ("--list", "List extracted recordings."),
            ("--bag", "Recording id."),
            ("--input", "One extracted recording."),
            ("--a", "First RGB frame index."),
            ("--b", "Second RGB frame index."),
            ("--method", "orb, sift, hog, or bfm."),
            ("--out", "Output directory."),
        ),
    ),
    Command(
        "grassvio-rgb-benchmark",
        "Run the ORB, SIFT, HOG, and BFM study on simulated views.",
        (
            ("--list", "List bags."),
            ("--bag", "One recording."),
            ("--all", "Every bag. This is the default."),
            ("--frames", "Evenly spaced source frames."),
            ("--jobs", "How many extracts, simulations, or scores run at once."),
            ("--out", "Root for source, simulation, and feature outputs."),
            ("--input", "Folder of existing extracts."),
            ("--force", "Rebuild simulations and scores."),
        ),
    ),
    Command(
        "grassvio-rgbd-pose",
        "Pair depth by timestamp, align it to RGB, and estimate each frame pair with PnP.",
        (
            ("--list", "List extracted recordings."),
            ("--bag", "Recording id."),
            ("--all", "Every extracted recording."),
            ("--input", "One extracted recording."),
            ("--method", "Descriptor, or all. Default: sift."),
            ("--out", "Output directory."),
            ("--ransac-px", "RANSAC threshold. Default: 2."),
        ),
    ),
    Command(
        "grassvio-reliability-score",
        "Score tracked points and write residual, component scores, and missing-value reasons.",
        (
            ("--list", "List extracted recordings."),
            ("--bag", "Recording id."),
            ("--all", "Every extracted recording."),
            ("--input", "One extracted recording."),
            ("--out", "Output directory."),
            ("--frames", "First N RGB frames. 0 means all."),
        ),
    ),
    Command(
        "grassvio-reliability-validate",
        "Validate scores on synthetic wind and the reviewed real points.",
        (
            ("--list", "List recordings in the review table."),
            ("--bag", "Recording id in the review table."),
            ("--all", "Validate the whole review table."),
            ("--input", "Extract root."),
            ("--review", "Human review CSV."),
            ("--out", "Output directory."),
            ("--force", "Recompute scores."),
        ),
    ),
    Command(
        "grassvio-imu-pair",
        "Write Basic IMU motion for consecutive frame pairs with carried velocity.",
        (
            ("--list", "List extracted recordings."),
            ("--bag", "Recording id."),
            ("--all", "Every extracted recording."),
            ("--input", "One extracted recording."),
            ("--out", "Output directory."),
        ),
    ),
    Command(
        "grassvio-imu-trajectory",
        "Integrate the continuous IMU trajectory. Position is unavailable without a reviewed rest.",
        (
            ("--list", "List extracted recordings and whether position can be integrated."),
            ("--bag", "Recording id."),
            ("--all", "Every extracted recording."),
            ("--input", "One extracted recording."),
            ("--out", "Output directory."),
        ),
    ),
    Command(
        "grassvio-rgbd-compare-imu",
        "Compare per-pair RGB-D and continuous-IMU rotation and translation on reviewed walks.",
        (
            ("--list", "List reviewed moving clips with no visible wind."),
            ("--bag", "Recording id."),
            ("--all", "Every eligible clip."),
            ("--input", "Extract root."),
            ("--out", "Output directory."),
        ),
    ),
    Command(
        "grassvio-trajectory-vo",
        "Chain adjacent RGB-D poses into one camera trajectory.",
        (
            ("--list", "List extracted recordings."),
            ("--bag", "Recording id."),
            ("--all", "Every extracted recording."),
            ("--input", "One extracted recording."),
            ("--method", "Feature method. Default: orb."),
            ("--out", "Output directory."),
        ),
    ),
    Command(
        "grassvio-loop-pair",
        "Register one labeled revisit pair directly, without accumulating the path.",
        (
            ("--list", "List labeled loops."),
            ("--bag", "Recording id."),
            ("--all", "Every labeled loop."),
            ("--input", "Extract root."),
            ("--out", "Output directory."),
        ),
    ),
    Command(
        "grassvio-loop-drift",
        "Read start, revisit, and last-frame error from one accumulated VO trajectory.",
        (
            ("--list", "List labeled loops."),
            ("--bag", "Recording id."),
            ("--all", "Every labeled loop."),
            ("--input", "Extract root."),
            ("--out", "Output directory."),
            ("--force", "Recompute the trajectory."),
        ),
    ),
    Command(
        "grassvio-wind-trajectory",
        "Compare filtered and unfiltered VO on labeled wind and no-wind segments.",
        (
            ("--list", "List eligible wind takes."),
            ("--bag", "Recording id."),
            ("--all", "Every eligible take."),
            ("--input", "Extract root."),
            ("--out", "Output directory."),
            ("--force", "Recompute the trajectories."),
        ),
    ),
    Command(
        "grassvio-simulate-motion",
        "Render a planar camera motion with known geometry and IMU.",
        (
            ("--list", "List extracted recordings that can supply a texture."),
            ("--bag", "Recording id."),
            ("--input", "One extracted recording."),
            ("--out", "Output directory."),
            ("--frame", "Source RGB frame index."),
            ("--samples", "Number of simulated frames besides the source."),
        ),
    ),
    Command(
        "grassvio-simulate-loop",
        "Render closed, near-closed, and open routes with ground truth.",
        (
            ("--input", "Extract root used to find the texture."),
            ("--texture", "RGB image used as the planar texture."),
            ("--out", "Output directory."),
        ),
    ),
    Command(
        "grassvio-plot-matches",
        "Redraw saved matches on the original RGB frames.",
        (("--input", "Match CSV or a directory containing one."), ("--out", "Output directory.")),
    ),
    Command(
        "grassvio-plot-motion",
        "Redraw a motion comparison from its result table.",
        (("--input", "pairs.csv or a directory containing one."), ("--out", "Output directory.")),
    ),
    Command(
        "grassvio-plot-trajectory",
        "Redraw a loop or wind trajectory from its saved tables.",
        (
            ("--input", "A trajectory directory."),
            ("--out", "Output directory."),
            ("--labels", "revisits.csv for a loop, or segments.csv for wind."),
            (
                "--loop-overview",
                "Write trajectory_overview.png from a saved loop result.",
            ),
            (
                "--aligned-overview",
                "Write trajectory_aligned.png from aligned_centers.csv. Marks start and last frame.",
            ),
            (
                "--compare-with",
                "Second loop result. With --loop-overview, overlay both IMU initializations.",
            ),
        ),
    ),
    Command(
        "grassvio-plot-reliability",
        "Redraw reliability scores from a saved score table.",
        (("--input", "scores.csv or a score directory."), ("--out", "Output directory.")),
    ),
)


ENTRIES: dict[str, str] = {
    "grassvio-help": "grassvio_help:main",
    "grassvio-extract": "extract_bag.main:main",
    "grassvio-rgb-match": "features.match:main",
    "grassvio-rgb-benchmark": "features.study:main",
    "grassvio-rgbd-pose": "features.pair_pose:main",
    "grassvio-reliability-score": "features.recording_score:main",
    "grassvio-reliability-validate": "features.reliability_validation:main",
    "grassvio-imu-pair": "imu.cli:pair_main",
    "grassvio-imu-trajectory": "imu.cli:trajectory_main",
    "grassvio-rgbd-compare-imu": "scripts.carried_motion_comparison:main",
    "grassvio-trajectory-vo": "features.loop_vo:main",
    "grassvio-loop-pair": "features.loop_check:main",
    "grassvio-loop-drift": "features.loop_drift:main",
    "grassvio-wind-trajectory": "features.wind_trajectory:main",
    "grassvio-simulate-motion": "simulate.__main__:main",
    "grassvio-simulate-loop": "scripts.synthetic_loop:main",
    "grassvio-plot-matches": "scripts.plot_matches:main",
    "grassvio-plot-motion": "scripts.plot_motion:main",
    "grassvio-plot-trajectory": "scripts.plot_trajectory:main",
    "grassvio-plot-reliability": "scripts.plot_reliability:main",
}


def command_names() -> tuple[str, ...]:
    return tuple(command.name for command in COMMANDS)


def help_lines() -> str:
    lines = [
        "GrassVIO commands",
        "",
        "python preview",
        "    Play an extracted recording, or a labeled frame range, from the original RGB frames.",
        "",
    ]
    for command in COMMANDS:
        lines.append(command.name)
        lines.append(f"    {command.summary}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def spec_source(name: str, summary: str, options: tuple[tuple[str, str], ...]) -> str:
    payload = {
        "name": name,
        "description": summary,
        "options": [
            {"name": ["-h", "--help"], "description": "Show this help message and exit."},
            *[{"name": [flag], "description": text} for flag, text in options],
        ],
    }
    body = json.dumps(payload, indent=2)
    return f"const completion = {body};\n\nexport default completion;\n"


def write_specs(directory: Path | None = None) -> Path:
    destination = SPEC_DIR if directory is None else directory
    destination.mkdir(parents=True, exist_ok=True)
    for command in COMMANDS:
        text = spec_source(command.name, command.summary, command.options)
        (destination / f"{command.name}.js").write_text(text, encoding="utf-8")
    (destination / "README.md").write_text(_install_note(), encoding="utf-8")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List GrassVIO commands and what each one does.")
    parser.add_argument(
        "--completions",
        action="store_true",
        help="Write Easy Complete specs from this list and print their directory.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.completions:
        print(write_specs())
        return 0
    print(help_lines(), end="")
    return 0


def _install_note() -> str:
    return """# Easy Complete specs

These files are generated by `grassvio-help --completions`.

Easy Complete 2.6 reads completion specs from the application bundle only:

`Easy Complete.app/Contents/Resources/specs/<command>.js`

A spec in this folder is not loaded. The object in each file matches the bundled
`ec.js` spec: `const completion = { name, description, options }` and
`export default completion`.

Command names at the start of a line come from the login shell `PATH`. Activating
`.venv` in a Cursor terminal does not add `.venv/bin` to that login `PATH`.
To complete `grassvio-` names, put the project virtualenv's `bin` directory on
the login `PATH`, then open a new terminal after Easy Complete is running.

Copying a generated file into the application bundle is overwritten by an app
update and is not the supported install path.
"""
