"""Point-level diagnostic metrics and the four closed-route cache repairs."""

# Tests call a private schedule helper and build table rows.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.reliability.diagnostics import (
    diagnostic_category,
    pair_separation,
    static_operating_point,
)
from channels.rgbd.reliability.fingerprint import LayerInputs, layer_hashes
from channels.rgbd.reliability.selection import (
    PolicyObservation,
    choose_policy,
    objective_value,
)
from channels.rgbd.reliability.settings import (
    DEFAULT_OBJECTIVE,
    GuardrailSettings,
    ObjectiveSettings,
)
from extract.recording import ensure_extract
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.loop import (
    _schedule_hash,
    checkpoint_reusable,
    main,
)
from scripts.analysis.support.inputs import source_assignments
from scripts.plot.reliability_loop import plot_directory, select_case_ids

ROOT = repo_root()


def _inputs(field: str = "field", objective: str = "objective") -> LayerInputs:
    return LayerInputs(
        "source",
        "views",
        field,
        "8",
        "33333333",
        "calibration",
        "renderer",
        "code",
        "sift",
        "4.10",
        "matcher",
        "1,0.5,3",
        "labels",
        "prior",
        "4",
        "cues",
        "weights",
        "score-0.70",
        "solver",
        "solver-code",
        objective,
        "guardrails",
        "tolerances",
        "metrics",
    )


def _observation(
    policy: str,
    kind: str,
    parameter: float,
    position: float,
    wind: str = "none",
) -> PolicyObservation:
    return PolicyObservation(
        "rec",
        wind,
        0.0,
        "same",
        policy,
        kind,
        parameter,
        True,
        position,
        0.01,
        position,
        1.0,
    )


class DiagnosticMetricTests(unittest.TestCase):
    def test_incorrect_moving_match_stays_mismatched(self) -> None:
        self.assertEqual(
            diagnostic_category(
                unavailable=False,
                invisible=False,
                correspondence_correct=False,
                dynamic=True,
            ),
            "mismatched",
        )
        self.assertEqual(
            diagnostic_category(
                unavailable=True,
                invisible=False,
                correspondence_correct=False,
                dynamic=False,
            ),
            "unavailable",
        )

    def test_ties_keep_the_whole_score_and_absent_classes_stay_unavailable(self) -> None:
        point = static_operating_point([0.9, 0.8, 0.8, 0.1])
        self.assertEqual(point.static_kept, 4)
        self.assertFalse(point.exact_target)
        equal = static_operating_point([0.4, 0.4, 0.4])
        self.assertEqual(equal.static_retention, 1.0)
        separated = pair_separation([0.2, None], [0.2, 0.8], ["static-correct", "dynamic-correct"])
        self.assertEqual(separated["paired"], 1)
        self.assertIsNone(separated["residual_only"])

    def test_objective_change_does_not_change_pose_identity(self) -> None:
        original = layer_hashes(_inputs())
        changed = layer_hashes(_inputs(objective="other"))
        self.assertEqual(original["poses"], changed["poses"])
        self.assertNotEqual(original["metrics"], changed["metrics"])
        field = layer_hashes(_inputs(field="other-field"))
        self.assertNotEqual(original["render"], field["render"])
        self.assertNotEqual(original["poses"], field["poses"])

    def test_default_objective_matches_the_preregistered_formula(self) -> None:
        value = objective_value(0.005, 0.1, 0.005, True)
        self.assertAlmostEqual(value, 1.0)
        custom = ObjectiveSettings(1.0, 0.0, 0.0)
        self.assertAlmostEqual(objective_value(0.005, 0.1, 0.005, True, objective=custom), 1.0)
        with self.assertRaises(ValueError):
            ObjectiveSettings(0.0, 0.0, 0.0).validate()

    def test_configured_guardrail_changes_eligibility(self) -> None:
        cases = [
            _observation("unfiltered", "unfiltered", 1.0, 0.001, "none"),
            _observation("unfiltered", "unfiltered", 1.0, 0.01, "local_low_area"),
            _observation("score-0.70", "score", 0.70, 0.0016, "none"),
            _observation("score-0.70", "score", 0.70, 0.0001, "local_low_area"),
        ]
        strict = choose_policy(cases, ["rec"], DEFAULT_OBJECTIVE, GuardrailSettings(0.0005, 0.02))
        loose = choose_policy(cases, ["rec"], DEFAULT_OBJECTIVE, GuardrailSettings(0.001, 0.02))
        self.assertEqual(strict["selected_policy_id"], "unfiltered")
        self.assertEqual(loose["selected_policy_id"], "score-0.70")


class RepairTests(unittest.TestCase):
    def test_wind_amplitude_changes_the_schedule_hash(self) -> None:
        config = json.loads((ROOT / "data/experiments/reliability_loop.json").read_text())
        changed = json.loads(json.dumps(config))
        changed["winds"]["local_high_area"]["amplitude_px"] = 7.0
        sources = [{"recording": "rec", "frame": 1, "sha256": "abc"}]
        policies: list[object] = []
        original = _schedule_hash("development", {}, sources, policies, "weights", config)
        updated = _schedule_hash("development", {}, sources, policies, "weights", changed)
        self.assertNotEqual(original, updated)

    def test_done_marker_without_an_intact_table_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)
            table = checkpoint / "cases.csv"
            table.write_text("case_id,wind\n", encoding="utf-8")
            (checkpoint / "done.json").write_text(
                json.dumps(
                    {
                        "schedule_hash": "abc",
                        "status": "complete",
                        "tables": {
                            "cases.csv": {"rows": 2, "columns": ["case_id", "wind"], "bytes": 4}
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(checkpoint_reusable(checkpoint, "abc"))

    def test_conflicting_manifest_roles_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sources.csv"
            path.write_text(
                "experiment,recording,frame,role\n"
                "demo,rec,1,development\n"
                "demo,rec,1,confirmation\n",
                encoding="utf-8",
            )
            with self.assertRaises(FeatureError):
                source_assignments("demo", path)

    def test_missing_bag_names_the_attempted_location(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FeatureError) as caught:
                ensure_extract("missing-recording", root / "extract", root / "bags")
            self.assertIn(str(root / "bags" / "missing-recording.db3"), str(caught.exception))

    def test_dry_run_does_not_write_or_delete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out = root / "analysis"
            simulation = root / "simulation"
            out.mkdir()
            (out / "cases.csv").write_text("case_id\nkept\n", encoding="utf-8")
            (out / "inputs.json").write_text('{"schedule_hash": "old"}\n', encoding="utf-8")
            code = main(
                [
                    "--profile",
                    "smoke",
                    "--dry-run",
                    "--out",
                    str(out),
                    "--simulation-root",
                    str(simulation),
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue((out / "cases.csv").is_file())
            self.assertFalse(simulation.exists())

    def test_distinct_seeds_get_distinct_figure_folders(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            cases: list[dict[str, str]] = []
            pairs: list[dict[str, str]] = []
            frames: list[dict[str, str]] = []
            for field_seed, pnp_seed in (
                (11, 11),
                (11, 22),
                (22, 11),
                (22, 22),
                (33, 11),
                (33, 22),
            ):
                case_id = f"rec_f000020_primary_coherent_s{field_seed}_p{pnp_seed}"
                cases.append(
                    {
                        "case_id": case_id,
                        "recording": "rec",
                        "source_frame": "20",
                        "route": "primary",
                        "wind": "coherent_high_area",
                        "field_seed": str(field_seed),
                        "pnp_seed": str(pnp_seed),
                        "bias_deg": "0",
                        "policy_id": "score-0.70",
                        "position_rmse_m": "0.01",
                        "unfiltered_position_rmse_m": "0.01",
                    }
                )
                pairs.append(_series_row(case_id, "pair"))
                frames.append(_series_row(case_id, "frame"))
            chosen = [row["case_id"] for row in cases]
            written = plot_directory(base, base / "plots", chosen, pairs, frames, cases)
            folders = {path.parent.name for path in written if path.name == "motion_comparison.png"}
            self.assertEqual(len(folders), 6)
            manifest = (base / "plots" / "figures_manifest.csv").read_text(encoding="utf-8")
            self.assertIn("s33_p22", manifest)

    def test_diagnosis_command_does_not_call_pose_estimation(self) -> None:
        text = (ROOT / "scripts/analysis/rgbd/reliability/diagnose.py").read_text(encoding="utf-8")
        self.assertNotIn("estimate_pose", text)
        self.assertNotIn("_solve_cached", text)


def _series_row(case_id: str, kind: str) -> dict[str, str]:
    if kind == "pair":
        return {
            "case_id": case_id,
            "pair_index": "0",
            "time_s": "0",
            "method": "ground_truth",
            "success": "yes",
            "rotation_magnitude_deg": "1",
            "displacement_mm": "4",
            "route": "primary",
            "wind": "coherent_high_area",
            "bias_deg": "0",
            "policy_id": "score-0.70",
        }
    return {
        "case_id": case_id,
        "frame": "1",
        "time_s": "0.033",
        "method": "ground_truth",
        "reached": "yes",
        "x_m": "0.01",
        "y_m": "0",
        "z_m": "0",
    }


class PlotIdentityTests(unittest.TestCase):
    def test_missing_case_fails_clearly(self) -> None:
        with self.assertRaises(ValueError):
            plot_directory(
                Path("."),
                Path("unused"),
                ["missing"],
                [],
                [],
                [],
            )

    def test_gallery_selection_keeps_identity_fields(self) -> None:
        case = {
            "case_id": "only",
            "recording": "rec",
            "source_frame": "20",
            "route": "primary",
            "wind": "none",
            "field_seed": "11",
            "pnp_seed": "22",
            "bias_deg": "0",
            "policy_id": "ranked-0.90",
            "position_rmse_m": "0.001",
            "unfiltered_position_rmse_m": "0.001",
        }
        chosen = select_case_ids([case], Namespace(case=None, all_cases=False))
        self.assertEqual(chosen, ["only"])


class HashPinTests(unittest.TestCase):
    def test_schedule_uses_canonical_json(self) -> None:
        payload = {"b": 1, "a": 2}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        from channels.rgbd.reliability.fingerprint import schedule_hash

        self.assertEqual(schedule_hash(payload), digest)


if __name__ == "__main__":
    unittest.main()
