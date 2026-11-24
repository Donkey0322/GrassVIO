"""Guard, rotation correction, and ranking tests that do not need a recording."""

# NumPy reductions in the synthetic geometry check are partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import importlib
import math
import unittest

import cv2
import numpy as np

from channels.rgbd.reliability.joint_weights import (
    Policy,
    causal_tracks,
    fuse_scores,
    matched_rank_kept,
    scorable_budget,
)
from channels.rgbd.reliability.prior_correction import (
    angle_error_deg,
    center_preserving_update,
    correction_gate,
    fit_rotation,
    flow_absorbed,
    loss_cap_px,
    rodrigues,
    weighted_least_squares,
)
from channels.rgbd.reliability.prior_guard import (
    BOTH,
    KEPT,
    THRESHOLD,
    CandidateRank,
    cell_ids,
    depth_valid_mask,
    exclusion_codes,
    guard_trigger,
    pose_cache_token,
    rank_candidates,
    residual_ceiling_px,
    resolve_guard,
    selection_counts,
)
from channels.rgbd.reliability.scoring import RESIDUAL_SCALE_PX


class GuardTests(unittest.TestCase):
    def test_depth_invalid_points_do_not_pass_the_count(self) -> None:
        source = np.array([[20.0, 20.0], [40.0, 40.0], [60.0, 60.0]], dtype=np.float64)
        depth = np.zeros((80, 80), dtype=np.float64)
        valid, _depth_m = depth_valid_mask(source, depth)
        self.assertFalse(bool(np.any(valid)))
        self.assertEqual(guard_trigger(int(np.count_nonzero(valid)), 8, True), "valid_count")

    def test_predeclared_floors(self) -> None:
        self.assertEqual(guard_trigger(19, 8, True), "valid_count")
        self.assertEqual(guard_trigger(20, 5, True), "coverage")
        self.assertEqual(guard_trigger(19, 5, True), "valid_count+coverage")
        self.assertEqual(guard_trigger(20, 6, False), "solver")
        self.assertEqual(guard_trigger(20, 6, True), "none")

    def test_threshold_and_rank_are_both_recorded(self) -> None:
        scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95], dtype=np.float64)
        scorable = np.ones(5, dtype=bool)
        codes = exclusion_codes(scores, scorable, 0.5, 0.8)
        self.assertEqual(int(codes[3]), KEPT)
        self.assertEqual(int(codes[4]), KEPT)
        self.assertEqual(int(codes[2]), THRESHOLD)
        self.assertEqual(int(codes[0]), BOTH)

    def test_residual_ceiling_is_computed_not_hard_coded(self) -> None:
        ceiling = residual_ceiling_px(7.270398, 0.5, 2.2, RESIDUAL_SCALE_PX)
        self.assertIsNotNone(ceiling)
        assert ceiling is not None
        self.assertAlmostEqual(ceiling, 1.4417, places=3)
        self.assertIsNone(residual_ceiling_px(0.0, 0.5))

    def test_failure_cannot_outrank_a_completed_path(self) -> None:
        rows = rank_candidates(
            [
                CandidateRank("failed", False, False, 0.0, 0.0),
                CandidateRank("finished", True, True, 40.0, 30.0),
                CandidateRank("partial", False, True, 10.0, 10.0),
            ]
        )
        self.assertEqual([row.name for row in rows], ["finished", "partial", "failed"])

    def test_pose_cache_changes_with_depth_calibration_and_solver(self) -> None:
        indexes = np.array([0, 1], dtype=np.int64)
        coords = np.zeros((2, 4), dtype=np.float64)
        depth = np.ones((4, 4), dtype=np.float64)
        camera = np.eye(3, dtype=np.float64)
        base = pose_cache_token(
            recording="rec",
            pair_index=0,
            seed=0,
            opencv_version="4",
            solver_id="solver-a",
            indexes=indexes,
            coordinates=coords,
            depth_mm=depth,
            camera=camera,
        )
        changed_depth = depth.copy()
        changed_depth[0, 0] = 2.0
        self.assertNotEqual(
            base,
            pose_cache_token(
                recording="rec",
                pair_index=0,
                seed=0,
                opencv_version="4",
                solver_id="solver-a",
                indexes=indexes,
                coordinates=coords,
                depth_mm=changed_depth,
                camera=camera,
            ),
        )
        changed_camera = camera.copy()
        changed_camera[0, 0] = 2.0
        self.assertNotEqual(
            base,
            pose_cache_token(
                recording="rec",
                pair_index=0,
                seed=0,
                opencv_version="4",
                solver_id="solver-a",
                indexes=indexes,
                coordinates=coords,
                depth_mm=depth,
                camera=changed_camera,
            ),
        )
        self.assertNotEqual(
            base,
            pose_cache_token(
                recording="rec",
                pair_index=0,
                seed=0,
                opencv_version="4",
                solver_id="solver-b",
                indexes=indexes,
                coordinates=coords,
                depth_mm=depth,
                camera=camera,
            ),
        )
        self.assertNotEqual(
            base,
            pose_cache_token(
                recording="rec",
                pair_index=0,
                seed=0,
                opencv_version="4",
                solver_id="solver-a",
                indexes=np.array([1, 0], dtype=np.int64),
                coordinates=coords,
                depth_mm=depth,
                camera=camera,
            ),
        )


class CorrectionTests(unittest.TestCase):
    def test_zero_update_preserves_pose_and_center(self) -> None:
        rotation = rodrigues(np.array([0.2, -0.1, 0.05]))
        translation = np.array([0.01, -0.02, 0.2], dtype=np.float64)
        center = -rotation.T @ translation
        updated_rotation, updated_translation = center_preserving_update(
            rotation, translation, np.zeros(3)
        )
        np.testing.assert_allclose(updated_rotation, rotation, atol=1e-12)
        np.testing.assert_allclose(updated_translation, translation, atol=1e-12)
        omega = np.array([0.01, -0.02, 0.005])
        moved_rotation, moved_translation = center_preserving_update(rotation, translation, omega)
        np.testing.assert_allclose(moved_rotation, rodrigues(omega) @ rotation, atol=1e-12)
        moved_center = -moved_rotation.T @ moved_translation
        np.testing.assert_allclose(moved_center, center, atol=1e-12)
        opencv_matrix, _ = cv2.Rodrigues(omega)
        np.testing.assert_allclose(rodrigues(omega), opencv_matrix, atol=1e-12)

    def test_clean_bias_is_recovered_without_labels(self) -> None:
        camera = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
        xs = np.arange(40.0, 600.0, 36.0)
        ys = np.arange(40.0, 440.0, 32.0)
        grid_x, grid_y = np.meshgrid(xs, ys)
        source = np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)
        depth = np.full(len(source), 2.0)
        valid = np.ones(len(source), dtype=bool)
        rotation = np.eye(3)
        translation = np.zeros(3)
        bias = np.array([0.0, math.radians(0.8), 0.0])
        biased_rotation, biased_translation = center_preserving_update(rotation, translation, bias)
        target = source.copy()
        first = fit_rotation(
            source,
            target,
            depth,
            valid,
            biased_rotation,
            biased_translation,
            camera,
            loss_c_px=loss_cap_px(0.1, 400.0, 1.5),
            width=640,
            height=480,
        )
        second = fit_rotation(
            source,
            target,
            depth,
            valid,
            biased_rotation,
            biased_translation,
            camera,
            loss_c_px=loss_cap_px(0.1, 400.0, 1.5),
            width=640,
            height=480,
        )
        np.testing.assert_allclose(first.omega_deg, second.omega_deg, atol=1e-8)
        self.assertTrue(first.accepted)
        self.assertLess(angle_error_deg(first.omega_deg, np.array([0.0, 1.0, 0.0]), 0.8), 0.2)
        self.assertGreater(first.check_reduction, 0.5)

    def test_future_innovation_does_not_change_past_scores(self) -> None:
        old = [np.array([1.0, 2.0]), np.array([1.0, 8.0])]
        new = [np.array([0.2, 0.2]), np.array([0.2, 5.0])]
        links = [np.array([-1, -1]), np.array([0, 1])]
        old_time, _, _ = causal_tracks(old, links)
        new_time, _, _ = causal_tracks(new, links)
        changed = new_time[1].copy()
        changed[1] = 99.0
        again, _, _ = causal_tracks([new[0], changed], links)
        np.testing.assert_allclose(again[0], new_time[0])
        self.assertFalse(np.allclose(old_time[1], new_time[1]))
        policy = Policy("p", 0.2, 7.0, 6.0, 0.5, 7.3, 0.5, 0.9, "sobol")
        left = fuse_scores(np.ones(2), np.ones(2), old_time[1], np.ones(2), np.full(2, 0.5), policy)
        right = fuse_scores(
            np.ones(2), np.ones(2), new_time[1], np.ones(2), np.full(2, 0.5), policy
        )
        self.assertFalse(np.allclose(left, right))

    def test_gate_stops_when_the_bias_is_not_recovered(self) -> None:
        rows = _summary_rows(reduction=0.0, error=0.9, exact=0.0, scattered=0.0, absorbed=False)
        decision = correction_gate(rows, ["rec"])
        self.assertFalse(decision["expand"])
        recovered = _summary_rows(
            reduction=0.8, error=0.1, exact=0.05, scattered=0.05, absorbed=False
        )
        self.assertTrue(correction_gate(recovered, ["rec"])["expand"])
        absorbed = _summary_rows(
            reduction=0.8, error=0.1, exact=0.05, scattered=0.05, absorbed=True
        )
        self.assertFalse(correction_gate(absorbed, ["rec"])["expand"])

    def test_small_correction_is_not_called_absorbed(self) -> None:
        flow = np.array([[3.0, 0.0], [3.0, 0.0]])
        self.assertFalse(
            flow_absorbed(flow, np.zeros_like(flow), flow, np.array([True, True]), 0.1)
        )

    def test_weighted_solver_uses_each_weight_once(self) -> None:
        design = np.ones((2, 1), dtype=np.float64)
        residual = -np.array([0.0, 10.0])
        weights = np.array([1.0, 4.0])
        step, status = weighted_least_squares(design, residual, weights)
        self.assertEqual(status, "ok")
        self.assertIsNotNone(step)
        assert step is not None
        self.assertAlmostEqual(float(step[0]), 8.0, places=9)
        wrong, _, _, _ = np.linalg.lstsq(
            design * weights[:, None], -(residual * weights), rcond=None
        )
        self.assertAlmostEqual(float(wrong[0]), 160.0 / 17.0, places=9)
        self.assertGreater(abs(float(step[0]) - float(wrong[0])), 1.0)
        module = importlib.import_module("channels.rgbd.reliability.prior_correction")
        irls = module.__dict__["_irls_step"]
        self.assertIn("weighted_least_squares", irls.__code__.co_names)

    def test_nonuniform_weights_match_the_normal_equations(self) -> None:
        design = np.array(
            [
                [1.0, 0.0, 0.2],
                [0.0, 1.0, -0.1],
                [1.0, 0.5, 0.0],
                [0.2, 0.0, 1.0],
                [0.0, 0.3, 0.4],
                [-0.2, 0.1, 0.0],
            ],
            dtype=np.float64,
        )
        residual = np.array([0.4, -1.2, 2.0, 0.5, -0.3, 1.1])
        spatial = np.array([1.0, 0.25, 4.0])
        tukey = np.array([0.8, 0.1, 0.5])
        weights = np.repeat(tukey * spatial, 2)
        step, status = weighted_least_squares(design, residual, weights)
        self.assertEqual(status, "ok")
        assert step is not None
        gram = design.T @ (weights[:, None] * design)
        target = -(design.T @ (weights * residual))
        expected = np.linalg.solve(gram, target)
        np.testing.assert_allclose(step, expected, atol=1e-10)
        zeroed = weights.copy()
        zeroed[:2] = 0.0
        dropped, dropped_status = weighted_least_squares(design, residual, zeroed)
        self.assertEqual(dropped_status, "ok")
        assert dropped is not None
        kept = np.array([False, False, True, True, True, True])
        gram = design[kept].T @ (zeroed[kept, None] * design[kept])
        target = -(design[kept].T @ (zeroed[kept] * residual[kept]))
        np.testing.assert_allclose(dropped, np.linalg.solve(gram, target), atol=1e-10)

    def test_zero_negative_and_nonfinite_weights_do_not_converge(self) -> None:
        design = np.ones((2, 1), dtype=np.float64)
        residual = np.array([1.0, 2.0])
        missing, status = weighted_least_squares(design, residual, np.zeros(2))
        self.assertEqual(status, "unsupported")
        self.assertIsNone(missing)
        negative, status = weighted_least_squares(design, residual, np.array([1.0, -1.0]))
        self.assertEqual(status, "negative")
        self.assertIsNone(negative)
        invalid, status = weighted_least_squares(design, residual, np.array([1.0, math.nan]))
        self.assertEqual(status, "nonfinite")
        self.assertIsNone(invalid)

    def test_nominal_loss_is_the_zero_correction(self) -> None:
        camera = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
        xs = np.arange(40.0, 600.0, 36.0)
        ys = np.arange(40.0, 440.0, 32.0)
        grid_x, grid_y = np.meshgrid(xs, ys)
        source = np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)
        estimate = fit_rotation(
            source,
            source.copy(),
            np.full(len(source), 2.0),
            np.ones(len(source), dtype=bool),
            *center_preserving_update(
                np.eye(3), np.zeros(3), np.array([0.0, math.radians(0.8), 0.0])
            ),
            camera,
            loss_c_px=8.0,
            width=640,
            height=480,
            starts=1,
            iterations=4,
        )
        self.assertGreater(estimate.zero_loss, estimate.start_loss + 1e-6)
        self.assertNotIn("injected", fit_rotation.__code__.co_varnames)

    def test_fallback_records_requested_and_used_sets(self) -> None:
        branch, trigger, used = resolve_guard(
            uses_guard=True,
            reference=False,
            requested_valid=0,
            requested_coverage=8,
            requested_solver_ok=None,
            fallback_solver_ok=True,
        )
        self.assertEqual((branch, trigger, used), ("fallback", "valid_count", "fallback"))
        failed, failed_trigger, failed_used = resolve_guard(
            uses_guard=True,
            reference=False,
            requested_valid=20,
            requested_coverage=6,
            requested_solver_ok=False,
            fallback_solver_ok=False,
        )
        self.assertEqual((failed, failed_trigger, failed_used), ("failed", "solver", "fallback"))
        count = 100
        source = np.column_stack((np.linspace(0, 639, count), np.linspace(0, 479, count)))
        valid = np.ones(count, dtype=bool)
        valid[:5] = False
        scorable = np.ones(count, dtype=bool)
        injected = np.zeros(count, dtype=bool)
        injected[:50] = True
        requested = np.array([0, 1], dtype=np.int64)
        requested_stats = selection_counts(requested, valid, source, scorable, injected, 640, 480)
        used_stats = selection_counts(np.arange(count), valid, source, scorable, injected, 640, 480)
        self.assertAlmostEqual(requested_stats["kept_fraction"], 0.02)
        self.assertEqual(used_stats["kept_fraction"], 1.0)
        self.assertEqual(used_stats["injected_rejected"], 0.0)
        self.assertGreater(requested_stats["injected_rejected"], 0.0)
        operating = np.array([2, 3, 4, 10], dtype=np.int64)
        budget = scorable_budget(operating, scorable)
        matched = matched_rank_kept(np.linspace(1.0, 0.0, count), scorable, budget)
        self.assertEqual(scorable_budget(matched, scorable), scorable_budget(operating, scorable))

    def test_cells_cover_the_declared_grid(self) -> None:
        points = np.array([[0.0, 0.0], [639.0, 479.0], [700.0, 10.0]])
        ids = cell_ids(points, 640, 480, 8, 6)
        self.assertEqual(int(ids[0]), 0)
        self.assertEqual(int(ids[1]), 8 * 6 - 1)
        self.assertEqual(int(ids[2]), -1)


def _summary_rows(
    *,
    reduction: float,
    error: float,
    exact: float,
    scattered: float,
    absorbed: bool,
) -> list[dict[str, float | str | bool]]:
    rows: list[dict[str, float | str | bool]] = []
    for condition, prior, correction, reduction_value, angle, flag in (
        ("clean", 0.5, 0.4, reduction, error, False),
        ("clean", 1.0, 0.8, reduction, error, False),
        ("primary", 0.0, exact, 0.0, exact, False),
        ("primary", 0.5, 0.4, 0.2, 0.2, absorbed),
        ("primary", 1.0, 0.8, 0.2, 0.2, absorbed),
        ("scattered", 0.0, scattered, 0.0, scattered, False),
    ):
        rows.append(
            {
                "recording": "rec",
                "condition": condition,
                "prior_deg": prior,
                "correction_deg": correction,
                "check_reduction": reduction_value,
                "angle_error_deg": angle,
                "absorbed": flag,
            }
        )
    return rows
