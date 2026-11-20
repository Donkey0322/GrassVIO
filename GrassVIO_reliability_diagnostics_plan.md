# Reliability Score Diagnostics and Experiment Repair
## Implementation plan for an independent Cursor agent

## 1. Goal and boundaries

Repair four independently reproduced experiment defects, then diagnose why the existing two-frame reliability score does not consistently improve synthetic trajectories.

This task delivers reliable inputs/caches/plots and point-level evidence. It does not retune weights, change the scoring formula, add temporal tracking, or require a positive filtering result. Use the diagnosis to recommend a narrowly scoped subsequent model experiment.

Both prior experiments and their negative conclusions remain part of the record. Do not delete outputs, reset the worktree, commit, or push.

All new code, comments, CLI text, reports, and plot text must be in English. Keep the existing organization: reusable logic under src/channels, numeric orchestration under scripts/analysis, CSV-only drawing under scripts/plot, and mirrored tests.

## 2. Inspected state and evidence

Repository: /Users/liyunchen/Desktop/GrassVIO.
Current branch: feat/reliability-weight-tuning.
There are uncommitted and untracked loop/trajectory changes. Inspect and preserve them before editing.

Relevant components:

| Responsibility | Existing module |
| --- | --- |
| Closed-route orchestration and caches | scripts/analysis/rgbd/reliability/loop.py |
| Filtering policies and development selection | src/channels/rgbd/reliability/selection.py |
| Pair cues and fused scores | src/channels/rgbd/reliability/matches.py |
| Cue scales and weights | src/channels/rgbd/reliability/scoring.py |
| Known material motion and correspondence labels | src/channels/rgbd/simulation/wind_motion.py |
| Rendering and sequence identity | src/channels/rgbd/simulation/sequence.py |
| Loop drawing | scripts/plot/reliability_loop.py |
| Extract discovery/creation | src/extract/recording.py |
| Experiment source manifest | data/experiments/sources.csv |
| Experiment configuration | data/experiments/reliability_loop.json |
| Frozen weights | data/experiments/reliability_trajectory_weights.json |
| Manifest helper | scripts/analysis/support/inputs.py |

Current results, independently checked:

- All 139 physical sequences match the stored route and realized-wind configuration.
- Recomputed XYZ position metrics for 3,240 single-lap and 3,240 three-lap policy cases match the saved tables.
- Fresh rendering of 24 frames and 216 pose estimates on 12 pairs match existing outputs.
- Development selection independently reproduces score-0.70.
- Confirmation mean per-case position RMSE is 9.920 mm unfiltered and 9.948 mm filtered. Three-lap values are 10.993 and 11.096 mm.
- The clean-static-correct oracle achieves approximately 1.159 mm mean position RMSE on the single-lap confirmation cases. It uses synthetic truth and is diagnostic, not deployable.
- The independent checks ran 255 tests, with one skipped; Ruff and strict Pyright passed.

Existing result directories:

    out/analysis/rgbd/reliability/loop/full/development
    out/analysis/rgbd/reliability/loop/full/confirmation
    out/analysis/rgbd/reliability/loop/full/long_run

The old confirmation results have been repeatedly inspected. Keep their historical role in frozen files, but mark them as already observed for future model development. Do not claim that a later model changed after inspecting these results has been independently validated on them.

## 3. Execution order

1. Record the current state and reproduce the four defects.
2. Repair fingerprints, unique plot identity, source resolution, and configuration propagation.
3. Run focused regressions and isolated cold-start/resume checks.
4. Implement point-level diagnostic data using existing development sequences.
5. Run the full development diagnostic, draw figures from the saved tables, and inspect representative overlays.
6. Write the diagnosis, limitations, and a proposed next model experiment.

Proceed through these steps autonomously. No additional user approval is required for this scoped work. Stop dependent computation only for a concrete missing input or correctness failure, and report the evidence. Do not silently substitute a different source, configuration, or frozen policy.

## 4. Repair A: complete, layered fingerprints

### Reproduction

Changing local_high_area amplitude from 6 to 7 leaves _schedule_hash unchanged. run_sequence_task then returns status=reused before reading the changed field.

The same top-level omission affects route radius, wind period, dynamic/correspondence tolerances, border, coverage requirement, frame interval, and guardrails. Relevant code and complete camera calibration are also absent from some cache layers.

### Required behavior

A completed checkpoint can be reused only after verifying its resolved semantic inputs and required output files. Check existence and expected schema/completeness of its tables, not only done.json. Detect truncated/corrupt files and rerun the affected work.

Separate dependency layers so changes do not force unrelated recomputation:

| Layer | Required identity inputs |
| --- | --- |
| Rendering | Source bytes, dimensions, absolute views, timestamps, realized field including temporal phase/period, mask/border rules, depth units, complete color/depth intrinsics and extrinsics, renderer code/version |
| Matches | RGB/mask identities, SIFT and matcher settings, Lowe/mutual rules, candidate ordering, relevant implementation and OpenCV version |
| Correspondence labels | Candidate coordinates plus known geometry/field, dynamic threshold, correct-match and sensitivity tolerances, visibility/inverse rules and implementation |
| Cues | Coordinates, aligned depth, camera matrix, predicted R/t, prior convention, radius/minimum neighbors, cue scales, relevant code |
| Scores and subsets | Cue identity, frozen weights, selector kind/parameter, unscorable/tie policy, random seed and frame indices |
| Poses | Ordered selected coordinates/indices, aligned depth, camera matrix, solver thresholds/iterations/confidence/refinement, PnP seed, implementation/backend version |
| Metrics and selection | Pose and truth identities, metric definitions, engineering tolerances, objective and guardrails, exact current schedule |
| Plots | Saved numeric input identity and drawing settings; drawing changes must not invalidate poses |

Use canonical serialized settings and hashes of relevant source-file contents, including uncommitted changes. A Git HEAD or status string alone is insufficient. Record library versions that can alter outputs. Ensure the resolved parameter values, not just configuration filenames, are recorded.

Legacy checkpoints lacking required provenance are not automatically trusted. Preserve them read-only. Reuse a legacy layer only when compatibility can be demonstrated from its actual inputs and settings; otherwise create a new versioned layer/output directory.

Simulation paths must incorporate content identity, or use another design that safely accommodates changed settings without overwriting or confusing the old sequence. --force must not delete unrelated runs.

Write checkpoints atomically, with the completion marker last. Resume aggregates only the cases in the current schedule. Incomplete aggregate output must not block recovery from valid per-sequence checkpoints.

### Verification

- Unchanged rerun reuses the intended layers.
- Change amplitude, radius, period, depth calibration, prior, cue scale, label tolerance, objective, guardrail, and solver setting independently.
- Assert correct invalidation/reuse at each layer.
- Changing only plot style must not cause a pose solve.
- Delete or truncate a checkpoint table in an isolated fixture; a done marker must not make it appear complete.
- Do not run these mutation tests against the user's original outputs.

## 5. Repair B: unique figures and traceable gallery entries

_readable currently drops field_seed, pnp_seed, and source frame. In the existing confirmation gallery, these two distinct cases map to the same destination:

    20260926_153825_f000020_primary_coherent_high_area_s33_n121_b0.00_p11_score-0.70
    20260926_153825_f000020_primary_coherent_high_area_s22_n121_b0.00_p22_score-0.70

The second overwrites the first. With --all-cases, 3,240 cases map to only 540 folders.

Use full case_id as the directory identity, or a readable name plus a collision-resistant identifier. Assert uniqueness before writing any files.

Titles/index entries must identify recording, source frame, route, wind, prior bias, field seed, PnP seed, and policy. Explicitly label why a gallery case was selected: no-wind reference, typical local/coherent case, post-evaluation best, or post-evaluation worst. If one case has multiple roles, list all roles without writing it twice.

Write a figures manifest mapping each case_id and gallery role to its exact files. Missing requested cases must fail clearly. Keep the required three-series motion and trajectory comparisons.

Inspect layout as well as file existence. The current equal-scale x-z panel can become very thin and its legend/title overlap. Put the legend outside the axes and use a suitable layout; retain correct metric aspect and explicitly label any zoom. Do not distort coordinates to make a plot look better.

Use new plot directories when redrawing the old results. CSVs, original PNGs/SVGs, and their modification times remain unchanged.

## 6. Repair C: authoritative source selection and clean-output operation

The parser accepts --sources, --source-root, and --data, but _assigned_sources reads the hardcoded repository out/extract path. An empty default out fails even if the flags point to existing extracts and bags.

Required ownership:

- --sources selects the experiment manifest, including experiment, recording, frame, and role.
- Use the manifest as the authority for source membership/roles. Resolve hashes and other experiment settings consistently with the configuration; do not maintain two silently conflicting membership lists.
- Extend the existing source helper with an appropriate typed row/role API rather than discarding role information.
- Validate duplicate/conflicting rows and development/confirmation overlap.
- --source-root selects the extraction root. Default: out/extract.
- --data selects the raw bag root. Default: data.
- During an actual run, use extract.recording.ensure_extract when the selected source extract is missing.
- Verify the selected frame exists and any configured source hash matches. Fail clearly on a mismatch; never silently bless a replacement frame.
- Freeze resolved source identities and hashes in each new result directory.
- --list and --dry-run must not extract, render, solve, delete, or rewrite files. They can report missing inputs and pending hashes.

A small real cold-start acceptance run must work with an empty temporary extraction/simulation/analysis tree and a user-specified bag root. It must write only to the specified roots. A second run must reuse compatible results. Missing bags must name the actual attempted location.

Do not clear the repository's out directory to test this.

## 7. Repair D: configuration must control the calculation

objective_value, _guardrails, and ordinary case tolerance checks contain hardcoded values even though the JSON exposes the corresponding settings.

Introduce small typed settings objects or equivalent explicit arguments for objective, failure penalty, guardrails, and engineering tolerances. Parse/validate them once, pass them to every consumer, and record the effective values.

Defaults remain numerically identical:

    J = 0.50 * position_RMSE_m / 0.005
      + 0.25 * orientation_RMS_deg / 0.1
      + 0.25 * terminal_position_m / 0.005

    failure penalty = 20
    no-wind position allowance = 0.0005 m
    no-wind orientation allowance = 0.02 deg
    engineering limits = 0.005 m and 0.1 deg for path/endpoint quantities

Do not change existing default scientific definitions. Reject invalid settings instead of ignoring them. If all objective weights are zero, either reject that configuration explicitly or define its behavior clearly; it must not silently use the default objective.

The calibration gate and ordinary accurate_within_engineering_tolerance flags must read the same tolerance object. Objective/guardrail changes require recomputing selection and summaries, not rendering or PnP.

Separate retention denominators:

- kept_total / candidates_total
- kept_scorable / scorable_total
- kept_valid_depth / valid_depth_total, when reported

Do not call total-candidate retention scorable retention. Report counts alongside fractions. The existing approximately 0.8% deletion statement needs its denominator checked rather than assumed.

Frozen policy artifacts must carry effective weights, objective, guardrails, development assignments, and relevant provenance hashes. Reject incompatible artifacts for a new confirmation run. Do not overwrite the historical selection when repairing metadata.

## 8. New diagnostic question and data scope

The main question is: does the score distinguish correct static correspondences from correct correspondences on moving material, and where does it fail?

Default scope:

- Existing development sources from the manifest.
- Primary single-lap route, all five existing wind conditions.
- Field seeds and prior biases already declared for development.
- One copy per physical pair and prior, not one repeated copy per PnP seed/policy.
- Existing frozen scoring weights and cue scales, unchanged.
- No new motion, wind, noise, threshold search, or source selection based on favorable errors.
- No real IMU or RGB-D-fitted IMU reference.

Reuse simulation images and compatible match/cue caches. Recompute only missing diagnostic quantities. Do not run PnP or trajectory accumulation merely to diagnose scores.

The first implementation can join saved PnP inlier masks if their provenance and candidate mapping are verified. This is a read-only diagnostic of earlier solves. If a cache is incompatible, mark that comparison unavailable rather than silently mixing it with a different solve.

An optional explicit input selection may inspect the already observed historical confirmation data, clearly marked as such. Do not use those rows to claim a fresh held-out evaluation.

## 9. Point-level table and truth categories

Write compressed, partitioned point tables plus a compact file index. Preserve original candidate indices and use bounded memory.

For each sequence, pair, prior, and candidate, save:

- sequence_id, recording, source frame, role/usage status, route/wind, field seed, pair/frame indices, timestamps, prior bias
- original candidate index and source/observed target pixel coordinates
- expected material target and camera-only target when defined
- signed additional material displacement vector and its pixel norm
- correspondence error and visibility/geometry validity
- independent dynamic and correspondence-correct flags
- static-correct, dynamic-correct, mismatched, invisible, or unavailable category
- valid-depth flag and raw-residual/fused-scorability flags, with missing reasons
- raw residual magnitude, residual-only score, innovation/spread measurements, spatial/deformation cues, frozen fused score
- selected flags for existing unfiltered, score-0.70, and ranked-0.90 policies
- optional original-candidate RANSAC inlier flags, joined from a verified saved pose

Use production scoring functions. Do not replace missing scores with a neutral value and then count them as valid measurements.

The current match cache does not preserve every raw cue/truth field. Recompute missing fields from the exact known geometry/field as needed, or introduce a separate diagnostic cache keyed by those inputs. Never fabricate an unavailable raw measurement from a score without documenting and validating the inverse conversion.

Truth is for diagnostic labels and oracle checks only. Ordinary scoring/selection must never use truth-derived labels, expected targets, or masks.

Primary comparison:

- static-correct: correspondence error <= configured correct tolerance and extra material motion <= configured dynamic threshold.
- dynamic-correct: correspondence error <= correct tolerance and extra material motion > dynamic threshold.
- mismatched: show separately; do not confuse an incorrect match with correctly tracked moving material.
- invisible/unavailable: report coverage and exclude from class-separation metrics.

The static-correct label is operational: it includes sub-threshold movement. It is not proof of physically exact immobility. Keep the current thresholds (1 px correctness, 0.5 px dynamic) and report the predefined 3 px correspondence sensitivity separately.

When a static counterfactual or inverse mapping is unavailable, mark the needed truth label unavailable. Do not infer static merely because a shift could not be computed.

## 10. Metrics: define what better means for this diagnosis

### Primary fair population

Compare residual-only and fused score on the same candidates where both scores and the required truth labels are valid. Report how many points this intersection excludes. Show residual-only's wider valid population separately, without calling it a paired win.

Higher scores mean more reliable/static for both scores. Work from raw residual only by an explicitly documented monotonic transformation.

### Metric A: dynamic rejection at >=90% static retention

For each score and subgroup, derive an evaluation-only threshold from labeled static-correct scores. Keep score >= threshold.

Choose the most restrictive attainable threshold that retains at least 90% of the static-correct points. Preserve ties, report actual static retention, and do not claim exact 90% when ties make it unattainable. Never use dynamic labels to choose this operating point.

Report dynamic-correct rejection at that threshold. This is a class-separation diagnostic, not a deployable threshold learned without truth. Do not install these thresholds in VO or use them as confirmation-policy choices.

Compute per-pair metrics where both classes exist, then summarize per recording/condition. Also provide explicitly labeled pooled curves. Pairs without one class have unavailable separation metrics, not zero.

### Metric B: current policies

At frozen score >=0.70 and ranked retention 0.90, report:

- static-correct retention
- dynamic-correct rejection
- mismatched rejection
- all-candidate and scorable retention
- unscorable/unknown counts
- dynamic fraction before/after selection
- when available, dynamic and mismatched fractions among saved RANSAC inliers

Budget-match residual and seeded-random controls when comparing a selected subset. Report exact kept counts. Use shared candidate support and the same handling of unscorable points.

### Metric C: ranking

Optionally report a tie-aware ROC AUC with dynamic as the positive class and unreliability as the score. Document the direction and unavailable cases. AUC supplements the fixed-retention metric; it does not replace it.

Stratify by recording, wind type/area, prior bias, and correctness category. Aggregate repeated points/seeds within recordings before presenting a macro average. Do not treat thousands of adjacent points or repeated PnP trials as independent scenes. With only three development textures, avoid strong significance/generalization claims.

Compare changes against residual-only with absolute values, counts, and coverage, not just a favorable example.

## 11. Plots and visually checked evidence

Numeric entry points write data. Plot entry points read it and original images only; they do not regenerate cues, matches, truth labels, poses, or simulation.

Required figures:

1. Static-correct versus dynamic-correct score distributions for residual-only and fused scores, separated by wind and prior bias. Mark unavailable populations and avoid mixing incompatible score calibrations.
2. Dynamic rejection at >=90% static retention, comparing the two scores with actual support counts.
3. Current-policy confusion/retention summaries.
4. Deterministically selected point overlays on source and target frames.

Each overlay identifies the original pair/candidate and shows observed target versus known expected target. Distinguish moving material, correspondence errors, and unavailable points. Include at least:

- correctly tracked moving points with high fused scores
- correctly tracked static points with low fused scores
- representative cases where residual succeeds and fusion fails, if they exist
- correctly identified moving points, if they exist

Choose examples by declared stable rules on development data (for example, score extremum with sequence/pair/candidate tie-breaks), with a per-sequence cap to avoid showing one event repeatedly. If a category is absent, report that rather than manufacturing an example.

Include readable crop bounds, frame numbers, candidate index, scores, truth shift, and correspondence error. Check the images visually and their coordinates numerically. Use PNG/SVG produced by plotting code, not generated illustrations.

## 12. Architecture, outputs, and proposed commands

Suggested additions, adjusted if existing reusable abstractions fit better:

    src/channels/rgbd/reliability/diagnostics.py
        Typed point diagnostics, valid populations, threshold/tie handling,
        class-separation metrics, and aggregations.

    scripts/analysis/rgbd/reliability/diagnose.py
        Input validation, verified cache access, point-table generation,
        numeric summaries, report generation.

    scripts/plot/reliability_diagnostics.py
        CSV-only score plots and point overlays using saved coordinates.

Keep source-resolution/provenance helpers near their actual consumers or existing support package. Do not create a new project-wide wrapper or a folder named shared.

Default new outputs:

    out/analysis/rgbd/reliability/diagnostics/<run-id>/
        inputs.json
        sources.frozen.csv
        weights.frozen.json
        config.resolved.json
        points/                           # compressed partitions
        point_files.csv
        coverage.csv
        separation.csv
        policy_metrics.csv
        subgroup_summary.csv
        examples.csv                       # saved coordinates and selection reasons
        report.md
        commands.txt

    out/plots/reliability_diagnostics/<run-id>/
        index.md
        score_distributions/
        separation/
        policy_metrics/
        examples/

New CLI targets (not existing commands until implemented):

    python -m scripts.analysis.rgbd.reliability.diagnose --profile development --dry-run
    python -m scripts.analysis.rgbd.reliability.diagnose --profile smoke --jobs 2
    python -m scripts.analysis.rgbd.reliability.diagnose --profile development --jobs 4
    python -m scripts.plot.reliability_diagnostics --input <diagnostic-directory>

Support appropriate --config, --sources, --source-root, --data, --simulation-root, --out, and --jobs options. Add Poe tasks reliability-diagnose and plot-reliability-diagnostics, each directly calling its Python module.

Smoke covers one development texture, a few representative pairs from none/local/coherent conditions, and prior biases 0 and 1 degree. Full development covers the declared existing development schedule once per pair/prior. Freeze its diagnostic schedule in inputs.json.

Expose dry-run counts and estimated storage before materializing point tables. Resumable, atomic per-sequence partitions prevent long runs from restarting unnecessarily.

## 13. Tests and acceptance

Mirror the production folders under tests. Add meaningful regressions for:

- All four reproduced defects, including actual entry-point wiring where applicable.
- Changed routes/field/calibration/labels/settings invalidating correct layers.
- A complete done marker with a missing/truncated table not being reused.
- Identical inputs reusing expected layers; plotting not touching numeric outputs.
- Six field-seed/PnP-seed variants producing six distinct folders.
- Gallery index preserving exact identity and example-selection reason.
- Custom manifests and extraction roots taking effect; a missing extract being rebuilt from a tiny bag fixture or a controlled extractor test.
- List/dry-run causing no extraction or output writes.
- Configured objective/guardrails/tolerances changing actual calculations.
- Exact original default selection/statistics remaining unchanged.
- Known static/dynamic/mismatch examples, including unavailable counterfactuals.
- Correct primary intersection population and separate coverage counts.
- Ties at the static-retention threshold; all-equal scores; absent classes.
- Total versus scorable retention and matched selection budgets.
- No PnP call during ordinary score diagnosis.
- Original-candidate index mapping when reading cached inlier flags.
- Resume filtering to the exact current diagnostic schedule.
- Figures/overlays matching saved values and positions.

Run:

    python -m unittest discover -s tests -t .
    ruff check src scripts tests preview
    ruff format --check src scripts tests preview
    pyright
    git diff --check

Actual acceptance work:

1. Run an isolated cold-start/resume smoke with custom roots.
2. Recompute existing development selection/metrics from preserved numeric data under default settings; confirm score-0.70 and the previous values.
3. Redraw the historical gallery to a new directory and demonstrate both previously colliding examples survive.
4. Run the complete development diagnostic and inspect its overlays.
5. Verify old numeric outputs and source tables have unchanged hashes.
6. Report actual checks, timings, unavailable data, and any blocked items accurately.

No need to rerun every historical confirmation/three-lap PnP solve merely for these repairs. If corrected provenance reveals incompatible computation, recompute the affected layer in a new run and explain why.

## 14. Required diagnosis and next-step recommendation

The report must answer:

1. Does fusion separate correctly tracked moving material from correctly tracked static material better than residual-only?
2. Which wind/prior conditions reverse that comparison?
3. How much of the issue is correspondence mismatch rather than correctly tracked motion?
4. Is the current threshold barely deleting points, and what is the exact denominator?
5. Are coherent moving points retained and accepted by RANSAC? Show actual evidence where available.
6. Does class separation worsen under biased motion prediction even with no wind?
7. What is supported about the synthetic model, and what remains unverified on real grass?

Use the evidence to recommend one next experiment, without implementing a formula change in this task:

- If residual separates classes but fusion does not, propose a residual-plus-neighborhood ablation with development-only fitting.
- If neither separates coherent motion under the tested prior errors, identify the ambiguity; do not promise that changing weights will solve it.
- If incorrect correspondences dominate, propose a correspondence-quality check before changing the score.
- If oracle geometry fails, investigate geometry/depth/solver before further tuning.

State explicitly that temporal, persistence, depth, and appearance cues remain neutral in this two-frame evaluation. Avoid conclusions about the complete temporal model.

Any future model changed after these diagnostics needs genuinely unobserved evaluation data. Similar textures from different recordings are not automatically independent scenes.

Finish with copyable Python/Poe commands, exact report/figure paths, and a short explanation of what should be changed next and why. Do not claim that this diagnostic task has demonstrated improved trajectory accuracy.

