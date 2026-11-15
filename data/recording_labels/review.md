# Recording annotation notes (GrassVIO)

This directory is the human annotation of the real `data/*.db3` recordings. It selects experiment intervals for "is the camera moving" by "is wind visible", and records possible revisits or loop closures.
The labels use only the original RGB frames, fixed background, and the IMU (gyroscope). They do not use reliability scores or trajectories after feature selection.
This pass does not verify loop closures, compare trajectories, or change the reliability model.

## Files

| File | Contents |
|---|---|
| `recordings.csv` | One row per recording, including recordings that cannot yet be decided |
| `segments.csv` | Non-overlapping segments that cover every recording from the first frame to the last |
| `revisits.csv` | At least one revisit or loop-status row per recording; one recording may have several rows |
| `review.md` | These notes, the four condition lists, and items still awaiting review |

## Time and frame indexes

- A frame index is the 0-based RGB index of that recording. It matches `rgb/NNNNNN.png` from `python -m extract` and the `index` column of `rgb_timestamps.csv`.
- Time in seconds is that frame's RGB `global_timestamp_ns` minus the first RGB frame's `global_timestamp_ns`. The first frame is 0 s.
- `start_frame` and `end_frame` are inclusive. `end_s` is the time of `end_frame`.
- `duration_s` is the time of the last RGB frame. It does not include that frame's exposure interval.
- To reproduce a view: `python -m extract data/<rec>.db3 --output out/extract/<rec>`, then open `out/extract/<rec>/rgb/` by frame index.

## Image location

A 640x480 image is divided into 160 px cells: rows r1-r3 from top to bottom, columns c1-c4 from left to right. For example, (r3, c1) is the lower left and (r1, c4) is the upper right.
"Crop (x y w h)" is the top-left corner, width, and height in original pixels. "fA to fB alignment difference" is the absolute difference after aligning fB to fA with a background homography.

## Field values

**camera_motion**
- `stationary`: several fixed background points do not move during the segment (net displacement about 1 px or less per 0.5 s), and the gyroscope is near the noise floor.
- `moving`: background points move together. This includes slow handheld drift that is nearly still, a brief shake, and walking. Translation is judged from the background. The gyroscope only supports the rotation judgment.
- `uncertain`: the evidence is not enough.

**camera_detail** (extra, for choosing clips): `tripod_still` is fixed on a tripod; `brief_shake` is a short shake; `handheld_slow` is handheld and nearly still (about 2-10 px of drift per 0.5 s); `handheld_walk` is walking or clearly moving; `too_short` is too short to label.

**wind**
- `visible_wind`: at least a small clump of grass, leaves, or flower heads moves or swings relative to a fixed background.
- `no_visible_wind`: the image is clear and no obvious wind motion is visible. This does not mean there was no wind at the time.
- `uncertain`: blur, shadow, occlusion, camera motion, or 3D parallax makes wind impossible to separate.

**lighting**: `stable` / `changing` / `uncertain`. `lighting_cause` is filled only when lighting is changing: `shadow_passing` is a shadow moving across the view, `global_brightness` is an overall brightness change (possibly auto exposure), and `unknown` has no identified cause.

**loop_status**
- `assumed_loop`: the project assumes a loop closure (20261030_174702 and 20261030_174818). `evidence_source` includes `project_assumption`. Frame indexes are left empty when the revisit location is not found.
- `visible_revisit`: the same place is visible again, and that region left the field of view between the two appearances. `revisit_type` separates `return_to_start` (the start view returns) from `mid_route` (a place along the route returns).
- `no_visible_revisit`: no revisit was found. A landmark that stays in view, or two similar patches of grass, is not a revisit.
- `uncertain`: there is a candidate, but the evidence is not enough.

**review_state**
- `reviewed`: the listed frames were checked with an alignment-difference image, a zoomed crop, or consecutive samples. The label has direct image evidence.
- `needs_review`: the label comes from whole-segment automatic measures (background displacement, gyroscope, local residual, brightness) and sparse samples. It has not been checked by eye segment by segment and should not be treated as confirmed.
- `review_state` in `recordings.csv` combines the segment and revisit rows: `reviewed` only when every row is reviewed, `partial` when some segments are reviewed, and `needs_review` when no segment is reviewed.

**Summary columns in recordings.csv**: a recording with more than one state in a column is `mixed`. The detail is in `segments.csv`.

## Overview

There are 48 recordings (`data/*.db3`). All of them can be read, and RGB, depth, gyroscope, and accelerometer have been extracted. Thirteen are fully reviewed, three are partly reviewed, and the other 32 still need review.

## Four experiment conditions

"Enough evidence" below includes only segments with `review_state=reviewed`. `needs_review` segments are listed as candidates.

### Camera still and visible wind

| Recording | Frames | Time (s) | Camera detail | Lighting | Where to look |
|---|---|---|---|---|---|
| 20261106_084542 | 106-285 | 3.538-9.512 | tripod_still | stable | Fixed background: left edge (c1, r1-r2) and upper right (r1, c4). f170 to 180/195: center and lower grass (r2-r3, c2-c3) swings, the lower-right purple leaf (r3, c4) is blown away, the orange leaf (r2-r3, c3) shifts, and the large lower-left pink leaf (r3, c1) turns. f250 to 258/270: left-center grass (r1-r2, c1-c2) is still swinging and the lower-left pink leaf keeps turning. Brightness drifts slowly from 108 to 116, with no shadow edge |
| 20261106_084741 | 89-161 | 2.970-5.373 | tripod_still | stable | Fixed background: left half (c1-c2) and the pink object on the top edge (r1, c1). f140 to 150/165: grass in the lower right half (r2-r3, c2-c4) swings and small fallen leaves above (r1, c2-c4) shift. The left half is black |
| 20261106_084741 | 189-197 | 6.307-6.574 | tripod_still | stable | The grass clump on the right half (r2-r3, c3-c4) keeps swinging |
| 20261106_084741 | 198-251 | 6.608-8.377 | tripod_still | stable | A black leaf-blower nozzle enters from the right edge (r2, c4). It is an artificial wind source and leaves before f252. f210 to 225/235: grass and fallen leaves on the right half are blown. Avoid this segment if an object entering the frame should be excluded |
| 20261106_084741 | 252-316 | 8.410-10.546 | tripod_still | stable | f300 to 314/328: fallen leaves and grass on the upper-right diagonal band (r1-r2, c3-c4) shift, and a yellow-orange leaf (r2, c4) moves. The left half and the hose on the lower edge (r3, c2) do not move |
| 20261106_084852 | 217-448 | 7.242-14.951 | tripod_still | stable | Fixed background: right edge (c4). f205 to 230: fallen leaves at center-right (r2-r3, c3-c4) shift. f240 to 250: central fallen leaves (r1-r2, c2-c3) are blown. f395 to 410: left-center grass (c1-c3) swings while c4 stays still. f430 to 443: distant fallen leaves (r1, c1-c3) and a leaf at (r2, c4) shift. After f330 the fallen-leaf layer is mostly blown away |

Candidate (needs review): 20261106_084741 f162-188 (5.406-6.274 s)

### Camera still and no visible wind

| Recording | Frames | Time (s) | Camera detail | Lighting | Where to look |
|---|---|---|---|---|---|
| 20261106_084542 | 0-32 | 0.000-1.068 | tripod_still | stable | Tripod: median net background displacement per 0.5 s is at most 0.5 px, and the gyroscope is below 1.5 deg/s. Local residual area is about 0. The large lower-left pink leaf (r3, c1) and the upper-right pink fallen leaves (r1, c3-c4) do not move |
| 20261106_084542 | 45-105 | 1.502-3.504 | tripod_still | stable | Tripod: median net background displacement per 0.5 s is at most 0.5 px, and the gyroscope is below 1.5 deg/s (the camera has already stopped in a new pose). Local residual area is 0. Grass and fallen leaves do not move |
| 20261106_084542 | 339-355 | 11.314-11.848 | tripod_still | stable | f338 to 355 alignment difference is black. The small lower-left green leaf (r3, c1) shifted between f320 and f338 and is then still |
| 20261106_084741 | 0-39 | 0.000-1.302 | tripod_still | stable | Tripod: median net background displacement per 0.5 s is at most 0.5 px, and the gyroscope is below 1.5 deg/s. f6-7 and f16 have a sub-pixel twitch (gyroscope 2.4 deg/s, displacement below 0.4 px) with no visible background shift. Local residual area is about 0 |
| 20261106_084741 | 40-68 | 1.335-2.269 | tripod_still | changing (`shadow_passing`) | f30 to 45/70: a diagonal light-dark band moves from left-center (r2, c1) toward the lower right (r3, c3). The grass texture itself does not shift. Brightness goes from 98 to 106 |
| 20261106_084741 | 69-88 | 2.303-2.937 | tripod_still | stable | Local residual area is about 0 |
| 20261106_084741 | 317-414 | 10.579-13.816 | tripod_still | stable | f330 to 350/370 and f380 to 397/414 alignment differences are black. f363-366 and f374-377 have a sub-pixel twitch (below 0.3 px) |
| 20261106_084852 | 0-11 | 0.000-0.367 | tripod_still | stable | Tripod: median net background displacement per 0.5 s is at most 0.5 px, and the gyroscope is below 1.5 deg/s. Local residual area is 0 |
| 20261106_084852 | 12-41 | 0.400-1.368 | tripod_still | changing (`global_brightness`) | Overall brightness goes from 93 to 100. f5 to 40 alignment difference has no structural change (likely auto exposure) |
| 20261106_084852 | 42-216 | 1.402-7.208 | tripod_still | stable | f205 to 217 alignment difference is black. Local residual area is 0 |
| 20261106_084852 | 449-512 | 14.984-17.087 | tripod_still | stable | f460 to 480/500 and f490 to 501/512 alignment differences are black |
| 20261106_085611 | 0-46 | 0.000-1.535 | tripod_still | stable | Tripod: median net background displacement per 0.5 s is at most 0.5 px, and the gyroscope is below 1.5 deg/s. Local residual area is 0. Brightness is about 98-100 |
| 20261106_085611 | 47-357 | 1.568-11.914 | tripod_still | changing (`shadow_passing`) | A shadow with a diagonal edge repeatedly sweeps the lower left (r2-r3, c1-c2). Brightness rises and falls between 93 and 113 more than ten times (f75 to 88/165). The grass texture does not shift |
| 20261106_085611 | 358-385 | 11.947-12.848 | tripod_still | stable | Brightness stays near 113 |

### Camera moving and visible wind

| Recording | Frames | Time (s) | Camera detail | Lighting | Where to look |
|---|---|---|---|---|---|
| 20260926_155614 | 0-92 | 0.000-3.070 | handheld_slow | stable | Handheld and nearly still (about 6 px per 0.5 s). Look at the fountain-grass heads in the lower center (r2-r3, c2-c3): zoomed crops at f20/26/32/38 show individual heads in different positions, and the difference image is a doubled, shifted silhouette. Fixed background: the brick path and blue door on the right (r1-r3, c4), and the pink shrub (r1, c1) and long leaves at the upper left, stay aligned |
| 20261106_085224 | 95-209 | 3.170-6.975 | handheld_walk | stable | Camera moving and wind visible. f100 to 110 crop (x200 y0 w240 h180): fixed background grass texture and a small white leaf (r1, c2-c3) stay aligned; a pink fallen leaf slides and turns over. f150 to 160: a yellow leaf flies past and a pink leaf shifts |
| 20261106_085301 | 185-229 | 6.174-7.642 | handheld_walk | stable | Camera moving and wind visible. f200 to 210 crop (x200 y160): fixed background fallen leaves and grass on the right half (r2, c3) stay sharply aligned; a left-center fallen leaf (r2, c2) is smeared and shifts |
| 20261106_085301 | 230-360 | 7.675-12.014 | handheld_walk | uncertain | Camera moving and wind visible. f316 to 326 crop (x0 y120 w200 h160): fixed background, the large gray-veined leaf and the pale curled leaf (r1-r2, c1) stay aligned; a red-brown fallen leaf moves from below toward the upper left, and a flying leaf is blurred. f260 to 270 crop (x160 y280): yellow and pale leaves fly past (r2-r3, c2) while the grass texture stays aligned. Brightness swings widely from 100 to 165 for an unknown reason |

### Camera moving and no visible wind

| Recording | Frames | Time (s) | Camera detail | Lighting | Where to look |
|---|---|---|---|---|---|
| 20260926_102608b | 0-172 | 0.000-5.740 | handheld_slow | stable | Handheld: median net background displacement per 0.5 s is 2-10 px (SIFT alignment). Local residual area is about 0 for the whole clip. Ten-frame alignment differences at the 10%, 50%, and 90% samples are black. Grass and leaves do not swing relative to the background |
| 20260926_102631c | 0-123 | 0.000-4.104 | handheld_slow | stable | Handheld: median net background displacement per 0.5 s is 2-10 px (SIFT alignment). f0-11 is a small translation. Local residual area is about 0 for the whole clip. Ten-frame alignment differences at the 10%, 50%, and 90% samples are black. Grass and leaves do not swing relative to the background |
| 20261026_172644 | 0-697 | 0.000-23.261 | handheld_walk | stable | Walking (median above 80 px per 0.5 s); single frames are motion-blurred. Sampled 3-frame alignments show no local motion. Reviewed as no visible wind |
| 20260926_102706d | 0-137 | 0.000-4.572 | handheld_slow | stable | Handheld: median net background displacement per 0.5 s is 2-10 px (SIFT alignment). f33-54 and f67-96 translate faster. Local residual area is about 0 for the whole clip. Ten-frame alignment differences at the 10%, 50%, and 90% samples are black. Grass and leaves do not swing relative to the background |
| 20260926_102737a | 0-116 | 0.000-3.871 | handheld_slow | stable | Handheld: median net background displacement per 0.5 s is 2-10 px (SIFT alignment). During the f59-75 translation, brightness goes from 103 to 113 because the view turns toward a sun patch, not because the light source changed. Local residual area is about 0 for the whole clip. Ten-frame alignment differences at the 10%, 50%, and 90% samples are black. Grass and leaves do not swing relative to the background |
| 20260926_153825 | 0-195 | 0.000-6.507 | handheld_slow | stable | Handheld: median net background displacement per 0.5 s is 2-10 px (SIFT alignment). f97-136 translates. Local residual area is about 0 for the whole clip. Ten-frame alignment differences at the 10%, 50%, and 90% samples are black. Grass and leaves do not swing relative to the background |
| 20261106_085224 | 0-94 | 0.000-3.137 | handheld_walk | stable | Walking. f20 to 30 alignment difference shows no relative motion of fallen leaves |
| 20261106_085224 | 470-523 | 15.685-17.454 | handheld_walk | uncertain | f495 to 505 alignment difference shows no local motion |
| 20261106_085301 | 0-57 | 0.000-1.902 | handheld_slow | stable | Handheld and nearly still: the background drifts 2-6 px per 0.5 s and about 12 px in total. This is not a tripod. f20 to 40 alignment difference is black. Brightness is about 118 |
| 20261106_085301 | 123-184 | 4.105-6.140 | handheld_walk | stable | f130 to 135 and f150 to 160 alignment differences are only thin edges. The thin-edge residual at the upper left (r1, c1) from f130 to 140 is an alignment error, not leaf motion |
| 20261106_085301 | 361-431 | 12.047-14.383 | handheld_walk | uncertain | f380 to 390 alignment difference is black. Brightness is still swinging |
| 20261106_085422 | 0-294 | 0.000-9.812 | handheld_walk | changing (`shadow_passing`) | f40 to 50, f100 to 110, f160 to 170, and f236 to 246 alignment differences: the residual is a straight diagonal shadow edge moving relative to the ground. Fallen leaves and grass do not shift |
| 20261106_085422 | 337-410 | 11.247-13.683 | handheld_walk | changing (`shadow_passing`) | f360 to 370 alignment difference is only the shadow edge |
| 20261106_085453 | 0-29 | 0.000-0.968 | handheld_walk | stable | f10 to 20 alignment difference shows no local motion |
| 20261106_085453 | 30-174 | 1.001-5.807 | handheld_walk | changing (`shadow_passing`) | The photographer's long shadow (r1-r3, c2-c4) moves with the person. f130 to 140 residual is only the shadow edge |
| 20261106_085453 | 206-288 | 6.874-9.611 | handheld_walk | changing (`shadow_passing`) | f240 to 245/250: fallen leaves (pale purple leaf at r1 c1, pink leaf at r2 c2) stay aligned. The residual is only the moving shadow edge (c3-c4) |
| 20261106_085453 | 299-392 | 9.978-13.082 | handheld_walk | changing (`shadow_passing`) | f300 to 305/310 and f340 to 350: fallen leaves do not move. The residual is the shadow edge |

Candidates (need review): 20260926_155614 f93-159 (3.104-5.306 s); 20261007_075947 f0-234 (0.000-7.809 s); 20261007_080033 f0-440 (0.000-14.684 s); 20261030_174745 f0-51 (0.000-1.702 s); 20261030_174745 f52-199 (1.735-6.641 s); 20261106_085301 f58-109 (1.935-3.637 s)

### Camera moving and visible wind: how the decision was made

Two walking recordings from the 2026-11-06 fallen-leaf grass were found:

- **20261106_085301 f185-360**: the clearest pair is f316 to 326. Fixed background: the large gray-veined leaf and the pale curled leaf at the upper left (r1-r2, c1) do not move after alignment. Vegetation: a red-brown fallen leaf moves from below toward the upper left, and a blurred leaf flies past. f200 to 210: the left-center fallen leaf is motion-smeared while the grass texture on the right half stays sharp. f260 to 270: flying leaves at (r2-r3, c2). After f230 the brightness swings widely, so lighting is `uncertain`. Keep that in mind for a lighting-sensitive comparison.
- **20261106_085224 f95-209**: f100 to 110 fixed background is the upper grass texture and a small white leaf (r1, c2-c3). Vegetation: a pink fallen leaf slides and turns over. f150 to 160: a yellow leaf flies past.
- There is also a handheld, nearly still example: **20260926_155614 f0-92**. Fixed background: the brick path and blue door on the right (c4) and the pink shrub at the upper left. Vegetation: fountain-grass heads in the lower center (r2-r3, c2-c3) swing out of alignment with each other. The camera only drifts slowly, so this is a different condition from the walking recordings.
- 20261106_085422 and 20261106_085453 have no visible wind in the frames that were checked. The residual is a person shadow or shadow edge moving relative to the ground. Fallen leaves do not move.

Candidates that are not confirmed: 20260926_155430 and 20260926_155507 (flower heads brighten, but parallax is not ruled out); 20261026_172912 f351 and 20261026_172955 f312 (ornamental grass, strong close-range parallax).

## Revisits and loop closures

| Recording | Status | Type | First | Second | Basis | Review |
|---|---|---|---|---|---|---|
| 20261007_080033 | no_visible_revisit | none | - | - | The f12 to f390 alignment difference is near 0, but f12 has at least 55 inliers with almost every sampled frame. The same grass stays in view, so this is not a revisit | reviewed |
| 20261026_172532 | uncertain | unknown | f12 (0.401 s) | f666 (22.227 s) | The distant white sign and shrubs in f12 resemble f666 (and f900), but the ground does not align. This may be a similar heading at a different place | needs_review |
| 20261026_172644 | visible_revisit | return_to_start | f0 (0.000 s) | f654 (21.826 s) | After aligning f0 and f654 the difference is near 0. The sidewalk and fence or hedge along the top edge (r1, c1-c4) align. That view leaves the field of view in between (minimum intermediate inliers 0). f54 also matches f672 | reviewed |
| 20261030_174702 | assumed_loop | unlocated | - | - | The project assumes this take is a loop. The f0 view has no match at the end of the recording, so the return to the start is not located | needs_review |
| 20261030_174702 | visible_revisit | mid_route | f186 (6.207 s) | f750 (25.030 s) | f186 and f750 have 135 SIFT inliers, and that region leaves the field of view in between (minimum intermediate inliers 0). After alignment the difference is near 0, and a pale fragment at upper center (r1, c3) keeps its relative position. Candidates cluster at f150-222 and f714-852. The evidence is grass texture only, with no unique landmark | needs_review |
| 20261030_174818 | assumed_loop | return_to_start | f0 (0.000 s) | f552 (18.422 s) | The project assumes a loop, and a return to the start is visible: the round manhole cover at the upper left (r1, c1). It is in view during f0-120, leaves during f144-456, and returns from about f528 (the sidewalk is visible from f456). f0 and f552 have 73 SIFT inliers and a low alignment difference. f132 also matches f600 | reviewed |
| 20261030_174847 | visible_revisit | mid_route | f66 (2.203 s) | f492 (16.420 s) | f66 (about 2 s after the start) and f492 have 71 SIFT inliers. After alignment the ground difference is low and pale patches stay in place. The f66 view leaves completely during f96-444 (inliers 0) and reappears from f456. f0 and f66 do not overlap, so this is not a return to the start view. The evidence is grass texture only and still needs review | needs_review |
| 20261106_085453 | no_visible_revisit | none | - | - | f198 and f288 have a SIFT candidate, but a check every 9 frames from f192 to f300 shows the pale purple fallen leaf staying in view. The drop in intermediate inliers comes from the shadow. This is continuous presence, not a revisit | reviewed |

The other recordings are `no_visible_revisit` (the SIFT scan found no candidate, or a tripod view stays in frame).

## Still to review

- The project-assumed loop in 20261030_174702: the start view is not located at the end of the recording. The mid-route revisit f186 to f750 has only grass texture.
- 20261030_174847 f66 to f492 has only grass texture. It still needs a check that this is not a similar but different patch of grass.
- The 20261026 garden and shrub recordings: close-range 3D parallax makes wind impossible to decide. Review the openings labeled handheld slow motion first.
- The walking lawn recordings (20261026_1725xx-1730xx and 20261030_*) are fast and single frames are blurred; most still need review. `20261026_172644` is reviewed as `no_visible_wind`.
- 20261026_172642 has only 6 frames and cannot be labeled.
- 20260926_153610, the canopy light-spot recording, has not been checked frame by frame.

Recordings that are not fully reviewed (`review_state` in `recordings.csv` is not reviewed):

`20260926_153610` (needs_review), `20260926_155411` (needs_review), `20260926_155419` (needs_review), `20260926_155430` (needs_review), `20260926_155507` (needs_review), `20260926_155614` (partial), `20261007_075947` (needs_review), `20261007_080033` (needs_review), `20261026_172532` (needs_review), `20261026_172642` (needs_review), `20261026_172739` (needs_review), `20261026_172828` (needs_review), `20261026_172859` (needs_review), `20261026_172912` (needs_review), `20261026_172955` (needs_review), `20261026_173017` (needs_review), `20261026_173045` (needs_review), `20261026_173124` (needs_review), `20261026_173154` (needs_review), `20261026_173220` (needs_review), `20261026_173250` (needs_review), `20261026_173403` (needs_review), `20261026_173507` (needs_review), `20261026_173540` (needs_review), `20261026_173603` (needs_review), `20261026_173628` (needs_review), `20261026_173701` (needs_review), `20261026_173807` (needs_review), `20261030_174702` (needs_review), `20261030_174745` (needs_review), `20261030_174818` (needs_review), `20261030_174847` (needs_review), `20261030_174918` (needs_review), `20261106_084741` (partial), `20261106_085301` (partial)

Also, a local extract named `20260926_155555` has no matching `.db3` in `data/`, so it is not listed.
