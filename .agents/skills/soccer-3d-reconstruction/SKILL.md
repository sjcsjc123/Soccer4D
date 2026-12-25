---
name: soccer-3d-reconstruction
description: >-
  Reconstruct a monocular soccer video or frames into a calibrated 3D ball trajectory,
  clothed SMPL-X players, real pitch and interactive WebGL2 replay. Supports direct
  Chat and API planning, visual comparison of real renders, and exact replay of a saved review.
---

# Soccer 3D reconstruction

## Rules for both entry points

- Keep each new reconstruction in its own work directory. Do not overwrite locked predictions.
- Run Stage 0 before planning. Start each window with the four compact sheets and numeric brief. After the first build, inspect synchronized source and rendered sequences in every window, using full-resolution crops where necessary. Read large numeric mesh arrays in code.
- Never read ground truth, including calibration or position CSVs, during prediction or visual review. Lock the plan and outputs before scoring. Keep post-hoc exclusions separate.
- Use Solution 2 PBR with kit colours sampled from the images. Initialize the template with native SMPL-X rotations and refine individual joints against visible landmarks and silhouettes. Keep the bone lengths fixed. Do not introduce an additional pose model.
- Use absolute source frame IDs, inclusive bounds and the requested fps everywhere. Frame zero of playback corresponds to the first requested source frame.
- Only run Fit-g on passive arcs or rolls with **at least 8 frames and (end − start) / fps ≥ 0.36**. Split each bounce. Leave short hops, active touches, held balls and unsupported gaps out of Fit-g.
- Inspect `qa/qa_verify.jpg` before reporting completion. Report uncertain depth and missed coverage even when the image reprojection error is small.

## Select the requested run

For an **exact replay** of a reviewed result, use the saved bundle and original JPGs. Skip new perception, planning and visual judgments. Use a fresh `W`. The API module accepts the same replay flags without loading model credentials. Only add `--refit-review` if the user wants to solve again using the saved judgments. See [the replay guide](../../../docs/VISUAL_REVIEW.md) for the Di María bundle and both prompts.

```bash
export PYTHONPATH=.
P=python
if [ -x .venv/bin/python ]; then P=.venv/bin/python; fi
"$P" -m soccer_recon.reconstruction.run_visual_review \
  --review-bundle "$B" --images-dir "$D" --work-dir "$W"
```

For a **pitch-only update** to a saved fit, add `--refresh-pitch` to the replay command above. Use the new `$W/review_bundle` for subsequent exact replays. Keep the original bundle intact. This option regenerates WebGL review images and cannot be combined with `--refit-review`.

Check `review_run.json`, all `checked_files` and `different_files`, then go to QA and delivery. If the user asks to review an existing initial reconstruction, set `W` to that reconstruction and start at step 5. For a fresh Chat reconstruction continue below. For a new API run follow the API section.

## 1. Preprocess

Run commands from the repository root. Set `W` to a clean output directory, `FPS` to the source rate and `P` to the soccer environment's Python.

```bash
export PYTHONPATH=.
P=python
if [ -x .venv/bin/python ]; then P=.venv/bin/python; fi
W=outputs/recon_example
FPS=25
"$P" -m soccer_recon.reconstruction.stage_preprocess \
  --raw-dir <JPG_AND_JSON_DIR> --frame-start <START> --frame-end <END> --fps "$FPS" \
  --work-dir "$W"
```

- For images without inference JSONs use `--images-dir <DIR>`. For a video use `--video <FILE>`. For raw ISSIA images add `--issia-ball-height-dir outputs/soccer_yolo/ball_height/issia_soccer/clean_temporal_fresh25_hybrid`.
- Default planning windows are balanced around 4.5 s with 1 s overlap. For exactly 6 s and 1 s overlap add `--max-chunk-s 6 --chunk-overlap-s 1 --fixed-chunks` to preprocessing or the API command. At 25 fps that gives 150 frames, a 125-frame step and 25 shared frames. Trim only the final window.
- Stage 0 runs the necessary perception, PnLCalib, pitch-line refinement, subpixel ball centering and global player tracking. Static camera refinement checks radial distortion against held-out chalk and image edges. Inspect `refine_summary.method1` in `vlm_pack/pack_meta.json` for provenance. `k1=0` can be a valid pinhole choice. Legacy camera blocks are recomputed. Use `--force-refine` to explicitly redo both refinements.

## 2. Review each window in Chat

Read `$W/vlm_pack/pack_meta.json`. Use `vlm_pack/` for a single window and the listed `vlm_pack/chunk_XX/` directories for a longer clip. For each window read these five files together.

1. `sheet_overview.jpg` gives team colours and the direction of play.
2. `sheet_ball_curve.jpg` shows image u, inverted v, noisy height and player distance. Positive image v points down.
3. `sheet_events_zoom.jpg` shows kicks, bounces, high height estimates and missing detections. Check the ball's lower edge and shadow.
4. `sheet_players_pose.jpg` pairs the image with the projected native skeleton. Check which player touches the ball, foot side, goalkeeper role, flag and facing.
5. `llm_brief.json` gives numeric observations, `sustained_height_priors`, candidate events and global actor IDs. Treat candidates as hypotheses.

## 3. Write the plan

Follow the JSON example in [prompts.py](../../../soccer_recon/reconstruction/prompts.py). Write `$W/vlm_plan.json` for a single window or `$W/vlm_plan_chunk_XX.json` for each window. Annotate events across the whole visible window. The merger uses core ownership for overlap duplicates.

- `kick_frames` records all releases, touches and catches. Read `z_est_m` from body landmarks such as ground 0.11, knee 0.5, hip 0.95, chest 1.35 and head 1.75 m. Require a sustained change in velocity or contact evidence. An overlap with a background player or a K marker alone is insufficient.
- `bounce_frames` includes rapid decaying bounces. Look for a local maximum of image v while u continues in the same direction. Use the separate gravity-based solver for short consecutive hops.
- `ground_roll_ranges` and `straight` require supporting contact evidence such as an attached shadow, a decaying bounce sequence or foot-level reception. Cross-check persistent high estimates. If the image is ambiguous, use `uncertain_height_ranges: [[start,end]]` to release both ground constraints. These frames use the single-reference height loss while preserving confirmed contacts, bounces and flight constraints. Do not infer flight from height estimates alone.
- `fitg_segments` contains qualifying passive `arc` or `straight` intervals. Follow a high cross across windows. Record each supported release and next touch in `kick_frames`, using the ball centre at the receiver's hands, head or foot for the reception height. Leave unseen contacts unknown. Never invent a touch, bounce or apex at an image or window boundary.
- Preserve visible ball centres on both ascent and descent, including overlap frames. Add `missed_ball_obs` only for a missed detection whose centre can be identified in that frame. Check the last visible centre before a gap and the first on return.
- In `skipped_segments` distinguish an in-frame `airborne_occlusion` from an actual exit (`offscreen_high_cross`). Use `descent_sparse_observations` for isolated sightings on return and `active_hold`, `active_challenge`, `occluded_by_player` or `short_hop` as applicable. The keywords `offscreen`, `outlier`, `false`, `noise`, `spurious`, `pre_entry` and `post_exit` suppress detections. Keep visible centres outside those ranges.
- `player_pose_overrides` maps each exact actor ID to a list of distinct events. For example, `{"p3":[{"action":"volley_left","event_frame":1195,"mesh_trust":0.45,"facing":"ball"}]}`. Require a known source contact frame and side for kick/pass/volley corrections. For sustained poses give `start` and `end`. Use `role` for a clearly identified goalkeeper or referee. Higher `mesh_trust` preserves more of the mesh. Verify any skipped or unresolved contact in `mesh_stats.pose_events`.
- Include `kits` for home, away, goalkeeper (`gk`) and referee, a concise Chinese `clip_summary` and 4–7 Chinese `keyframes` where applicable.

## 4. Check physics, review and build

For a single window use `--plan "$W/vlm_plan.json"` in place of `--merge-chunks`. The fast check writes `fitg_review.json` and the merged plan.

```bash
"$P" -m soccer_recon.reconstruction.stage_reconstruct --work-dir "$W" --fps "$FPS" --merge-chunks --fitg-check
```

Review any `flag_rejected`, `flag_roll_height_conflict`, `flag_high_rmse` (>8 px) or `flag_g_saturated` (≤6.45 or ≥11.75). Recheck only the relevant compact packs. Preserve rejected arcs for the fallback solver. Read `reject_reason` and `ray_fallback`. A rejected fit has no physics samples to reweight. On an accepted curved arc, a lower `trust_scale` or `allow_lateral_spin` reduces trust. Neither estimates a spin rate.

Use the following command for the initial build. To apply a correction add `--reflection-reply "$W/review.json"` with a JSON patch following `REFLECTION_SYSTEM_PROMPT`. The shared patch handler limits height releases to the affected intervals and event adjustments to three frames. For a larger verified change edit the merged plan directly and rerun with `--plan`. Re-merging would replace those edits.

```bash
"$P" -m soccer_recon.reconstruction.stage_reconstruct --work-dir "$W" --fps "$FPS" --plan "$W/vlm_plan.json"
```

## 5. Compare the replay to the source and refine it

Use the shared runner for every new Chat reconstruction. Keep the initial build in `W` and put the reviewed result in a new `V`. Include any requested export flags on this command.

```bash
V="${W}_reviewed"
"$P" -m soccer_recon.reconstruction.run_visual_review \
  --review-base "$W" --work-dir "$V" --review-window 60 --review-rounds 2 --review-steps 260
```

While `$V/review_requests/pending.json` exists, **the Chat agent** processes each pending window. Read its `system.txt`, `prompt.txt`, `comparison.jpg`, `pose.jpg`, `ball.jpg` and `actors.jpg` together. Write a JSON patch at the listed `reply.json` path, using `{}` only after visual comparison supports leaving it unchanged. Use `detail_frames` for additional source/render pairs. Run the identical command after each batch. Complete the detail requests and review the updated renders. A pending response is an intermediate checkpoint. Do not delegate this work to the user or substitute mock replies. The same [review prompt and validation](../../../soccer_recon/reconstruction/review_schema.py) govern both entry points.

For each reconstruction in Chat, compare the source, skeleton and actual WebGL render in the original camera. Review the whole action, including ordinary running, both sides of each contact, tracking gaps, overlaps, camera cuts and the ending. Inspect additional frames beyond the user's examples. Compare front/back ordering again from a second view. Check the complete page with its controls visible.

Record the visual judgments in a fresh clip-specific review folder. Keep frame IDs, colours, occlusions and action choices out of shared solver and viewer code. Use the [review format and commands](visual-review.md). Follow the ball against the moving background and separate measured centres from estimates. For a hidden interval, assess plausible flight, bounce and contact alternatives against frames before and after it. Mark the remaining uncertainty. Keep unsupported exits offscreen.

Review shirt colours before and after crossings, resolve identity changes, and inspect anatomical left and right sides. Fit the predicted mesh to the observed joints, silhouettes and contact geometry. Render again and compare adjacent frames, including frames outside the annotated set. Repeat when corrections introduce visible errors. Save original-camera render comparisons in `qa/qa_verify.jpg` and joint comparisons in `qa/qa_pose_mesh.jpg`. Report fitting residuals separately from independent evaluations.

Verify the final QA images and `review_run.json`. The last round may still contain changes. Keep any unresolved issues visible. The runner saves `$V/review_bundle` and `prediction_lock.sha256`. For delivery set `W="$V"`. Preserve the initial folder and original frames.

## API entry point

When asked for API execution, run the single command below in place of the Chat stages. The API uses the same schema, merge, motion checks, optional review patch and renderer. Use the requested profile. `--provider mock` tests the code offline with heuristic plans. Never present mock output as a live model evaluation.

```bash
"$P" -m soccer_recon.reconstruction.run_api_reconstruction --model-name <PROFILE> \
  --raw-dir <JPG_AND_JSON_DIR> --frame-start <START> --frame-end <END> --fps "$FPS" --work-dir "$W" \
  --visual-review --review-window 60 --review-rounds 2 --review-steps 260
```

Use `--images-dir` or `--video` for raw sources. The initial conditional physics review adds at most one model request. `--no-reflection` affects only that request. The subsequent `--visual-review` adds one vision call per window per round plus any detail requests and retries. At 878 frames the default two passes use 30 regular review calls. Use only the authorized model and budget. The initial solve goes in `$W/initial`, the reviewed output in `$W/web`. Resume an interrupted visual pass with `--review-base "$W/initial" --work-dir "$W"`, the same settings and no raw input flags. Check `api_usage.json` and any `reflection_reply.txt`. With `--reuse-preprocess`, the frame range, fps, chunk settings and versioned camera cache must match. `--force-refine` takes precedence.

## QA and delivery for both entry points

After a rejected Fit-g arc, the shared solver can constrain a long flight between two observed contacts if there is no intervening touch. It uses a gravity prior, drag, lateral curvature and small timing adjustments at contact. This soft constraint preserves visibility masks and depth warnings. In `reconstruct_summary.json`, check `contact_flight_review` for `used` and `reason`. Where present, `hypothesis_gap_m` measures how much the trajectory changes when height estimates are included. Report large disagreements as depth uncertainty.

New scenes have no perimeter advertising boards. Compare the pitch edges in `comparison.jpg` with the original-camera render. Check for stationary figures, broadcast overlays, duplicate lines and unwanted occlusion near the goals. Keep the source video unchanged.

Inspect `qa/qa_verify.jpg`, `reconstruct_summary.json` and, for action corrections, `qa/qa_pose_mesh.jpg`. Check the first source image, absolute frame ID and time at playback start, each chunk start and overlaps. Review `depth_review`, `fallback_flights`, contacts and counts for visible, estimated and offscreen balls. A solution gap in metres measures disagreement between solvers. Only locked in-view predictions can be scored against GT. Report matched counts, coverage, mean, median and tail errors. Separate airborne (declare threshold), ground, held-ball and missing cases as requested. Label player box-derived distances as proxies and pose checks as qualitative when no 3D GT exists.

```bash
python3 -m http.server 8739 --bind 127.0.0.1 --directory "$W/web"
```

Report the local URL, QA and plan links, `median_reproj_px` with its observation count, outstanding warnings and paths to `tracks.csv`, `camera.json` and `scene.glb`. Both builds support `--no-glb`, `--export-offline-html` and `--render-videos`. The web and original-camera MP4 apply the selected distortion. The standard glTF camera remains pinhole.
