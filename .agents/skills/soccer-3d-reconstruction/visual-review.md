# Visual review of an initial replay

Use the original source images and the calibrated camera from the initial build. The reviewer supplies observations for this clip. Keep the source record, original animation and original plan available so that a later comparison can reveal regressions.

## Shared workflow

Use [step 5 of the skill](SKILL.md) for a new visual pass. Chat writes the per-window replies requested by the runner. API sends the same four image sheets and instructions to the selected multimodal endpoint. The runner validates the replies, merges corrections and re-renders before the next round. Use the [reproduction guide](../../../docs/VISUAL_REVIEW.md) to replay a frozen result or resume a review. The sections below document the merged inputs and low-level commands for inspecting a solve.

## Review files

Set `W` to the initial reconstruction, `V` to a different directory for this reviewed version and `P` to the soccer Python executable. All times below are absolute source frame IDs. Use the initial actor IDs and native source pixel coordinates. A joint on the player's right uses the anatomical right even when it appears on the left of the image.

* `$V/evidence.json` contains lists `cuts`, `contacts`, `occlusion_order`, `image_centres`, `uncertain` and `notes`. Each cut is the first frame of the next shot. Contact rows contain frame, actor ID and joint name. Occlusion rows contain first frame, last frame, actor ID and either `front` or `behind` for the ball relative to the actor. Centre rows contain frame, u and v. Uncertain ranges are inclusive pairs. Use empty lists for absent observations.
* Optional evidence includes `unresolved` for rejected observations with an estimated position, `position_priors` for inferred rows containing frame and world x, y, z, `inferred_bounces` for estimated impacts, and `breaks` for other discontinuities in velocity. Document the basis and uncertainty in `notes`. An estimated centre never counts as a pixel measurement. Optional `height_guides` contain first frame, last frame and a relative weight on prior height. Check sensitivity to these weights.
* `$V/team/review.json` contains `assignments` and `links`. An assignment has `id`, `start`, `end`, `kit` and `note`. A link has `from`, `to` and `frame_id` for the first frame of the continuation. Link identities only after inspecting both sides of the interruption. Apply simultaneous reassignments at shot changes. Within a shot the intervening poses will be marked as estimates. Optional reviewed `kit_*.png` files in this folder replace the corresponding textures.
* `$V/pose_review/review.json` contains an `annotations` list. Each record has `id`, `frame_id`, `joints` and `note`. Use visible points, for instance `"joints": {"leftKnee": [u, v]}` with numeric coordinates. See `JOINTS` in [visual_review.py](../../../soccer_recon/reconstruction/visual_review.py) for the template order. Review hard poses and ordinary motion throughout the clip. Skip invisible landmarks.
* For an uninterrupted high pass, optionally supply `$V/flight/review.json` with a `frames` list. Each row has `frame_id`, `xyz`, `uv` and `status`. Use null for missing image coordinates and mark those rows as estimated. For several passes combine their disjoint rows. To recover faint balls, [review_flight.py](../../../soccer_recon/reconstruction/review_flight.py) takes `--input`, `--camera "$W/web/data.json"`, `--images` and `--output`. Its input has two `contacts` with `frame_id` and `xyz`, coarse `image_landmarks` as frame, u, v triples, `accepted_from_visual_review` inclusive ranges, optional `rejected_from_visual_review` keyed by frame, and `notes`. Inspect registered motion crops before accepting measurements. Keep flying balls distinct from boots, signs and specular highlights.

## Fit, inspect and export

The initial build supplies the matching JPEG and perception records in `raw_jsons`, the merged plan, camera, appearance, PBR mesh and animation. Regenerate measurements when changing the initial build or cameras.

```bash
"$P" -m soccer_recon.reconstruction.visual_review "$W" "$V" --stage prepare
"$P" -m soccer_recon.reconstruction.visual_review "$W" "$V" --stage fit
"$P" -m soccer_recon.reconstruction.visual_review "$W" "$V" --stage preview
```

Inspect the rendered preview, revisit the review files and rerun fit and preview as needed. Compare the same camera and crop with the initial build, checking foot placement, airborne poses and support legs. Inspect the source and 3D views with and without overlays. Use `work/solution.npz` for skeleton and ball comparisons. Its `ix` values are indices in the source frame list. The arrays `prev_uv` and `uv` hold old and revised projections.

```bash
"$P" -m soccer_recon.reconstruction.visual_review "$W" "$V" --stage export
```

Use the reviewed web folder for delivery. The replay includes `visual_review.json` with evidence and the initial plan, `reconstruct_summary.json` with counts, CSV tracks, camera and GLB. The standalone HTML embeds the PBR animation and images. The separate GLB uses simplified articulated geometry. Verify the web and offline viewers, output alignment, playback controls, texture availability and any depth ambiguity before reporting completion. API runs with `--visual-review` use actual WebGL comparisons. Keep API mock results separate from model evaluations.
