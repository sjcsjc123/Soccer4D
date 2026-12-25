# Training data and evaluation inputs

Preprocessing a new video uses the operator's source images and asset packs 01–03. A local playback demo uses pack 05. Neither workflow needs the training corpus.

## Optional training data

Obtain the datasets and annotations separately from their respective providers. Keep them outside Git. The indexer reads the following locations relative to the repository root.

| Source | Directory | Expected input |
| --- | --- | --- |
| ISSIA-Soccer | `data/issia_soccer/` | Six camera videos in `original/videos` and ViPER XGTF labels in `original/annotations` |
| SoccerNet v3 | `data/soccernet_v3/` | League, season and match directories containing images and `Labels-v3.json` |
| WorldPose | `data/worldpose/data/worldpose_full_20261013/` | Split assignments, source frames and the corresponding annotations |
| Local footage | `data/self/segments/` | Operator-provided images for private experiments |

The earlier nested ISSIA and SoccerNet layouts are also recognized. Set `SOCCER4D_WORLDPOSE_ROOT` to use the same custom WorldPose directory for indexing, training, evaluation and the perception test. Root flags on the indexing command override its defaults.

The training indexer also needs role and ball pseudo-labels under `outputs/pseudo_labels/` and projected person boxes at `outputs/player_detection_eval/worldpose_gt_boxes_all.json`. Set `--pseudo-root` or `--worldpose-gt-all-json` if these are stored elsewhere. The project does not distribute these derived labels. Training on frozen ball features requires a separate feature cache and a training checkpoint. Pass their locations with `--cache-root` and `--checkpoint`. The inference checkpoint in 01 is intended for prediction.

```bash
python -m soccer_recon.perception.data.prepare_index --help
python -m soccer_recon.perception.train --help
python -m soccer_recon.perception.ball_height_cache --help
python -m soccer_recon.perception.train_ball_height --help
```

Build frozen features with `python -m soccer_recon.perception.ball_height_cache --dataset issia_soccer --checkpoint /path/to/training.pt` before fitting the height head. Use the same dataset and cache directory for the trainer. Before batch updates to local segment annotations, run `python -m soccer_recon.perception.backup_segments_jsons` and check the backup manifest.

The default index directory is `outputs/data_index/`. For transfer learning, supply `--pretrained-yolo11x` with a compatible training checkpoint. Without it the trainer warns before random initialization. The optional real-data test in `scripts/verify_perception.py` requires WorldPose annotations and an appropriate device.

## Distribution boundaries

Keep full broadcasts, training data, private annotations, caches and credentials out of the source archive. Review the separate terms for each dataset, model, face texture, broadcast and derivative mesh before redistributing any pack. The root license covers the project's own code. See [third-party sources](../third_party/README.md) for the PnLCalib code and ball3d reference terms. In particular, ball3d's included license is CC BY-NC-SA 4.0. A complete mirror of this research workspace should not be labelled uniformly MIT.
