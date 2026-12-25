"""Exercise the public cache/trainer interface without weights, a GPU or real clips."""
import json

import numpy as np
import pytest
import torch

from soccer_recon.perception import ball_height_cache as cache
from soccer_recon.perception import train_ball_height as trainer
from soccer_recon.perception.data import sources


def test_cache_and_trainer_use_public_layout():
    assert cache.DEFAULT_CACHE_ROOT == trainer.DEFAULT_CACHE_ROOT == sources.ROOT / "outputs/cache/ball_height"
    assert cache.DEFAULT_LAST_CKPT == trainer.DEFAULT_LAST_CKPT
    assert cache.DEFAULT_ISSIA_ROOT == sources.DEFAULT_ISSIA_ROOT
    assert cache.DEFAULT_REF_YOLOH_ROOT == sources.DATA / "self/ball_height"
    assert cache.default_ball_height_config()["window_frames"] == 25


def test_self_index_rejects_wrong_quality_uids(tmp_path):
    frames = tmp_path / "segments"
    ref = tmp_path / "labels"
    index = ref / "v2/cache/val"
    quality = ref / "v3/quality/val"
    for path in (frames, index, quality):
        path.mkdir(parents=True)
    (frames / "index.jsonl").write_text("", encoding="utf-8")
    np.savez(index / "centers.npz", uid=["seq:12"])
    np.savez(index / "frames.npz", sequence=["seq"], frame_id=[12], image_valid=[False])
    np.save(quality / "uid.npy", ["seq:13"])
    with pytest.raises(RuntimeError, match="UID mismatch"):
        cache._prepare_self(tmp_path / "cache", ["val"], frames, ref)
    assert not (tmp_path / "cache/val/index_manifest.json").exists()


def test_assemble_and_load_causal_features(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    channels = [2, 3, 4, 5]
    _, _, _, scene_dim, local_dim = cache.raw_local_spec(channels)
    spec = {"complete": True, "contract": {"fpn_channels": channels, "input_hw": [32, 64]}}
    (split / "feature_manifest.json").write_text(json.dumps(spec), encoding="utf-8")
    np.savez(
        split / "frames.npz",
        frame_id=[11, 12], sequence=["seq", "seq"], image_valid=[True, True],
        camera_valid=[True, True], camera_image_wh=[[64, 32]] * 2,
        K=[[[32, 0, 32], [0, 32, 16], [0, 0, 1]]] * 2,
        R=[np.diag([1, -1, -1])] * 2, C=[[0, 0, 8]] * 2,
    )
    np.savez(
        split / "centers.npz",
        windows=[[-1] * 23 + [0, 1]], uid=["seq:12"], sequence=["seq"], frame_id=[12],
        original_index=[0], xyz=[[0, 0, 0.5]], shape=[[32, 64]], ball_box=[[0.5, 0.5, 0.1, 0.1]],
    )
    np.save(split / "trusted.npy", [True])
    layout = cache._extract_layout(2, 3, local_dim, scene_dim)
    arrays = {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in layout.items()}
    arrays["done"][:] = True
    arrays["original_hw"][:] = [32, 64]
    arrays["affine"][:, 0] = 1
    arrays["boxes"][:, 0] = [31, 15, 33, 17]
    arrays["candidate_valid"][:, 0] = True
    arrays["scores"][:, 0] = 0.95
    arrays["raw_scene"][1] = 7
    for name, array in arrays.items():
        np.save(split / f"{name}.npy", array)
    cache._assemble_splits(tmp_path, ["val"])
    store = trainer.SplitFeatureStore(split, torch.device("cpu"), gpu_feature_cache="never")
    batch = store.get_batch(np.array([0]))
    assert store.uid.tolist() == ["seq:12"]
    assert batch["matched"].item() and batch["geometry_valid"].item()
    assert batch["history_raw_local"].shape == (1, 25, local_dim)
    assert batch["history_valid"].tolist() == [[False] * 23 + [True, True]]
    assert batch["raw_scene"].tolist() == [[7] * scene_dim]
    assert batch["gt"].tolist() == [[0, 0, 0.5]]
