"""Unified SoccerYolo model: YOLO11x (P2/4-P5/32 or P3/8-P5/32) 4-class detector
+ depth-accurate BoxGuidedMeshHead for 3D SMPL-X human mesh prediction.

Classes:
  0: ball
  1: player
  2: goalkeeper
  3: referee
  (other is ignored)

Multi-dataset training behavior:
- When a batch/sample comes from `issia_soccer` or `soccernet_v3` (`has_3d=False`),
  the 3D mesh branch is NOT executed and receives ZERO gradients (never updated).
- When a batch/sample comes from `worldpose` (`has_3d=True`), ALL branches
  (YOLO11x backbone, neck, 4-class detection head, and 3D mesh head) are jointly updated.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

WORKSPACE_DIR = Path(__file__).resolve().parents[2]
ULTRA_REPO_DIR = WORKSPACE_DIR / "third_party/ultralytics"
if ULTRA_REPO_DIR.is_dir() and str(ULTRA_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(ULTRA_REPO_DIR))

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import nms as yolo_nms

from .ball_height_head import BallHeightHead
from .geometry import DEFAULT_MEAN_PARAMS, DEFAULT_SMPLX_DIR
from .mesh_head import BoxGuidedMeshHead

CLASS_NAMES: Dict[int, str] = {
    0: "ball",
    1: "player",
    2: "goalkeeper",
    3: "referee",
}
CLASS_TO_ID: Dict[str, int] = {v: k for k, v in CLASS_NAMES.items()}
BALL_CLASS_ID = 0
PERSON_CLASS_IDS = (1, 2, 3)

CONFIG_DIR = WORKSPACE_DIR / "configs/detector"
DEFAULT_YOLO11X_PT = ULTRA_REPO_DIR / "pretrained_models/yolo11x.pt"
DEFAULT_YOLO_SN_BALL_PT = ULTRA_REPO_DIR / "pretrained_models/yolo-sn-ball-opt.pt"


def _extract_state_dict(pt_path: Path) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[int, str]]]:
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    m = ckpt.get("ema") or ckpt.get("model")
    if m is None:
        if isinstance(ckpt, dict) and any(k.startswith("model.") for k in ckpt):
            return ckpt, None
        raise ValueError(f"Unrecognized YOLO checkpoint format: {pt_path}")
    names = getattr(m, "names", None)
    return m.float().state_dict(), names


def transfer_yolo11x_weights(
    det_model: DetectionModel,
    yolo11x_pt: Path | str = DEFAULT_YOLO11X_PT,
    arch: str = "p2",
    verbose: bool = True,
) -> Dict[str, int]:
    """Transfer pretrained weights from COCO `yolo11x.pt` into `soccer_yolo`'s YOLO11x model.

    - For `arch='p3'` (24 layers: 0..23): transfers all backbone+neck layers 0..22 and `cv2`/intermediate
      `cv3` weights, plus remaps COCO `sports ball` (32) -> class 0 (`ball`) and COCO `person` (0) ->
      classes 1, 2, 3 (`player`, `goalkeeper`, `referee`) in the final classification convs!
    - For `arch='p2'` (30 layers: 0..29): transfers:
        * Backbone + top-down FPN layers `0..16` -> `0..16` (100% exact!)
        * Bottom-up PAN layers `17, 19, 20, 22` -> `23, 25, 26, 28` (100% exact!)
      This transfers >93% of YOLO11x's 57M pretrained parameters cleanly while initializing the new
      P2/4 high-res small-ball branch (`17..22`) and 4-scale Detect head (`29`) cleanly!
    """
    src_sd, _ = _extract_state_dict(Path(yolo11x_pt))
    dst_sd = det_model.state_dict()

    if arch == "p2":
        # Map destination layer index -> source yolo11x.pt layer index
        layer_map = {i: i for i in range(17)}  # 0..16 exact
        layer_map.update({23: 17, 25: 19, 26: 20, 28: 22})
    elif arch == "p3":
        layer_map = {i: i for i in range(24)}
    else:
        raise ValueError(f"Unsupported arch: {arch!r} (expected 'p2' or 'p3')")

    loaded = 0
    remapped_cls = 0
    skipped = 0
    new_sd = {}

    for dk, dv in dst_sd.items():
        if not dk.startswith("model."):
            continue
        parts = dk.split(".")
        try:
            d_layer = int(parts[1])
        except ValueError:
            continue
        if d_layer not in layer_map:
            skipped += 1
            continue
        s_layer = layer_map[d_layer]
        sk = ".".join(["model", str(s_layer)] + parts[2:])
        if sk in src_sd and src_sd[sk].shape == dv.shape:
            new_sd[dk] = src_sd[sk].to(dv.dtype)
            loaded += 1
        elif (
            arch == "p3"
            and d_layer == 23
            and ".cv3." in dk
            and sk in src_sd
            and src_sd[sk].shape[0] == 80
            and dv.shape[0] == 4
            and src_sd[sk].shape[1:] == dv.shape[1:]
        ):
            # Remap COCO 80-class final cls conv: sports ball (32) -> 0, person (0) -> 1, 2, 3
            src_t = src_sd[sk].to(dv.dtype)
            remapped = dv.clone()
            remapped[0] = src_t[32]  # sports ball -> ball
            remapped[1] = src_t[0]   # person -> player
            remapped[2] = src_t[0]   # person -> goalkeeper
            remapped[3] = src_t[0]   # person -> referee
            new_sd[dk] = remapped
            remapped_cls += 1
        else:
            skipped += 1

    det_model.load_state_dict(new_sd, strict=False)
    stats = {
        "transferred_tensors": loaded,
        "remapped_cls_tensors": remapped_cls,
        "fresh_tensors": skipped,
        "total_tensors": len(dst_sd),
    }
    if verbose:
        pct = 100.0 * (loaded + remapped_cls) / max(len(dst_sd), 1)
        print(
            f"[SoccerYolo] Transferred {loaded} tensors (+{remapped_cls} remapped cls) / "
            f"{len(dst_sd)} ({pct:.1f}%) from {Path(yolo11x_pt).name} into arch={arch}",
            flush=True,
        )
    return stats


class SoccerYolo(nn.Module):
    """Unified YOLO11x 4-class detector + BoxGuidedMeshHead (3D SMPL-X) model."""

    def __init__(
        self,
        arch: str = "p2",
        nc: int = 4,
        pretrained_yolo11x: Optional[Path | str] = DEFAULT_YOLO11X_PT,
        smplx_dir: Path | str = DEFAULT_SMPLX_DIR,
        mean_params_path: Path | str = DEFAULT_MEAN_PARAMS,
        mesh_d_model: int = 512,
        mesh_depth: int = 3,
        mesh_num_heads: int = 8,
        mesh_roi_size: int = 7,
        mesh_dropout: float = 0.0,
        enable_mesh: bool = True,
        enable_ball_height: bool = False,
        ball_height_config: Optional[Dict[str, Any]] = None,
        verbose: bool = True,
    ):
        super().__init__()
        assert arch in ("p2", "p3"), f"Unsupported arch: {arch}"
        self.arch = arch
        self.nc = int(nc)
        self.enable_mesh = bool(enable_mesh)
        self.enable_ball_height = bool(enable_ball_height)

        cfg_path = CONFIG_DIR / (
            "yolo11x_soccer_p2.yaml" if arch == "p2" else "yolo11x_soccer_p3.yaml"
        )
        self.detector = DetectionModel(cfg=str(cfg_path), ch=3, nc=self.nc, verbose=False)
        self.detector.names = dict(CLASS_NAMES)

        if pretrained_yolo11x is not None and Path(pretrained_yolo11x).is_file():
            transfer_yolo11x_weights(self.detector, pretrained_yolo11x, arch=arch, verbose=verbose)

        # Inspect FPN feature channels & strides feeding the Detect layer
        detect_head = self.detector.model[-1]
        self.detect_from: Tuple[int, ...] = tuple(int(i) for i in detect_head.f)
        self.fpn_strides: Tuple[int, ...] = tuple(int(round(float(s))) for s in detect_head.stride.tolist())
        self.fpn_channels: Tuple[int, ...] = tuple(
            int(branch[0].conv.in_channels) for branch in detect_head.cv2
        )
        self.max_stride: int = max(self.fpn_strides)

        # Build depth-accurate BoxGuidedMeshHead attached directly to YOLO11x FPN features
        if self.enable_mesh:
            self.mesh_head: Optional[BoxGuidedMeshHead] = BoxGuidedMeshHead(
                fpn_channels=self.fpn_channels,
                fpn_strides=self.fpn_strides,
                roi_size=mesh_roi_size,
                d_model=mesh_d_model,
                depth=mesh_depth,
                num_heads=mesh_num_heads,
                dropout=mesh_dropout,
                smplx_dir=smplx_dir,
                mean_params_path=mean_params_path,
            )
        else:
            self.mesh_head = None

        if self.enable_ball_height:
            self.ball_height_head: Optional[BallHeightHead] = BallHeightHead(
                fpn_channels=self.fpn_channels,
                config=ball_height_config,
            )
        else:
            self.ball_height_head = None

    def freeze_for_ball_height_training(self) -> None:
        """Freeze 100% of detector + mesh_head (weights & BN stats) and train ONLY ball_height_head."""
        assert self.ball_height_head is not None, "ball_height_head is not enabled on this model"
        for p in self.detector.parameters():
            p.requires_grad_(False)
        self.detector.eval()
        if self.mesh_head is not None:
            for p in self.mesh_head.parameters():
                p.requires_grad_(False)
            self.mesh_head.eval()
        for p in self.ball_height_head.parameters():
            p.requires_grad_(True)
        self.ball_height_head.train()

    @property
    def detect_layer(self) -> nn.Module:
        return self.detector.model[-1]

    def forward_fpn_and_detect(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], Any]:
        """Run YOLO11x backbone + neck + Detect head in a SINGLE pass, returning both
        multi-scale FPN feature maps and raw Detect outputs (compatible with v8DetectionLoss
        in train mode and decoded predictions in eval mode).
        """
        saved: List[Optional[torch.Tensor]] = []
        y: Any = x
        layers = self.detector.model
        save_set = set(self.detector.save) | set(self.detect_from)

        for layer in layers[:-1]:
            if layer.f != -1:
                y = (
                    saved[layer.f]
                    if isinstance(layer.f, int)
                    else [y if j == -1 else saved[j] for j in layer.f]
                )
            y = layer(y)
            saved.append(y if layer.i in save_set else None)

        fpn_feats: List[torch.Tensor] = [
            y if idx == -1 else saved[idx] for idx in self.detect_from
        ]
        # Pass a shallow copy of the list so Detect.forward cannot mutate our fpn_feats references
        det_out = layers[-1](list(fpn_feats))
        return fpn_feats, det_out

    def forward(
        self,
        images: torch.Tensor,
        *,
        run_mesh: bool = False,
        mesh_image_indices: Optional[torch.Tensor] = None,
        mesh_boxes_list: Optional[Sequence[torch.Tensor]] = None,
        K_in: Optional[torch.Tensor] = None,
        k_dist: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Unified forward pass with strict dataset-conditional 3D mesh routing.

        Training usage:
        - `issia_soccer` / `soccernet_v3` batches: pass `run_mesh=False` (or empty `mesh_image_indices`).
          `self.mesh_head` is NOT invoked at all -> its gradients remain `None` (no updates, no weight decay).
        - `worldpose` (or mixed batches containing WorldPose samples): pass `run_mesh=True` along with
          `mesh_image_indices` pointing ONLY to the WorldPose items in the batch, plus their person
          boxes (`player`, `goalkeeper`, `referee` — never `ball`) and camera intrinsics `K_in` / `k_dist`.
          Both YOLO11x and `self.mesh_head` receive gradients and update jointly!
        """
        fpn_feats, det_out = self.forward_fpn_and_detect(images)
        result: Dict[str, Any] = {
            "det_out": det_out,
            "fpn_feats": fpn_feats,
            "mesh_out": None,
        }

        if (
            run_mesh
            and self.mesh_head is not None
            and mesh_boxes_list is not None
            and K_in is not None
            and len(mesh_boxes_list) > 0
        ):
            if mesh_image_indices is not None:
                if mesh_image_indices.numel() == 0:
                    return result
                sub_feats = [f[mesh_image_indices] for f in fpn_feats]
            else:
                sub_feats = fpn_feats

            has_any_box = any(b is not None and b.numel() > 0 for b in mesh_boxes_list)
            if has_any_box:
                result["mesh_out"] = self.mesh_head(
                    fpn_feats=sub_feats,
                    input_hw=(images.shape[2], images.shape[3]),
                    boxes_in_list=mesh_boxes_list,
                    K_in=K_in,
                    k_dist=k_dist,
                )
        return result

    @torch.no_grad()
    def predict_batch(
        self,
        images: torch.Tensor,
        *,
        K_in: Optional[torch.Tensor] = None,
        k_dist: Optional[torch.Tensor] = None,
        conf_thres: float = 0.25,
        ball_conf_thres: Optional[float] = None,
        iou_thres: float = 0.50,
        max_det: int = 100,
        run_mesh: bool = True,
    ) -> Dict[str, Any]:
        """End-to-end inference returning 4-class detections AND 3D SMPL-X meshes for all
        detected persons (player, goalkeeper, referee — excluding ball).
        """
        was_training = self.training
        self.eval()
        try:
            dev = images.device
            B, _, H_in, W_in = images.shape
            fpn_feats, det_out = self.forward_fpn_and_detect(images)
            # In eval mode, Detect returns (preds_decoded, raw_dict)
            raw_pred = det_out[0] if isinstance(det_out, (tuple, list)) else det_out

            min_conf = min(conf_thres, ball_conf_thres) if ball_conf_thres is not None else conf_thres
            nms_preds = yolo_nms.non_max_suppression(
                raw_pred,
                conf_thres=min_conf,
                iou_thres=iou_thres,
                agnostic=False,
                max_det=max_det,
                nc=self.nc,
            )

            detections: List[Dict[str, torch.Tensor]] = []
            person_boxes_list: List[torch.Tensor] = []
            person_det_indices: List[torch.Tensor] = []

            for b in range(B):
                p = nms_preds[b]  # [M, 6]: x1, y1, x2, y2, conf, cls
                if p.numel() > 0:
                    boxes = p[:, :4]
                    scores = p[:, 4]
                    classes = p[:, 5].long()
                    # Apply class-specific confidence threshold if ball_conf_thres differs
                    if ball_conf_thres is not None:
                        keep_c = torch.where(
                            classes == BALL_CLASS_ID,
                            scores >= ball_conf_thres,
                            scores >= conf_thres,
                        )
                        boxes, scores, classes = boxes[keep_c], scores[keep_c], classes[keep_c]
                    # Clip boxes to input image bounds
                    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(W_in))
                    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(H_in))
                else:
                    boxes = torch.zeros((0, 4), device=dev, dtype=torch.float32)
                    scores = torch.zeros((0,), device=dev, dtype=torch.float32)
                    classes = torch.zeros((0,), device=dev, dtype=torch.long)

                detections.append({"boxes": boxes, "scores": scores, "classes": classes})
                p_mask = classes >= 1  # player(1), goalkeeper(2), referee(3); excludes ball(0)
                person_det_indices.append(p_mask.nonzero(as_tuple=True)[0])
                person_boxes_list.append(boxes[p_mask])

            mesh_out = None
            if run_mesh and self.mesh_head is not None:
                if K_in is None:
                    # Default pinhole intrinsics: focal = max(W_in, H_in).
                    # Because BoxGuidedMeshHead is focal-invariant, 2D projected mesh scale stays exact!
                    f_ass = float(max(W_in, H_in))
                    K_in = torch.tensor(
                        [[f_ass, 0.0, W_in * 0.5], [0.0, f_ass, H_in * 0.5], [0.0, 0.0, 1.0]],
                        device=dev,
                        dtype=torch.float32,
                    ).unsqueeze(0).expand(B, -1, -1).contiguous()
                if any(pb.numel() > 0 for pb in person_boxes_list):
                    mesh_out = self.mesh_head(
                        fpn_feats=fpn_feats,
                        input_hw=(H_in, W_in),
                        boxes_in_list=person_boxes_list,
                        K_in=K_in.to(dev),
                        k_dist=k_dist.to(dev) if k_dist is not None else None,
                    )

            return {
                "detections": detections,
                "person_det_indices": person_det_indices,
                "mesh": mesh_out,
            }
        finally:
            self.train(was_training)

    def parameter_groups(
        self,
        backbone_lr: float = 1e-4,
        head_lr: float = 5e-4,
        mesh_lr: float = 3e-4,
        weight_decay: float = 5e-4,
    ) -> List[Dict[str, Any]]:
        """Differential LR & weight-decay groups (no decay on biases/LayerNorm/BatchNorm/GroupNorm)."""
        no_decay_types = (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)
        no_decay_ids = set()
        for module in self.modules():
            if isinstance(module, no_decay_types):
                for p in module.parameters(recurse=False):
                    no_decay_ids.add(id(p))

        buckets: Dict[Tuple[str, bool], List[nn.Parameter]] = {
            ("backbone", True): [],
            ("backbone", False): [],
            ("det_head", True): [],
            ("det_head", False): [],
            ("mesh_head", True): [],
            ("mesh_head", False): [],
        }

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            decay = not (p.ndim <= 1 or name.endswith(".bias") or id(p) in no_decay_ids)
            if name.startswith("mesh_head."):
                group = "mesh_head"
            elif name.startswith("detector.model."):
                try:
                    layer_idx = int(name.split(".")[2])
                except ValueError:
                    layer_idx = 0
                # Backbone (0..10) gets lower LR; new P2/4 layers & Detect head get head_lr
                if self.arch == "p2" and (17 <= layer_idx <= 22 or layer_idx == 29):
                    group = "det_head"
                elif self.arch == "p3" and layer_idx == 23:
                    group = "det_head"
                elif layer_idx <= 10:
                    group = "backbone"
                else:
                    group = "backbone"
            else:
                group = "det_head"
            buckets[(group, decay)].append(p)

        lr_map = {"backbone": backbone_lr, "det_head": head_lr, "mesh_head": mesh_lr}
        param_groups = []
        for (gname, decay), params in buckets.items():
            if not params:
                continue
            param_groups.append(
                {
                    "name": f"{gname}_{'decay' if decay else 'nodecay'}",
                    "params": params,
                    "lr": lr_map[gname],
                    "weight_decay": weight_decay if decay else 0.0,
                }
            )
        return param_groups


def build_soccer_yolo(
    arch: str = "p2",
    pretrained_yolo11x: Optional[Path | str] = DEFAULT_YOLO11X_PT,
    checkpoint: Optional[Path | str] = None,
    ball_height_checkpoint: Optional[Path | str] = None,
    device: str | torch.device = "cpu",
    **kwargs,
) -> SoccerYolo:
    """Build SoccerYolo and optionally load a saved soccer_yolo checkpoint (+ ball height head)."""
    bh_ck = None
    ck = None
    if checkpoint is not None:
        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and "ball_height_config" in ck:
            if kwargs.get("enable_ball_height", False) and "ball_height_config" not in kwargs:
                kwargs["ball_height_config"] = ck["ball_height_config"]
    if ball_height_checkpoint is not None:
        bh_ck = torch.load(str(ball_height_checkpoint), map_location="cpu", weights_only=False)
        kwargs.setdefault("enable_ball_height", True)
        if "config" in bh_ck and "ball_height_config" not in kwargs:
            kwargs["ball_height_config"] = bh_ck["config"]
    model = SoccerYolo(
        arch=arch,
        pretrained_yolo11x=None if checkpoint is not None else pretrained_yolo11x,
        **kwargs,
    )
    if ck is not None:
        sd = ck.get("ema") or ck.get("model") or ck
        if not model.enable_mesh:
            sd = {k: v for k, v in sd.items() if not k.startswith("mesh_head.")}
        if not model.enable_ball_height:
            sd = {k: v for k, v in sd.items() if not k.startswith("ball_height_head.")}
        has_bh_in_sd = any(k.startswith("ball_height_head.") for k in sd)
        if model.enable_ball_height and not has_bh_in_sd:
            # Base detector+mesh checkpoint (e.g. last.pt) loaded before attaching fresh/separate ball_height_head
            missing, unexpected = model.load_state_dict(sd, strict=False)
            bad_missing = [k for k in missing if not k.startswith("ball_height_head.")]
            if bad_missing or unexpected:
                raise RuntimeError(f"Base checkpoint load mismatch: missing={bad_missing}, unexpected={unexpected}")
        else:
            model.load_state_dict(sd, strict=True)
    if bh_ck is not None:
        assert model.ball_height_head is not None
        bh_sd = bh_ck.get("ball_height_head") or bh_ck.get("model") or bh_ck
        model.ball_height_head.load_state_dict(bh_sd, strict=True)
    return model.to(device)
