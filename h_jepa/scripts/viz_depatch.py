#!/usr/bin/env python3
"""Visualize DePatch foveation boxes/heatmaps and compute Foveation Concentration Scores.

Theoretical References:
    - Chen et al. (2021), "DPT: Deformable Patch-based Transformer for Visual
      Recognition", ACM MM 2021 (arXiv:2107.14467) (deformable patch boxes).
    - Jaderberg et al. (2015), "Spatial Transformer Networks", NeurIPS 2015
      (arXiv:1506.02025) (bilinear ``align_corners=False`` normalized-to-pixel
      mapping ``x_px = (x_norm + 1) * W / 2 - 0.5``).
    - Parzen (1962), "On Estimation of a Probability Density Function and Mode",
      Annals of Mathematical Statistics 33(3); Silverman (1986), "Density
      Estimation for Statistics and Data Analysis" (Gaussian KDE heatmaps).
    - FoveaJEPA Foveation Concentration & Canonical-Grid Enrichment (original
      diagnostic; see ``docs/THEORETICAL_REFERENCES.md``).

Examples:
  # Synthetic smoke test (no dataset or checkpoints needed):
  python scripts/viz_depatch.py --synthetic-demo --out-dir /tmp/viz_smoke

  # Compare trained checkpoints on held-out FourRoom Distractors frames:
  python scripts/viz_depatch.py \
    --ckpts conv=/path/conv_object.ckpt depatch=/path/depatch_object.ckpt depatch_idm=/path/depatch_idm_object.ckpt \
    --dataset fourroom_tp35_d1_val --num-frames 32 --out-dir ./viz_fourroom
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

HJEPA_DIR = Path(__file__).resolve().parents[1]
if str(HJEPA_DIR) not in sys.path:
    sys.path.insert(0, str(HJEPA_DIR))

from models.depatch import DeformablePatchEmbed

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# FourRoomDistractorsEnv default RGB colors
FOURROOM_AGENT_RGB = np.array([255, 0, 0], dtype=np.float32)
FOURROOM_DISTRACTOR0_RGB = np.array([0, 114, 178], dtype=np.float32)


def _select_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Prefer CPU over Apple Silicon MPS in auto mode because DePatch uses
    # F.grid_sample(..., padding_mode="border"), which MPS does not support.
    return torch.device("cpu")


def _find_depatch(model: torch.nn.Module) -> DeformablePatchEmbed | None:
    for sub in model.modules():
        if isinstance(sub, DeformablePatchEmbed):
            return sub
    return None


def _canonical_boxes(batch_size: int, grid_size: int = 16) -> np.ndarray:
    """Return canonical rigid-grid boxes [B, G*G, 4] as (cx, cy, hw, hh) in [-1, 1]."""
    c1d = np.linspace(-1.0 + 1.0 / grid_size, 1.0 - 1.0 / grid_size, grid_size, dtype=np.float32)
    cy, cx = np.meshgrid(c1d, c1d, indexing="ij")
    hw = np.full_like(cx, 1.0 / grid_size)
    hh = np.full_like(cy, 1.0 / grid_size)
    boxes = np.stack([cx.reshape(-1), cy.reshape(-1), hw.reshape(-1), hh.reshape(-1)], axis=-1)
    return np.repeat(boxes[None, :, :], batch_size, axis=0)


def _norm_to_px(coord_norm: np.ndarray, size: int) -> np.ndarray:
    """Convert PyTorch ``grid_sample(align_corners=False)`` coords in [-1, 1] to pixel indices."""
    return (coord_norm + 1.0) * (size * 0.5) - 0.5


def _detect_color_centroid(rgb_u8: np.ndarray, target_rgb: np.ndarray, threshold: float = 90.0) -> np.ndarray | None:
    """Fallback RGB color-mask centroid (x, y) in pixels when GT FourRoom xy is unavailable."""
    img = rgb_u8.astype(np.float32)
    dist = np.linalg.norm(img - target_rgb[None, None, :], axis=-1)
    mask = dist < threshold
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float32)


def _resolve_env_mode(
    env_mode: str,
    dataset_name: str,
    available_keys: set[str],
) -> str:
    """Resolve entity-concentration mode: 'fourroom' or 'none'.

    Prevents non-FourRoom datasets (e.g., Visual AntMaze where 'xy' is in MuJoCo
    world meters, or Push-T where blue RGB matches the T-block/agent) from
    producing invalid FourRoom Foveation Concentration metrics.
    """
    mode = str(env_mode).lower()
    if mode in ("fourroom", "none"):
        return mode
    if mode != "auto":
        raise ValueError(f"Invalid env_mode '{env_mode}'. Choose from ('auto', 'fourroom', 'none')")
    has_distractor_key = any(re.fullmatch(r"distractor\d+_xy", k) for k in available_keys)
    if "fourroom" in dataset_name.lower() or has_distractor_key:
        return "fourroom"
    return "none"


def _normalize_distractor_xy(distractor_xy: np.ndarray | None, batch_size: int) -> np.ndarray | None:
    """Normalize distractor coords to shape [B, M, 2] (accepts [B, 2] or [B, M, 2])."""
    if distractor_xy is None:
        return None
    arr = np.asarray(distractor_xy, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3 or arr.shape[0] != batch_size or arr.shape[2] != 2:
        raise ValueError(
            f"Expected distractor_xy with shape ({batch_size}, 2) or ({batch_size}, M, 2), got {arr.shape}"
        )
    return arr


def _disjoint_entity_masks(
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    agent_pt: np.ndarray | None,
    dist_pts: np.ndarray | None,
    radius_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    """Partition patches into mutually exclusive (agent, distractor, background) masks.

    If a patch lies within ``radius_px`` of both the agent and a distractor, it is
    assigned exclusively to the nearest entity so ``in_agent + in_dist + in_bg == 1``.
    """
    n = pts_x.shape[0]
    d_agent = np.full(n, np.inf, dtype=np.float64)
    has_agent = agent_pt is not None and bool(np.all(np.isfinite(agent_pt)))
    if has_agent:
        ax, ay = float(agent_pt[0]), float(agent_pt[1])
        d_agent = np.hypot(pts_x - ax, pts_y - ay)

    d_dist = np.full(n, np.inf, dtype=np.float64)
    has_dist = False
    if dist_pts is not None:
        for j in range(dist_pts.shape[0]):
            if np.all(np.isfinite(dist_pts[j])):
                has_dist = True
                dx, dy = float(dist_pts[j, 0]), float(dist_pts[j, 1])
                d_dist = np.minimum(d_dist, np.hypot(pts_x - dx, pts_y - dy))

    in_agent_raw = d_agent <= radius_px
    in_dist_raw = d_dist <= radius_px
    overlap = in_agent_raw & in_dist_raw

    in_agent = in_agent_raw & (~overlap | (d_agent <= d_dist))
    in_dist = in_dist_raw & (~overlap | (d_dist < d_agent))
    in_bg = ~(in_agent | in_dist)
    return in_agent, in_dist, in_bg, has_agent, has_dist


def compute_foveation_concentration(
    boxes_norm: np.ndarray,
    img_size: int,
    agent_xy: np.ndarray | None,
    distractor_xy: np.ndarray | None,
    radii_px: tuple[float, ...] = (14.0, 21.0, 28.0),
    grid_size: int | None = None,
) -> dict:
    """Compute global DePatch geometry stats and (when entity coords exist) Foveation Concentration.

    When ``agent_xy`` / ``distractor_xy`` are provided (FourRoom), patches are
    partitioned into mutually exclusive ``(agent, distractor, background)`` sets
    via nearest-entity tie-breaking on overlapping disks, and enrichment is
    normalized against the **exact canonical rigid-grid patch fraction** on the
    same frames so a rigid Conv2d grid achieves an exact ``1.00x`` baseline even
    near image borders.

    Args:
        boxes_norm: [B, N, 4] array of (cx, cy, hw, hh) in [-1, 1].
        img_size: image height/width in pixels (e.g., 224).
        agent_xy: [B, 2] pixel coords (x, y) of controllable red agent, or None.
        distractor_xy: [B, 2] or [B, M, 2] pixel coords (x, y) of distractors (NaN rows ignored), or None.
        radii_px: evaluation radii in pixels around entity centers.
    """
    b, n, _ = boxes_norm.shape
    if grid_size is None:
        grid_size = int(round(math.sqrt(n)))
    canonical = _canonical_boxes(b, grid_size=grid_size)
    cx_px = _norm_to_px(boxes_norm[..., 0], img_size)  # [B, N]
    cy_px = _norm_to_px(boxes_norm[..., 1], img_size)  # [B, N]
    can_cx_px = _norm_to_px(canonical[..., 0], img_size)
    can_cy_px = _norm_to_px(canonical[..., 1], img_size)

    hw_0 = 1.0 / grid_size
    sx = boxes_norm[..., 2] / hw_0
    sy = boxes_norm[..., 3] / hw_0
    linear_scale = np.sqrt(np.maximum(sx * sy, 1e-8))
    area_scale = sx * sy
    shift_patches = np.hypot(
        (boxes_norm[..., 0] - canonical[..., 0]) * (grid_size * 0.5),
        (boxes_norm[..., 1] - canonical[..., 1]) * (grid_size * 0.5),
    )

    results = {
        "num_frames": int(b),
        "num_patches": int(n),
        "global_mean_shift_patches": float(shift_patches.mean()),
        "global_mean_linear_scale": float(linear_scale.mean()),
        "global_min_linear_scale": float(linear_scale.min()),
        "global_max_linear_scale": float(linear_scale.max()),
        "global_mean_area_scale": float(area_scale.mean()),
        "global_zoom_in_frac": float((linear_scale < 0.99).mean()),
        "global_zoom_out_frac": float((linear_scale > 1.01).mean()),
        "by_radius_px": {},
    }

    dist_arr = _normalize_distractor_xy(distractor_xy, b)
    if agent_xy is None and dist_arr is None:
        return results

    for r in radii_px:
        agent_fracs, dist_fracs, bg_fracs = [], [], []
        can_agent_fracs, can_dist_fracs = [], []
        agent_scales, dist_scales, bg_scales = [], [], []

        for i in range(b):
            agent_pt = agent_xy[i] if agent_xy is not None else None
            dist_pts = dist_arr[i] if dist_arr is not None else None

            in_agent, in_dist, in_bg, has_agent, has_dist = _disjoint_entity_masks(
                cx_px[i], cy_px[i], agent_pt, dist_pts, float(r)
            )
            can_in_agent, can_in_dist, _, _, _ = _disjoint_entity_masks(
                can_cx_px[i], can_cy_px[i], agent_pt, dist_pts, float(r)
            )
            sc = linear_scale[i]

            if has_agent:
                agent_fracs.append(float(in_agent.mean()))
                can_agent_fracs.append(float(can_in_agent.mean()))
                if in_agent.any():
                    agent_scales.append(float(sc[in_agent].mean()))

            if has_dist:
                dist_fracs.append(float(in_dist.mean()))
                can_dist_fracs.append(float(can_in_dist.mean()))
                if in_dist.any():
                    dist_scales.append(float(sc[in_dist].mean()))

            bg_fracs.append(float(in_bg.mean()))
            if in_bg.any():
                bg_scales.append(float(sc[in_bg].mean()))

        analytic_area_frac = (math.pi * r * r) / float(img_size * img_size)
        mean_agent_frac = float(np.mean(agent_fracs)) if agent_fracs else float("nan")
        mean_dist_frac = float(np.mean(dist_fracs)) if dist_fracs else float("nan")
        mean_bg_frac = float(np.mean(bg_fracs)) if bg_fracs else float("nan")
        can_agent_frac = float(np.mean(can_agent_fracs)) if can_agent_fracs else float("nan")
        can_dist_frac = float(np.mean(can_dist_fracs)) if can_dist_fracs else float("nan")

        ratio = (
            mean_agent_frac / max(mean_dist_frac, 1e-6)
            if np.isfinite(mean_agent_frac) and np.isfinite(mean_dist_frac)
            else float("nan")
        )
        enrichment = (
            mean_agent_frac / max(can_agent_frac, 1e-6)
            if np.isfinite(mean_agent_frac) and np.isfinite(can_agent_frac)
            else float("nan")
        )
        results["by_radius_px"][f"r{int(r)}"] = {
            "radius_px": float(r),
            "canonical_agent_baseline_frac": can_agent_frac,
            "canonical_distractor_baseline_frac": can_dist_frac,
            "analytic_disk_area_frac": float(analytic_area_frac),
            "agent_patch_frac": mean_agent_frac,
            "distractor_patch_frac": mean_dist_frac,
            "bg_patch_frac": mean_bg_frac,
            "agent_mean_scale": float(np.mean(agent_scales)) if agent_scales else float("nan"),
            "distractor_mean_scale": float(np.mean(dist_scales)) if dist_scales else float("nan"),
            "bg_mean_scale": float(np.mean(bg_scales)) if bg_scales else float("nan"),
            "agent_to_distractor_ratio": float(ratio),
            "agent_foveation_enrichment": float(enrichment),
        }

    return results


def _density_heatmap(boxes_norm_frame: np.ndarray, img_size: int, sigma_px: float = 8.0) -> np.ndarray:
    """Isotropic Gaussian KDE heatmap [H, W] of patch centers (Parzen, 1962; Silverman, 1986)."""
    cx = _norm_to_px(boxes_norm_frame[:, 0], img_size)
    cy = _norm_to_px(boxes_norm_frame[:, 1], img_size)
    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma_px * sigma_px)
    heat = np.zeros((img_size, img_size), dtype=np.float32)
    for x0, y0 in zip(cx, cy):
        heat += np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) * inv_2s2)
    if heat.max() > 0:
        heat /= heat.max()
    return heat


def render_comparison_grid(
    frames_rgb: np.ndarray,
    model_boxes: dict[str, np.ndarray],
    out_path: Path,
    grid_size: int | None = None,
    max_frames: int = 4,
) -> None:
    """Save side-by-side grid: rows = frames, cols = [Raw, (Boxes, Density) per model]."""
    n_frames = min(max_frames, frames_rgb.shape[0])
    labels = list(model_boxes.keys())
    n_cols = 1 + 2 * len(labels)
    img_size = frames_rgb.shape[1]
    if grid_size is None:
        first_boxes = model_boxes[labels[0]]
        grid_size = int(round(math.sqrt(first_boxes.shape[1])))
    hw_0 = 1.0 / grid_size
    cmap = plt.get_cmap("coolwarm")

    fig, axes = plt.subplots(
        n_frames,
        n_cols,
        figsize=(3.0 * n_cols, 3.0 * n_frames),
        squeeze=False,
    )

    for row in range(n_frames):
        rgb = frames_rgb[row]
        axes[row, 0].imshow(rgb)
        axes[row, 0].axis("off")
        if row == 0:
            axes[row, 0].set_title("Input Frame", fontsize=10)

        for m_idx, label in enumerate(labels):
            boxes = model_boxes[label][row]
            col_box = 1 + 2 * m_idx
            col_heat = col_box + 1

            # 1) Patch boxes & centers colored by area scale sx*sy
            ax_b = axes[row, col_box]
            ax_b.imshow(rgb)
            cx_px = _norm_to_px(boxes[:, 0], img_size)
            cy_px = _norm_to_px(boxes[:, 1], img_size)
            w_px = boxes[:, 2] * img_size
            h_px = boxes[:, 3] * img_size
            area_scale = (boxes[:, 2] / hw_0) * (boxes[:, 3] / hw_0)
            # Map log2(area_scale) in [-2, 2] -> [0, 1] (blue=zoom-in, red=zoom-out)
            color_vals = np.clip((np.log2(np.maximum(area_scale, 1e-4)) + 2.0) / 4.0, 0.0, 1.0)

            for x0, y0, bw, bh, cv in zip(cx_px, cy_px, w_px, h_px, color_vals):
                col = cmap(float(cv))
                rect = mpatches.Rectangle(
                    (x0 - bw * 0.5, y0 - bh * 0.5),
                    bw,
                    bh,
                    linewidth=0.5,
                    edgecolor=(*col[:3], 0.55),
                    facecolor="none",
                )
                ax_b.add_patch(rect)
            ax_b.scatter(cx_px, cy_px, c=color_vals, cmap="coolwarm", vmin=0.0, vmax=1.0, s=5, alpha=0.85)
            ax_b.set_xlim(-0.5, img_size - 0.5)
            ax_b.set_ylim(img_size - 0.5, -0.5)
            ax_b.axis("off")
            if row == 0:
                ax_b.set_title(f"{label}\nPatches (blue=zoom-in)", fontsize=9)

            # 2) Patch-center spatial density heatmap
            ax_h = axes[row, col_heat]
            heat = _density_heatmap(boxes, img_size=img_size)
            ax_h.imshow(rgb)
            ax_h.imshow(heat, cmap="inferno", alpha=0.55, vmin=0.0, vmax=1.0)
            ax_h.axis("off")
            if row == 0:
                ax_h.set_title(f"{label}\nPatch Density", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _infer_conv_grid_size(jepa1: torch.nn.Module) -> int:
    for sub in jepa1.modules():
        if hasattr(sub, "num_patches") and isinstance(getattr(sub, "num_patches"), int):
            return int(round(math.sqrt(sub.num_patches)))
    return 16


@torch.no_grad()
def extract_boxes_from_model(
    model: torch.nn.Module,
    frames_rgb: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Run Level-1 pixel encoder on RGB uint8 frames [N, H, W, 3] and return patch boxes [N, P, 4]."""
    model = model.to(device).eval()
    jepa1 = model.get_level(1) if hasattr(model, "get_level") else model
    depatch = _find_depatch(jepa1)

    n = frames_rgb.shape[0]
    if depatch is None:
        return _canonical_boxes(n, grid_size=_infer_conv_grid_size(jepa1))

    # Run pixel_encoder directly when available so FusionEncoder (AntMaze) does not need proprio.
    pixel_encoder = getattr(jepa1.encoder, "pixel_encoder", jepa1.encoder)

    boxes_list = []
    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    for start in range(0, n, batch_size):
        chunk = frames_rgb[start : start + batch_size]
        x = torch.from_numpy(chunk).to(device=device, dtype=torch.float32)
        x = x.permute(0, 3, 1, 2).div(255.0)  # [B, 3, H, W]
        x = (x - mean_t) / std_t
        pixel_encoder(x)
        assert depatch.last_patch_boxes is not None
        boxes_list.append(depatch.last_patch_boxes.cpu().numpy())

    return np.concatenate(boxes_list, axis=0)


def _make_synthetic_fourroom_demo(num_frames: int = 4, img_size: int = 224):
    """Generate synthetic FourRoom-like frames with a red agent and blue distractor."""
    rng = np.random.default_rng(42)
    frames = np.full((num_frames, img_size, img_size, 3), 255, dtype=np.uint8)
    agent_xy = np.zeros((num_frames, 2), dtype=np.float32)
    dist_xy = np.zeros((num_frames, 2), dtype=np.float32)

    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    for i in range(num_frames):
        # Black walls + borders
        frames[i, :14, :] = 0
        frames[i, -14:, :] = 0
        frames[i, :, :14] = 0
        frames[i, :, -14:] = 0
        frames[i, 107:117, :] = 0
        frames[i, :, 107:117] = 0
        # Doors
        frames[i, 107:117, 48:64] = 255
        frames[i, 107:117, 160:176] = 255
        frames[i, 48:64, 107:117] = 255
        frames[i, 160:176, 107:117] = 255

        ax, ay = float(rng.uniform(30, 90)), float(rng.uniform(30, 90))
        dx, dy = float(rng.uniform(135, 195)), float(rng.uniform(135, 195))
        agent_xy[i] = [ax, ay]
        dist_xy[i] = [dx, dy]

        img_f = frames[i].astype(np.float32)
        for pos, col in (((dx, dy), FOURROOM_DISTRACTOR0_RGB), ((ax, ay), FOURROOM_AGENT_RGB)):
            alpha = np.exp(-((xx - pos[0]) ** 2 + (yy - pos[1]) ** 2) / (2.0 * 4.5**2))
            img_f = img_f * (1.0 - alpha[..., None]) + col[None, None, :] * alpha[..., None]
        frames[i] = np.clip(img_f, 0, 255).astype(np.uint8)

    # Synthetic boxes: Conv2d (rigid), DePatch no IDM (split), DePatch+IDM (foveated on agent)
    conv_boxes = _canonical_boxes(num_frames, grid_size=16)
    dep_boxes = conv_boxes.copy()
    fovea_boxes = conv_boxes.copy()
    for i in range(num_frames):
        ax_n = 2.0 * (agent_xy[i, 0] + 0.5) / img_size - 1.0
        ay_n = 2.0 * (agent_xy[i, 1] + 0.5) / img_size - 1.0
        dx_n = 2.0 * (dist_xy[i, 0] + 0.5) / img_size - 1.0
        dy_n = 2.0 * (dist_xy[i, 1] + 0.5) / img_size - 1.0

        # Pull nearby patches toward agent in fovea_boxes, and slightly toward both in dep_boxes
        for boxes_arr, targets in ((dep_boxes, [(ax_n, ay_n), (dx_n, dy_n)]), (fovea_boxes, [(ax_n, ay_n)])):
            cx = boxes_arr[i, :, 0]
            cy = boxes_arr[i, :, 1]
            for tx, ty in targets:
                dist = np.hypot(cx - tx, cy - ty)
                pull = np.exp(-dist / 0.25) * 0.55
                cx = cx + pull * (tx - cx)
                cy = cy + pull * (ty - cy)
                scale = np.clip(1.0 - 0.45 * np.exp(-dist / 0.20), 0.5, 2.0)
                boxes_arr[i, :, 2] *= scale
                boxes_arr[i, :, 3] *= scale
            boxes_arr[i, :, 0] = np.clip(cx, -1.0, 1.0)
            boxes_arr[i, :, 1] = np.clip(cy, -1.0, 1.0)

    return frames, agent_xy, dist_xy, {
        "Conv2d": conv_boxes,
        "DePatch (no IDM)": dep_boxes,
        "DePatch + IDM": fovea_boxes,
    }


def _load_hdf5_frames(
    dataset_name: str,
    num_frames: int,
    cache_dir: str | None,
    env_mode: str = "auto",
):
    import h5py
    import stable_worldmodel as swm

    h5_root = Path(cache_dir or swm.data.utils.get_cache_dir())
    h5_path = h5_root / f"{dataset_name}.h5"
    with h5py.File(h5_path, "r") as f:
        available_keys = set(f.keys())

    resolved_mode = _resolve_env_mode(env_mode, dataset_name, available_keys)

    # HDF5Dataset._load_slice_with_levels always requires 'action' alongside 'pixels'.
    keys = ["pixels", "action"]
    distractor_keys: list[str] = []
    if resolved_mode == "fourroom":
        if "xy" in available_keys:
            keys.append("xy")
        distractor_keys = sorted(
            (k for k in available_keys if re.fullmatch(r"distractor\d+_xy", k)),
            key=lambda k: int(re.findall(r"\d+", k)[0]),
        )
        keys.extend(distractor_keys)

    ds = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_load=keys,
        level1={"frameskip": 1, "num_steps": 1},
        cache_dir=cache_dir,
    )

    n = min(num_frames, len(ds))
    indices = np.linspace(0, len(ds) - 1, num=n, dtype=int).tolist()
    frames = []
    agent_xy_list = []
    dist_xy_list = []
    has_gt_xy = False
    has_gt_dist = False

    for idx in indices:
        sample = ds[idx]
        pix = sample["pixels_level1"][0]
        if torch.is_tensor(pix):
            pix = pix.numpy()
        if pix.ndim == 3 and pix.shape[0] == 3:
            pix = np.transpose(pix, (1, 2, 0))
        if pix.dtype != np.uint8:
            pix = np.clip(pix * 255.0 if pix.max() <= 1.0 else pix, 0, 255).astype(np.uint8)
        frames.append(pix)

        if resolved_mode != "fourroom":
            continue

        if "xy_level1" in sample:
            has_gt_xy = True
            xy = sample["xy_level1"][0]
            agent_xy_list.append(np.asarray(xy, dtype=np.float32))
        else:
            c = _detect_color_centroid(pix, FOURROOM_AGENT_RGB)
            agent_xy_list.append(c if c is not None else np.array([np.nan, np.nan], dtype=np.float32))

        if distractor_keys:
            has_gt_dist = True
            pts = [
                np.asarray(sample[f"{dk}_level1"][0], dtype=np.float32)
                for dk in distractor_keys
            ]
            dist_xy_list.append(np.stack(pts, axis=0))
        else:
            c = _detect_color_centroid(pix, FOURROOM_DISTRACTOR0_RGB)
            pt = c if c is not None else np.array([np.nan, np.nan], dtype=np.float32)
            dist_xy_list.append(pt[None, :])

    frames_arr = np.stack(frames, axis=0)
    if resolved_mode != "fourroom":
        return frames_arr, None, None

    agent_arr = np.stack(agent_xy_list, axis=0) if (has_gt_xy or np.isfinite(agent_xy_list).any()) else None
    dist_arr = np.stack(dist_xy_list, axis=0) if (has_gt_dist or np.isfinite(dist_xy_list).any()) else None
    return frames_arr, agent_arr, dist_arr


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize DePatch foveation and concentration scores.")
    parser.add_argument(
        "--ckpts",
        nargs="*",
        default=[],
        help="Checkpoints in label=/path/to/model_object.ckpt format.",
    )
    parser.add_argument("--dataset", type=str, default="fourroom_tp35_d1_val")
    parser.add_argument(
        "--env-mode",
        type=str,
        default="auto",
        choices=("auto", "fourroom", "none"),
        help="Entity concentration mode ('auto' enables FourRoom scoring only on FourRoom datasets).",
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--viz-frames", type=int, default=4)
    parser.add_argument("--radii-px", type=float, nargs="+", default=[14.0, 21.0, 28.0])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--synthetic-demo", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_demo:
        frames, agent_xy, dist_xy, model_boxes = _make_synthetic_fourroom_demo(
            num_frames=max(args.viz_frames, 4)
        )
    else:
        if not args.ckpts:
            raise ValueError("Provide --ckpts label=path ... or pass --synthetic-demo")
        device = _select_device(args.device)
        frames, agent_xy, dist_xy = _load_hdf5_frames(
            args.dataset, args.num_frames, args.cache_dir, env_mode=args.env_mode
        )
        model_boxes = {}
        for spec in args.ckpts:
            if "=" in spec:
                label, ckpt_path = spec.split("=", 1)
            else:
                ckpt_path = spec
                label = Path(ckpt_path).stem
            model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model_boxes[label] = extract_boxes_from_model(model, frames, device=device)

    img_size = frames.shape[1]
    grid_path = out_dir / "foveation_comparison.png"
    render_comparison_grid(
        frames,
        model_boxes,
        out_path=grid_path,
        max_frames=args.viz_frames,
    )

    summary = {}
    for label, boxes in model_boxes.items():
        summary[label] = compute_foveation_concentration(
            boxes,
            img_size=img_size,
            agent_xy=agent_xy,
            distractor_xy=dist_xy,
            radii_px=tuple(args.radii_px),
        )

    metrics_path = out_dir / "foveation_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2))

    print(f"Saved comparison figure to: {grid_path}")
    print(f"Saved concentration metrics to: {metrics_path}")
    first_stats = next(iter(summary.values()))
    if first_stats["by_radius_px"]:
        print("\n=== Foveation Concentration Summary (r=21px) ===")
        for label, stats in summary.items():
            r_key = "r21" if "r21" in stats["by_radius_px"] else next(iter(stats["by_radius_px"]))
            r_stats = stats["by_radius_px"][r_key]
            print(
                f"  {label:18s} | agent_frac={r_stats['agent_patch_frac']:.4f} "
                f"(scale={r_stats['agent_mean_scale']:.3f}) | "
                f"dist_frac={r_stats['distractor_patch_frac']:.4f} "
                f"(scale={r_stats['distractor_mean_scale']:.3f}) | "
                f"bg_frac={r_stats['bg_patch_frac']:.4f} | "
                f"ratio={r_stats['agent_to_distractor_ratio']:.2f}x | "
                f"enrichment={r_stats['agent_foveation_enrichment']:.2f}x"
            )
    else:
        print("\n=== Global DePatch Geometry Summary (non-FourRoom dataset) ===")
        for label, stats in summary.items():
            print(
                f"  {label:18s} | mean_shift={stats['global_mean_shift_patches']:.3f} patches | "
                f"mean_scale={stats['global_mean_linear_scale']:.3f} "
                f"[{stats['global_min_linear_scale']:.3f}, {stats['global_max_linear_scale']:.3f}] | "
                f"area_scale={stats['global_mean_area_scale']:.3f}"
            )


if __name__ == "__main__":
    main()
