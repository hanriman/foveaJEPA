#!/usr/bin/env python3
"""3-in-1 Offline Latent X-Ray for FoveaJEPA / LeWM / H-JEPA checkpoints.

Evaluates frozen Level-1 world models on held-out validation HDF5 episodes with
zero retraining:
  1. Episode-disjoint closed-form Ridge state probing (R^2 and NMSE on pre_proj
     and post_proj embeddings for agent/object/distractor state variables).
  2. Multi-step open-loop rollout error (raw MSE & variance-normalized NMSE over
     horizons h = 1..H using the checkpoint's training action normalizer).
  3. Latent-to-spatial goal-distance correlation (Pearson r & Spearman rho
     between ||z_t - z_goal||_2 and physical goal distance across Delta-t).

References:
    - Alain & Bengio (2017), "Understanding Intermediate Layers Using Linear
      Classifier Probes", ICLR 2017 Workshop (arXiv:1610.01644).
    - Spearman (1904), "The proof and measurement of association between two
      things", American Journal of Psychology 15(1) (rank-order monotonicity).
    - Maes et al. (2026), LeWorldModel (arXiv:2603.19312); Zhang et al. (2026),
      H-JEPA (arXiv:2610.06805).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import warnings
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

HJEPA_DIR = Path(__file__).resolve().parents[1]
if str(HJEPA_DIR) not in sys.path:
    sys.path.insert(0, str(HJEPA_DIR))

from data import NORMALIZER_ARTIFACT_FILENAME, load_normalizer_artifact

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def _select_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Prefer CPU over Apple Silicon MPS in auto mode because DePatch uses
    # F.grid_sample(..., padding_mode="border"), which MPS does not support.
    return torch.device("cpu")


def _parse_ckpt_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed = []
    for spec in specs:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            path = spec
            label = Path(path).stem.replace("_object", "")
        parsed.append((label.strip(), Path(path).expanduser()))
    return parsed


def _normalize_pixels(pixels_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 -> ImageNet-normalized float32 (N, 3, H, W)."""
    x = torch.from_numpy(np.ascontiguousarray(pixels_u8)).to(device=device, dtype=torch.float32)
    if x.ndim == 4 and x.shape[-1] in (1, 3):
        x = x.permute(0, 3, 1, 2)
    x = x.div(255.0)
    mean = IMAGENET_MEAN.to(device=device)
    std = IMAGENET_STD.to(device=device)
    return (x - mean) / std


def _normalize_col(arr: np.ndarray, normalizer: dict | None, col: str) -> np.ndarray:
    if normalizer is None or col not in normalizer.get("stats", {}):
        return arr.astype(np.float32, copy=False)
    stats = normalizer["stats"][col]
    mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(stats["std"], dtype=np.float32).reshape(1, -1)
    out = (arr.astype(np.float32, copy=False) - mean) / np.where(std == 0, 1.0, std)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_state_targets(h5_file: h5py.File, indices: np.ndarray) -> dict[str, np.ndarray]:
    """Extract canonical state targets present in an HDF5 validation split."""
    keys = set(h5_file.keys())
    targets: dict[str, np.ndarray] = {}

    def _read_indexed(col: str) -> np.ndarray:
        # Read full 1D/2D non-pixel column into RAM once (small) and slice cleanly.
        return np.asarray(h5_file[col][:], dtype=np.float32)[indices]

    if "xy" in keys:
        targets["xy"] = _read_indexed("xy")
    if "distractor0_xy" in keys:
        targets["distractor0_xy"] = _read_indexed("distractor0_xy")
    if "min_distractor_dist" in keys:
        arr = _read_indexed("min_distractor_dist")
        targets["min_distractor_dist"] = arr.reshape(len(indices), -1)
    if "state" in keys:
        st = _read_indexed("state")
        if st.shape[-1] >= 7:
            targets["agent_xy"] = st[:, 0:2]
            targets["block_xy"] = st[:, 2:4]
            targets["agent_vel"] = st[:, 5:7]
            if "block_ori" in keys:
                targets["block_ori"] = _read_indexed("block_ori").reshape(len(indices), -1)
            else:
                targets["block_ori"] = st[:, 4:5]
    if "observation" in keys:
        obs = _read_indexed("observation")
        if obs.shape[-1] >= 22:
            targets["effector_pos"] = obs[:, 12:15]
            targets["block_pos"] = obs[:, 19:22]
    return targets


def _load_all_proprio(h5_file: h5py.File, normalizer: dict | None) -> np.ndarray | None:
    """Load and normalize the full proprio column once for fast indexed slicing."""
    keys = set(h5_file.keys())
    if "proprio" in keys:
        raw = np.asarray(h5_file["proprio"][:], dtype=np.float32)
        return _normalize_col(raw, normalizer, "proprio")
    if "qpos" in keys and "qvel" in keys:
        qpos = np.asarray(h5_file["qpos"][:], dtype=np.float32)[:, 2:]
        qvel = np.asarray(h5_file["qvel"][:], dtype=np.float32)
        raw = np.concatenate([qpos, qvel], axis=-1)
        return _normalize_col(raw, normalizer, "proprio")
    return None


def _extract_proprio(h5_file: h5py.File, indices: np.ndarray, normalizer: dict | None) -> np.ndarray | None:
    proprio_all = _load_all_proprio(h5_file, normalizer)
    if proprio_all is None:
        return None
    return proprio_all[indices]


@torch.no_grad()
def _encode_frames(
    jepa,
    pixels_u8: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 128,
    proprio: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run frozen Level-1 encoder on (N, H, W, 3) uint8 frames -> post_proj & pre_proj."""
    jepa.eval()
    uses_proprio = hasattr(jepa.encoder, "pixel_encoder") and hasattr(jepa.encoder, "proprio_encoder")
    post_chunks, pre_chunks, pixel_chunks = [], [], []
    n = len(pixels_u8)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = _normalize_pixels(pixels_u8[start:end], device=device).unsqueeze(1)  # (B, 1, 3, H, W)
        info = {"pixels": x}
        if uses_proprio:
            if proprio is None:
                raise ValueError("FusionEncoder checkpoint requires proprio, but none found in dataset.")
            info["proprio"] = torch.from_numpy(proprio[start:end]).to(device=device, dtype=torch.float32).unsqueeze(1)
        out = jepa.encoder.encode_info(info, key="pixels", allow_cls_token=True)
        post_chunks.append(out["embed"].detach().float().cpu().numpy())
        if out.get("pre_proj") is not None:
            pre_chunks.append(out["pre_proj"].detach().float().cpu().numpy())
        if out.get("pixel_embed") is not None:
            pixel_chunks.append(out["pixel_embed"].detach().float().cpu().numpy())

    res = {"post_proj": np.concatenate(post_chunks, axis=0)}
    if pre_chunks:
        res["pre_proj"] = np.concatenate(pre_chunks, axis=0)
    if pixel_chunks:
        res["pixel_embed"] = np.concatenate(pixel_chunks, axis=0)
    return res


def fit_episode_disjoint_ridge_probe(
    embeddings: np.ndarray,
    targets: np.ndarray,
    episode_ids: np.ndarray,
    *,
    train_frac: float = 0.8,
    seed: int = 42,
    alphas: np.ndarray | None = None,
) -> dict[str, float | int | str]:
    """Fit Ridge with episode-grouped CV on an episode-disjoint split; return R^2 and NMSE."""
    y = np.asarray(targets, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    x = np.asarray(embeddings, dtype=np.float64)
    ep = np.asarray(episode_ids)

    valid = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    x, y, ep = x[valid], y[valid], ep[valid]
    unique_eps = np.unique(ep)
    if len(unique_eps) < 2 or len(x) < 10:
        return {
            "r2": float("nan"),
            "nmse": float("nan"),
            "n_train": 0,
            "n_test": 0,
            "n_train_episodes": 0,
            "n_test_episodes": 0,
            "cv_mode": "none",
        }

    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_eps)
    n_train_eps = max(1, min(len(unique_eps) - 1, int(round(train_frac * len(unique_eps)))))
    n_test_eps = int(len(unique_eps) - n_train_eps)
    if n_test_eps < 10:
        warnings.warn(
            f"Only {n_test_eps} held-out test episodes available (recommended >= 10); "
            "probe R^2/NMSE estimates may have high variance.",
            RuntimeWarning,
            stacklevel=2,
        )

    train_eps = set(perm[:n_train_eps].tolist())
    tr_mask = np.isin(ep, list(train_eps))
    te_mask = ~tr_mask

    x_tr, y_tr, ep_tr = x[tr_mask], y[tr_mask], ep[tr_mask]
    x_te, y_te = x[te_mask], y[te_mask]

    # Standardize features and targets using train-split statistics only
    x_mu = x_tr.mean(axis=0, keepdims=True)
    x_sd = np.where(x_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, x_tr.std(axis=0, keepdims=True))
    y_mu = y_tr.mean(axis=0, keepdims=True)
    y_sd = np.where(y_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, y_tr.std(axis=0, keepdims=True))

    x_tr_n = (x_tr - x_mu) / x_sd
    x_te_n = (x_te - x_mu) / x_sd
    y_tr_n = (y_tr - y_mu) / y_sd
    y_te_n = (y_te - y_mu) / y_sd

    if alphas is None:
        alphas = np.logspace(-2, 4, 13)

    # Select regularization strength with episode-grouped K-fold CV to prevent
    # temporally adjacent training frames from leaking across LOO folds.
    n_splits = min(5, n_train_eps)
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        folds = list(gkf.split(x_tr_n, y_tr_n, groups=ep_tr))
        best_alpha = float(alphas[0])
        best_mse = float("inf")
        for alpha in alphas:
            fold_mses = []
            for fit_idx, val_idx in folds:
                fold_reg = Ridge(alpha=float(alpha))
                fold_reg.fit(x_tr_n[fit_idx], y_tr_n[fit_idx])
                fold_pred = fold_reg.predict(x_tr_n[val_idx])
                if fold_pred.ndim == 1:
                    fold_pred = fold_pred[:, None]
                fold_mses.append(float(np.mean((fold_pred - y_tr_n[val_idx]) ** 2)))
            mean_mse = float(np.mean(fold_mses))
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_alpha = float(alpha)
        cv_mode = f"GroupKFold-{n_splits}"
    else:
        best_alpha = 1.0
        cv_mode = "fixed-alpha-1.0"

    reg = Ridge(alpha=best_alpha)
    reg.fit(x_tr_n, y_tr_n)
    pred_n = reg.predict(x_te_n)
    if pred_n.ndim == 1:
        pred_n = pred_n[:, None]

    mse_per_dim = np.mean((pred_n - y_te_n) ** 2, axis=0)
    var_per_dim = np.var(y_te_n, axis=0)
    non_const = var_per_dim > 1e-8
    if not np.any(non_const):
        return {
            "r2": float("nan"),
            "nmse": float("nan"),
            "alpha": float(best_alpha),
            "n_train": int(len(x_tr)),
            "n_test": int(len(x_te)),
            "n_train_episodes": int(n_train_eps),
            "n_test_episodes": int(n_test_eps),
            "cv_mode": cv_mode,
        }
    nmse = float(np.mean(mse_per_dim[non_const] / var_per_dim[non_const]))
    r2 = float(1.0 - nmse)
    return {
        "r2": r2,
        "nmse": nmse,
        "alpha": float(best_alpha),
        "n_train": int(len(x_tr)),
        "n_test": int(len(x_te)),
        "n_train_episodes": int(n_train_eps),
        "n_test_episodes": int(n_test_eps),
        "cv_mode": cv_mode,
    }


@torch.no_grad()
def evaluate_open_loop_rollout(
    jepa,
    h5_file: h5py.File,
    normalizer: dict | None,
    *,
    frameskip: int = 5,
    history_size: int = 3,
    max_horizon: int = 20,
    num_clips: int = 64,
    batch_size: int = 32,
    device: torch.device,
    seed: int = 42,
) -> dict:
    """Autoregressively unroll jepa.predict open-loop for h=1..H and measure MSE/NMSE."""
    jepa.eval()
    lengths = np.asarray(h5_file["ep_len"][:], dtype=np.int64)
    offsets = np.asarray(h5_file["ep_offset"][:], dtype=np.int64)
    actions_all = np.asarray(h5_file["action"][:], dtype=np.float32)
    actions_norm = _normalize_col(actions_all, normalizer, "action")
    uses_proprio = hasattr(jepa.encoder, "pixel_encoder") and hasattr(jepa.encoder, "proprio_encoder")
    proprio_all = _load_all_proprio(h5_file, normalizer) if uses_proprio else None

    max_ep_len = int(lengths.max())
    horizon = min(int(max_horizon), max(1, (max_ep_len // frameskip) - history_size))
    total_frames = history_size + horizon
    span = total_frames * frameskip

    valid_eps = np.flatnonzero(lengths >= span)
    if len(valid_eps) == 0:
        return {"horizons": [], "mse": [], "nmse": [], "num_clips": 0, "history_size": int(history_size)}

    rng = np.random.default_rng(seed)
    chosen_clips = []
    for _ in range(num_clips):
        ep = int(rng.choice(valid_eps))
        max_start = int(lengths[ep] - span)
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        chosen_clips.append((ep, start))

    dset_pix = h5_file["pixels"]
    sq_err_sum = np.zeros(horizon, dtype=np.float64)
    gt_var_samples = []

    for b_start in range(0, len(chosen_clips), batch_size):
        batch_clips = chosen_clips[b_start : b_start + batch_size]
        bsz = len(batch_clips)

        pix_list, act_list, prop_list = [], [], []
        for ep, st in batch_clips:
            g0 = int(offsets[ep] + st)
            frame_idxs = [g0 + k * frameskip for k in range(total_frames)]
            pix_list.append(np.stack([dset_pix[idx] for idx in frame_idxs], axis=0))
            act_slice = actions_norm[g0 : g0 + span].reshape(total_frames, -1)
            act_list.append(act_slice)
            if uses_proprio:
                if proprio_all is None:
                    raise ValueError("FusionEncoder checkpoint requires proprio, but none found in dataset.")
                prop_list.append(proprio_all[np.asarray(frame_idxs)])

        pix_np = np.stack(pix_list, axis=0)  # (B, T, H, W, 3)
        pix_flat = pix_np.reshape(bsz * total_frames, *pix_np.shape[2:])
        x = _normalize_pixels(pix_flat, device=device).reshape(bsz, total_frames, 3, pix_np.shape[2], pix_np.shape[3])
        info = {"pixels": x}
        if uses_proprio:
            prop_np = np.stack(prop_list, axis=0)
            info["proprio"] = torch.from_numpy(prop_np).to(device=device, dtype=torch.float32)

        enc_out = jepa.encoder.encode_info(info, key="pixels", allow_cls_token=True)
        z_gt = enc_out["embed"].reshape(bsz, total_frames, -1).float()
        gt_var_samples.append(z_gt.detach().cpu().numpy().reshape(-1, z_gt.size(-1)))

        act_t = torch.from_numpy(np.stack(act_list, axis=0)).to(device=device, dtype=torch.float32)
        act_emb = jepa.action_embed(act_t)

        rollout = z_gt[:, :history_size]
        for step in range(horizon):
            pred_step = jepa.predict(
                rollout[:, -history_size:],
                act_emb[:, step : step + history_size],
            )[:, -1:]
            rollout = torch.cat([rollout, pred_step], dim=1)

        preds = rollout[:, history_size:]  # (B, H, D)
        targets = z_gt[:, history_size : history_size + horizon]  # (B, H, D)
        step_mse = ((preds - targets) ** 2).mean(dim=(0, 2)).detach().cpu().numpy()  # (H,)
        sq_err_sum += step_mse * bsz

    mse_curve = (sq_err_sum / len(chosen_clips)).tolist()
    gt_all = np.concatenate(gt_var_samples, axis=0)
    latent_var = float(np.mean(np.var(gt_all, axis=0)))
    nmse_curve = [float(m / max(latent_var, 1e-8)) for m in mse_curve]
    return {
        "horizons": list(range(1, horizon + 1)),
        "mse": [float(m) for m in mse_curve],
        "nmse": nmse_curve,
        "latent_mean_dim_var": latent_var,
        "num_clips": len(chosen_clips),
        "history_size": int(history_size),
    }


def compute_goal_distance_correlations(
    embeddings: np.ndarray,
    positions: dict[str, np.ndarray],
    episode_ids: np.ndarray,
    step_ids: np.ndarray,
    *,
    deltas: tuple[int, ...] = (5, 15, 30, 50, 75),
    max_pairs_per_delta: int = 1500,
    seed: int = 42,
) -> dict[str, dict]:
    """Compute Pearson r & Spearman rho between ||z_t - z_{t+dt}||_2 and ||pos_t - pos_{t+dt}||_2."""
    # Map (ep, step) -> row index in embeddings
    lookup: dict[tuple[int, int], int] = {
        (int(ep), int(st)): idx for idx, (ep, st) in enumerate(zip(episode_ids, step_ids))
    }
    rng = np.random.default_rng(seed)
    results: dict[str, dict] = {}

    for pos_name, pos_arr in positions.items():
        pos_arr = np.asarray(pos_arr, dtype=np.float64)
        by_delta: dict[str, dict] = {}
        pooled_lat, pooled_phys = [], []

        for dt in deltas:
            pairs = []
            for (ep, st), i1 in lookup.items():
                i2 = lookup.get((ep, st + dt))
                if i2 is not None:
                    pairs.append((i1, i2))
            if len(pairs) < 10:
                continue
            if len(pairs) > max_pairs_per_delta:
                sel = rng.choice(len(pairs), size=max_pairs_per_delta, replace=False)
                pairs = [pairs[k] for k in sel]

            i1s = np.array([p[0] for p in pairs], dtype=np.int64)
            i2s = np.array([p[1] for p in pairs], dtype=np.int64)
            p1, p2 = pos_arr[i1s], pos_arr[i2s]
            valid = np.isfinite(p1).all(axis=1) & np.isfinite(p2).all(axis=1)
            if int(valid.sum()) < 10:
                continue
            i1s, i2s = i1s[valid], i2s[valid]
            d_lat = np.linalg.norm(embeddings[i1s] - embeddings[i2s], axis=1)
            d_phys = np.linalg.norm(pos_arr[i1s] - pos_arr[i2s], axis=1)
            if np.std(d_lat) < 1e-8 or np.std(d_phys) < 1e-8:
                continue

            pr = float(pearsonr(d_lat, d_phys).statistic)
            sr = float(spearmanr(d_lat, d_phys).statistic)
            by_delta[f"dt{dt}"] = {"pearson_r": pr, "spearman_rho": sr, "n_pairs": int(len(d_lat))}
            pooled_lat.append(d_lat)
            pooled_phys.append(d_phys)

        pooled = {}
        if pooled_lat:
            all_lat = np.concatenate(pooled_lat)
            all_phys = np.concatenate(pooled_phys)
            pooled = {
                "pearson_r": float(pearsonr(all_lat, all_phys).statistic),
                "spearman_rho": float(spearmanr(all_lat, all_phys).statistic),
                "n_pairs": int(len(all_lat)),
            }
        results[pos_name] = {"by_delta": by_delta, "pooled": pooled}
    return results


def _sample_episode_grids(
    h5_file: h5py.File,
    *,
    num_frames: int,
    step_stride: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample strided whole-episode grids so both Ridge probing and delta-t pairs share one encode pass."""
    lengths = np.asarray(h5_file["ep_len"][:], dtype=np.int64)
    offsets = np.asarray(h5_file["ep_offset"][:], dtype=np.int64)
    rng = np.random.default_rng(seed)
    ep_order = rng.permutation(len(lengths))

    global_idxs, ep_ids, step_ids = [], [], []
    for ep in ep_order:
        ep_len = int(lengths[ep])
        off = int(offsets[ep])
        steps = np.arange(0, ep_len, step_stride, dtype=np.int64)
        global_idxs.append(off + steps)
        ep_ids.append(np.full(len(steps), int(ep), dtype=np.int64))
        step_ids.append(steps)
        if sum(len(x) for x in global_idxs) >= num_frames:
            break

    return (
        np.concatenate(global_idxs),
        np.concatenate(ep_ids),
        np.concatenate(step_ids),
    )


def _plot_xray(all_metrics: dict, out_path: Path) -> None:
    labels = list(all_metrics.keys())
    if not labels:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # Panel 1: Ridge State Probing R^2 (post_proj)
    ax = axes[0]
    first_probes = all_metrics[labels[0]].get("ridge_probes", {}).get("post_proj", {})
    target_names = list(first_probes.keys())
    if target_names:
        xs = np.arange(len(target_names))
        width = 0.8 / max(1, len(labels))
        for i, lbl in enumerate(labels):
            vals = [
                all_metrics[lbl]["ridge_probes"]["post_proj"].get(t, {}).get("r2", float("nan"))
                for t in target_names
            ]
            ax.bar(xs + (i - (len(labels) - 1) / 2.0) * width, vals, width=width, label=lbl)
        ax.set_xticks(xs)
        ax.set_xticklabels(target_names, rotation=20, ha="right")
        ax.set_ylabel("Held-out Episode R²")
        ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.05)
        ax.legend(fontsize=8)
    ax.set_title("1. Frozen-Encoder Ridge Probing (post_proj)")
    ax.grid(alpha=0.3, axis="y")

    # Panel 2: Multi-Step Open-Loop Rollout NMSE vs Horizon
    ax = axes[1]
    for lbl in labels:
        ro = all_metrics[lbl].get("rollout", {})
        if ro.get("horizons"):
            ax.plot(ro["horizons"], ro["nmse"], marker="o", markersize=3, label=lbl)
        ro_hs1 = all_metrics[lbl].get("rollout_plan_hs1", {})
        if ro_hs1.get("horizons") and ro_hs1.get("history_size") != ro.get("history_size"):
            ax.plot(
                ro_hs1["horizons"],
                ro_hs1["nmse"],
                linestyle="--",
                marker="x",
                markersize=3,
                alpha=0.8,
                label=f"{lbl} (HS=1)",
            )
    ax.set_xlabel("Open-Loop Horizon (steps × frameskip)")
    ax.set_ylabel("Variance-Normalized Rollout MSE (NMSE)")
    ax.set_title("2. Multi-Step Open-Loop Rollout Error")
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend(fontsize=8)

    # Panel 3: Latent-to-Spatial Goal-Distance Spearman rho
    ax = axes[2]
    for lbl in labels:
        gd = all_metrics[lbl].get("goal_distance", {})
        # Plot primary controllable target (xy on FourRoom/AntMaze, block_xy on Push-T, block_pos on Cube)
        primary_keys = [
            k for k in ("block_xy", "block_pos", "xy", "agent_xy", "effector_pos", "distractor0_xy")
            if k in gd
        ]
        for pk in primary_keys[:2]:
            by_dt = gd[pk].get("by_delta", {})
            dts = sorted(int(k[2:]) for k in by_dt)
            rhos = [by_dt[f"dt{dt}"]["spearman_rho"] for dt in dts]
            ls = "--" if pk == "distractor0_xy" else "-"
            if dts:
                ax.plot(dts, rhos, linestyle=ls, marker="s", markersize=3.5, label=f"{lbl} ({pk})")
    ax.set_xlabel("Goal Offset Δt (raw env steps)")
    ax.set_ylabel("Spearman ρ (||z_t - z_g|| vs ||pos_t - pos_g||)")
    ax.set_title("3. Goal-Distance Monotonicity")
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="3-in-1 Offline Latent X-Ray for FoveaJEPA checkpoints.")
    parser.add_argument("--ckpts", nargs="+", required=True, help="Checkpoint specs: label=/path/to/model_object.ckpt")
    parser.add_argument("--dataset", required=True, help="Validation HDF5 name (without .h5)")
    parser.add_argument("--cache-dir", required=True, help="Directory containing <dataset>.h5")
    parser.add_argument("--out-dir", required=True, help="Output directory for probing_metrics.json and latent_xray.png")
    parser.add_argument("--num-frames", type=int, default=3000, help="Target validation frames for probing & distance pairs")
    parser.add_argument("--num-rollouts", type=int, default=64, help="Number of validation clips for open-loop rollout")
    parser.add_argument("--max-horizon", type=int, default=20, help="Max open-loop rollout horizon (in Level-1 steps)")
    parser.add_argument("--frameskip", type=int, default=5, help="Level-1 frameskip (default 5)")
    parser.add_argument("--history-size", type=int, default=3, help="Level-1 predictor history size (default 3)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = _select_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_path = Path(args.cache_dir) / f"{args.dataset}.h5"
    if not h5_path.is_file():
        raise FileNotFoundError(f"Validation HDF5 not found: {h5_path}")

    ckpt_specs = _parse_ckpt_specs(args.ckpts)
    print(f"Running 3-in-1 latent x-ray on {h5_path} (device={device}, models={[l for l, _ in ckpt_specs]})")

    with h5py.File(h5_path, "r") as h5f:
        g_idxs, ep_ids, step_ids = _sample_episode_grids(
            h5f, num_frames=args.num_frames, step_stride=args.frameskip, seed=args.seed
        )
        print(f"Sampled {len(g_idxs)} strided frames across {len(np.unique(ep_ids))} val episodes.")
        dset_pix = h5f["pixels"]
        pixels_u8 = np.stack([dset_pix[int(i)] for i in g_idxs], axis=0)
        targets = _extract_state_targets(h5f, g_idxs)

        all_metrics: dict[str, dict] = {}
        for label, ckpt_path in ckpt_specs:
            print(f"\n--- Evaluating {label}: {ckpt_path} ---")
            model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            jepa = model.get_level(1) if hasattr(model, "get_level") else model
            jepa = jepa.to(device).eval()

            norm_path = ckpt_path.parent / NORMALIZER_ARTIFACT_FILENAME
            normalizer = load_normalizer_artifact(norm_path) if norm_path.is_file() else None
            proprio = _extract_proprio(h5f, g_idxs, normalizer)

            embs = _encode_frames(
                jepa, pixels_u8, device=device, batch_size=args.batch_size, proprio=proprio
            )

            ridge_results: dict[str, dict] = {}
            for emb_key, emb_arr in embs.items():
                ridge_results[emb_key] = {}
                for t_name, t_arr in targets.items():
                    ridge_results[emb_key][t_name] = fit_episode_disjoint_ridge_probe(
                        emb_arr, t_arr, ep_ids, seed=args.seed
                    )

            rollout_res = evaluate_open_loop_rollout(
                jepa,
                h5f,
                normalizer,
                frameskip=args.frameskip,
                history_size=args.history_size,
                max_horizon=args.max_horizon,
                num_clips=args.num_rollouts,
                batch_size=min(32, args.batch_size),
                device=device,
                seed=args.seed,
            )
            if args.history_size == 1:
                rollout_plan_hs1 = rollout_res
            else:
                rollout_plan_hs1 = evaluate_open_loop_rollout(
                    jepa,
                    h5f,
                    normalizer,
                    frameskip=args.frameskip,
                    history_size=1,
                    max_horizon=args.max_horizon,
                    num_clips=args.num_rollouts,
                    batch_size=min(32, args.batch_size),
                    device=device,
                    seed=args.seed,
                )

            pos_targets = {
                k: v for k, v in targets.items()
                if k in ("xy", "distractor0_xy", "agent_xy", "block_xy", "block_pos", "effector_pos")
            }
            goal_dist_res = compute_goal_distance_correlations(
                embs["post_proj"],
                pos_targets,
                ep_ids,
                step_ids,
                seed=args.seed,
            )

            all_metrics[label] = {
                "checkpoint": str(ckpt_path),
                "num_frames": int(len(g_idxs)),
                "num_episodes": int(len(np.unique(ep_ids))),
                "ridge_probes": ridge_results,
                "rollout": rollout_res,
                "rollout_plan_hs1": rollout_plan_hs1,
                "goal_distance": goal_dist_res,
            }

            # Print concise summary
            p_str = ", ".join(
                f"{k}: R²={v['r2']:.3f}" for k, v in ridge_results["post_proj"].items()
            )
            print(f"  Ridge (post_proj): {p_str}")
            if "pre_proj" in ridge_results:
                pre_str = ", ".join(
                    f"{k}: R²={v['r2']:.3f}" for k, v in ridge_results["pre_proj"].items()
                )
                print(f"  Ridge (pre_proj) : {pre_str}")
            if rollout_res["nmse"]:
                h_list = rollout_res["horizons"]
                nmse = rollout_res["nmse"]
                picks = [h for h in (1, 5, 10, 15, 20) if h <= len(nmse)]
                r_str = ", ".join(f"H{h}={nmse[h - 1]:.3f}" for h in picks)
                print(f"  Rollout NMSE     : {r_str}")
            if args.history_size != 1 and rollout_plan_hs1.get("nmse"):
                nmse_hs1 = rollout_plan_hs1["nmse"]
                picks_hs1 = [h for h in (1, 5, 10, 15, 20) if h <= len(nmse_hs1)]
                r_hs1_str = ", ".join(f"H{h}={nmse_hs1[h - 1]:.3f}" for h in picks_hs1)
                print(f"  Rollout HS=1 NMSE: {r_hs1_str}")
            gd_str = ", ".join(
                f"{k}: rho={v['pooled'].get('spearman_rho', float('nan')):.3f}"
                for k, v in goal_dist_res.items()
                if v.get("pooled")
            )
            print(f"  Goal-Dist pooled : {gd_str}")

            del model, jepa
            if device.type == "cuda":
                torch.cuda.empty_cache()

    metrics_path = out_dir / "probing_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2) + "\n")
    plot_path = out_dir / "latent_xray.png"
    _plot_xray(all_metrics, plot_path)
    print(f"\nSaved: {metrics_path}")
    print(f"Saved: {plot_path}")


if __name__ == "__main__":
    main()
