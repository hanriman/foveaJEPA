# FoveaJEPA Codebase & Experimental Validity Audit Report

**Scope:** Static and runtime audit of `h_jepa/`, `stable_worldmodel/`, `notebooks/kaggle/`, and saved Kaggle `DePatch v1` Seed-42 artifacts under `outputs/kaggle/{pusht,fourroom}/`.  
**Goal:** Identify implementation bugs and experimental confounds capable of invalidating FoveaJEPA comparisons (`conv`, `conv_idm`, `depatch`, `depatch_idm`), fix all high/medium-severity defects in code and notebooks, and establish a clean re-run protocol for `DePatch v2`.

---

## Executive Summary

1. **Why Push-T baselines scored 0–4% while FourRoom reached 46%:** Every `pusht_*` v1 run trained on the 5k-episode HuggingFace dataset (`41,299` steps in 10 epochs for L1; `31,895` steps in 9 epochs for L2 vs. `74,429` steps in 10 epochs on FourRoom) **and** ran `2`-GPU DDP without `trainer.sync_batchnorm=true` on projectors containing `nn.BatchNorm1d`. Per-GPU batch-norm statistics induced severe train/eval mismatch (`validate/sigreg_loss_level1_epoch = 7.278` vs. `fit = 2.021` on `pusht_lewm_conv`, and validation `pred_loss1` spiking to `508.68` / `527.78` on `fourroom_lewm_conv`), invalidating `DePatch` vs. `Conv2d` comparisons on Push-T (`0%` vs. `30%`).
2. **Offline X-ray probing (`probe_latents.py`) had CV leakage, tiny test splits, and a planner horizon mismatch:** `fit_episode_disjoint_ridge_probe` used leave-one-out `RidgeCV` on temporally correlated `step_stride=5` frames, Push-T X-ray sampled only `21` episodes total (`93` test frames across ~4 test episodes, yielding `R² = -0.328` to `-0.880`), and rollout error used `history_size=3` whereas `JEPA.rollout` and `eval.py` plan with `history_size=1`.
3. **`DePatch v1` learned near-zero spatial foveation (`0%` zoom-in):** Across both Push-T and FourRoom `depatch_idm` checkpoints, `mean_abs_shift` stayed below `0.041` patches and `min_scale > 1.00` (`0%` zoom-in; FourRoom `r21` enrichment `1.013x`). Because `DeformablePatchEmbed` still uses bilinear `grid_sample` with global scale `> 1.0` (~`1.10–1.17x` overlapping patches), any performance difference over `Conv2d` cannot be attributed to spatial foveation without a trained static-overlap control (`depatch_fixed_scale`).
4. **Three concrete implementation bugs fixed:**
   - `GradClipModule.clip_gradients` skipped `GradScaler.unscale_()` under `16-mixed` AMP (`grad_clip_per_level=true`), and `DePatchGradNormCallback` logged unguarded non-finite norms during FP16 overflow steps.
   - `GradientSolver` (`action_manifold_proj='layernorm'`) failed to project L2 initial action candidates before Step 0, flipped sign on negative weights `< 1e-6`, and `LevelCostModel.get_action_manifold_norm()` missed `SequenceMLPEncoder.net.final_norm`.

---

## 1. Experimental Validity Findings

### 1.1 Push-T 5k Under-Training & Multi-GPU `BatchNorm1d` Validation Mismatch (Critical)

- **Observation in saved logs (`outputs/kaggle/pusht/`, `outputs/kaggle/fourroom/`):**
  - `MLP` in [h_jepa/models/module.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/models/module.py) uses `nn.BatchNorm1d` inside projectors, and the Kaggle notebooks ran on `T4 x2` DDP (`GLOBAL_BATCH_SIZE=128`, `64`/GPU) **without** `+trainer.sync_batchnorm=true`.
  - On `fourroom_lewm_conv` (10 epochs, `74,429` steps), `validate/pred_loss_level1_epoch` spiked to `508.68` (epoch 0) and `527.78` (epoch 1) with `VAL dim_std = 23.68` / `24.35`, only settling at epochs 8–9 (`0.191 -> 0.092`, `VAL std = 1.008`, `val_sig1 = 1.620`) to reach `46.0%`.
  - On `pusht-5k` (~1/4 of full Push-T):
    - `pusht_lewm_conv` (10 epochs, `41,299` steps): `validate/pred_loss_level1_epoch` started at `0.0765` (Step-0 sanity), spiked to `5.398` (epoch 0) and `10.463` (epoch 3), ending at `0.0770` with `validate/sigreg_loss_level1_epoch = 7.278` (vs. `fit = 2.021`), `validate/dim_std_loss_level1_epoch = 0.830` (vs. `fit = 0.985`), `validate/erank/pre_proj_level1_epoch = 3.699`, and `0.0%` planning success.
    - `pusht_hjepa_l2_conv` (9 epochs, `31,895` steps): `val_pred1` `60.4 -> 62.7 -> 0.092`, `val_sig1 = 8.722`, `val_pred2` rising `0.054 -> 0.171`, scoring `0.0%`.
    - `pusht_lewm_depatch_idm_concat_lam1` (10 epochs, `41,299` steps): `val_pred1 = 0.0298`, `val_sig1 = 3.341`, `val_std = 0.983`, scoring `30.0%` (still below the paper `LeWM` baseline `40.0 ± 2.3%`).
- **Why this threatens validity:** Without `sync_batchnorm=true`, running `BatchNorm1d` statistics drift per rank and lag behind fast representation changes on shorter datasets (`pusht-5k`), collapsing `Conv2d` baselines to `0–4%` so relative gains of `depatch_idm` (`30%`) reflect broken baseline normalization rather than clean algorithmic superiority.
- **Fix applied:** Added `SYNC_BATCHNORM = True` (defaulting to `+trainer.sync_batchnorm=true` on multi-GPU runs) across all 8 [notebooks/kaggle/*.ipynb](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/notebooks/kaggle/README.md) and [h_jepa/scripts/run_foveajepa_matrix.sh](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/scripts/run_foveajepa_matrix.sh), and documented `pusht-5k` step-budget parity (~`20–25` epochs vs. `10`/`9`) in both Push-T notebooks.

### 1.2 Offline Probing (`probe_latents.py`) LOO-CV Leakage, Small-Sample Variance, and Horizon Mismatch (High)

- **Observation in [h_jepa/scripts/probe_latents.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/scripts/probe_latents.py) and `probing_metrics.json`:**
  - `fit_episode_disjoint_ridge_probe` split train/test by episode, then ran `sklearn.linear_model.RidgeCV` (default leave-one-out CV) inside the training split. Adjacent `step_stride=5` frames from the same trajectory share near-identical targets and embeddings, causing LOO-CV to select under-regularized `alpha` (`0.1–3.16`), which overfit high-frequency trajectory nuances and failed on held-out episodes (`block_ori R² = -0.328` for `L1_conv`, `-0.608` for `L1_conv_idm`, `-0.880` for `L2_conv` on Push-T; `min_distractor_dist R² = -0.569` on FourRoom).
  - Push-T probing used `num_frames=512` across `num_episodes=21`, leaving `n_train=419` and only `n_test=93` frames (~`4` held-out test episodes), inflating test-`R²` variance.
  - `probe_latents.py` defaulted rollout evaluation to `history_size=3`, whereas `JEPA.rollout` ([h_jepa/models/jepa.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/models/jepa.py)) and [h_jepa/eval.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/eval.py) plan with `world.history_size=1`.
- **Fix applied:**
  - Replaced `RidgeCV` with episode-grouped `GroupKFold(n_splits=min(5, n_train_eps))` over candidate `alphas`, returning `n_train_episodes`, `n_test_episodes`, and `cv_mode` alongside `r2`/`nmse`.
  - Added a `RuntimeWarning` whenever `n_test_episodes < 10`.
  - Added `rollout_plan_hs1` (`history_size=1`) to `all_metrics` and plotted it alongside the configured rollout in Panel 2 of the latent X-ray plot.

### 1.3 Absence of Foveation in `DePatch v1` & Missing Static-Overlap Control (High)

- **Observation in saved `foveation_metrics.json`:**
  - FourRoom `depatch_idm`: `global_mean_shift_patches = 0.0287`, `global_mean_linear_scale = 1.099`, `global_min_linear_scale = 1.029` (`0%` zoom-in), `r21 agent_foveation_enrichment = 1.013x` (`agent_mean_scale = 1.200`).
  - Push-T `depatch_idm`: `mean_shift = 0.040`, `mean_scale = 1.174`, `min_scale = 1.002` (`0%` zoom-in).
- **Why this threatens validity:** `DePatch v1` exhibited no spatial selectivity (`0%` zoom-in, ~`0.03–0.04` patch shift), while operating as a dense bilinear resampler with ~`10–17%` uniform patch overlap (`scale > 1.0`). Without comparing `DePatch v2` against a static-overlap control (`fixed_scale` matching the empirical mean scale), adaptive foveation gains cannot be separated from multi-pixel smoothing / overlap inductive bias.
- **Fix applied:**
  - Added `fixed_scale` (`depatch_fixed_scale`) to `DeformablePatchEmbed` ([h_jepa/models/depatch.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/models/depatch.py)), `create_hf_vit` ([h_jepa/models/encoders/hf_vit.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/models/encoders/hf_vit.py)), all four base YAMLs (`h_jepa/config/train/base/{pusht,fourroom,ant,cube}.yaml`), all 8 Kaggle notebooks (`DEPATCH_FIXED_SCALE`), and `run_foveajepa_matrix.sh`.
  - When `fixed_scale` is set, `offset_net` parameters are frozen (`requires_grad_(False)`), `offset_net` forward and regularizers (`_last_reg_loss`, `_last_scale_balance_loss`) are skipped, and every patch is sampled at zero shift and uniform scale `fixed_scale` (backwards-compatible with v1 checkpoints via `getattr`).

### 1.4 Legacy Pre-`ed7e02b` Kaggle Artifacts vs. Current `SIGReg` STE

- **Observation:** Saved Kaggle `train.log` files emitted PyTorch `c10d::allreduce_` autograd fallback warnings and unused `mask_token` warnings, confirming they were produced prior to commit `ed7e02b` (which fixed `mask_token` unused-parameter handling and implemented coalesced STE `all_reduce` in [h_jepa/loss.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/loss.py)). Current `main` already includes coalesced STE `all_reduce` and removes unused `mask_token`.

---

## 2. Code & Config Bugs Fixed

### 2.1 FP16 `GradScaler` Unscaling Bypass & Non-Finite Grad Log ([h_jepa/main_hjepa.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/main_hjepa.py))

- **Bug 1:** When `grad_clip_per_level=true`, `GradClipModule.clip_gradients` bypassed `super().clip_gradients(...)` and called `clip_grad_norm_per_level(optimizer, float(gradient_clip_val))` directly without `scaler.unscale_(optimizer)` or a `gradient_clip_val is None` check. Under `16-mixed` AMP on Kaggle T4 GPUs, per-level clipping clipped scaled FP16 gradients (e.g., `65536x` too small effective `max_norm`) and crashed if `gradient_clip_val` was `None`.
- **Bug 2:** `DePatchGradNormCallback.on_before_optimizer_step` logged `train/depatch/offset_grad_norm` unconditionally, emitting `inf`/`nan` scalars on normal `16-mixed` AMP overflow steps before `GradScaler` skipped the step.
- **Fix:** Unscale optimizer gradients via `GradScaler.unscale_(optimizer)` (with idempotent double-call guard) and guard `gradient_clip_val is None or <= 0` in `GradClipModule.clip_gradients`; skip logging when `not torch.isfinite(grad_norm)` in `DePatchGradNormCallback`.

### 2.2 `GradientSolver` LayerNorm Manifold Retraction & `SequenceMLPEncoder` Hook ([stable_worldmodel/solver/gd.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/stable_worldmodel/solver/gd.py), [h_jepa/hierarchical_solver.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/hierarchical_solver.py))

- **Bug 1 (Step-0 off-manifold initial guess):** When `action_manifold_proj='layernorm'` (`level > 1`), `GradientSolver.solve` initialized `batch_init` with Gaussian noise and evaluated Step 0 cost *before* projecting onto the LayerNorm manifold, feeding out-of-distribution norms into the L2 predictor on the first gradient evaluation.
- **Bug 2 (Negative near-zero affine weight sign flip):** Inverting `manifold_norm.weight` clamped `w.abs() < 1e-6` to `+1e-6`, silently flipping the sign of negative near-zero weights.
- **Bug 3 (`SequenceMLPEncoder` attribute mismatch):** `LevelCostModel.get_action_manifold_norm()` only inspected `action_encoder.final_ln` (`SequenceEncoder`), returning `None` when `action_encoder` is a `SequenceMLPEncoder` whose trailing norm lives at `action_encoder.net.final_norm`.
- **Fix:** Extracted `_project_layernorm_manifold` with sign-preserving `w_safe` clamp, applied retraction to `batch_init` before Step 0 as well as post-step when `use_ln_proj` is enabled, and updated `LevelCostModel.get_action_manifold_norm()` to check both `.final_ln` and `.net.final_norm`.

### 2.3 Notebook Hardcoding & Matrix Script Drift (`notebooks/kaggle/*.ipynb`, [h_jepa/scripts/run_foveajepa_matrix.sh](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/scripts/run_foveajepa_matrix.sh))

- **Bug:** All 8 Kaggle notebooks hardcoded `DEPATCH_OFFSET_LR_MULT = 1.0` and `DEPATCH_SCALE_BALANCE_WEIGHT = 0.01`, overriding version-aware auto-defaults (`0.25` / `0.0` when switching `DEPATCH_VERSION = "v1"` for head-to-head ablations). L2 notebooks lacked an `ACTION_MANIFOLD_PROJ` knob, and `run_foveajepa_matrix.sh` still defaulted to `DePatch v1` flags and names.
- **Fix:** Switched `DEPATCH_OFFSET_LR_MULT` and `DEPATCH_SCALE_BALANCE_WEIGHT` to `None` (passed only when explicitly overridden), added `DEPATCH_FIXED_SCALE = None` (`_fs...` run tag) and `SYNC_BATCHNORM = True`, added `ACTION_MANIFOLD_PROJ = None` to the 4 `*_hjepa_l2.ipynb` notebooks, added step-parity comments to the 2 Push-T notebooks, and updated `run_foveajepa_matrix.sh` for `v2` parity (`IDM_ACTION_AGG`, `PREDICTOR_ACTION_NOISE_STD`, `DEPATCH_VERSION=v2`, optional `DEPATCH_FIXED_SCALE`, `SYNC_BATCHNORM`).

### 2.4 IDM Target Variance Telemetry ([h_jepa/hjepa_utils.py](file:///Users/hanriman/Documents/github/prod/ai/wm/foveaJEPA/h_jepa/hjepa_utils.py))

- **Addition:** Logged `{stage}/idm/target_std_level{N}` in training/validation telemetry so low-variance or constant-action regressions (`idm_action_agg='mean'` vs. `'stack'`) are directly visible in metrics without requiring `eval.py`.

---

## 3. Verified Sound (No Action Needed)

- **Temporal causality & target leakage:** Encoder and target branches in `JEPA` / `HJEPA` maintain strict temporal ordering; predictor action conditioning shifts align with `t -> t+1` transitions.
- **Action normalization & planning coordinate frames:** `Normalizer` stats in `h_jepa/data.py` and dataset action bounds propagate consistently into `eval.py` / `planning_eval.py` without train/eval scale inversions.
- **L2 subgoal scheduling & hierarchical solver routing:** `HierarchicalSolver` horizon indexing, receding-horizon action-block steps, and goal-space projection dimensions match `HJEPA.encode_hierarchical`.
- **Optimizer param-group separation & per-level clipping logic:** `build_hjepa_param_groups` correctly isolates `level1_depatch_offset` (filtering `requires_grad`), and `clip_grad_norm_per_level` groups `level1` + `level1_depatch_offset` into one shared L1 norm budget.

---

## 4. Recommended `DePatch v2` Re-Run Protocol

1. **Multi-GPU Normalization:** Keep `SYNC_BATCHNORM = True` whenever running `NUM_DEVICES > 1` so `BatchNorm1d` projectors stay calibrated between training and validation/eval.
2. **Step-Budget Parity on `pusht-5k`:** Increase `MAX_EPOCHS` to `20–25` on `pusht-5k` (matching ~`80k–100k` optimization steps on full Push-T / FourRoom) before drawing conclusions across `conv`, `conv_idm`, `depatch_v2`, and `depatch_idm_v2`.
3. **Static-Overlap Attribution Control:** Run an ablation with `ARM="depatch_idm"`, `DEPATCH_VERSION="v2"`, and `DEPATCH_FIXED_SCALE=1.2` (matching empirical scale) to isolate adaptive spatial foveation from uniform patch overlap.
4. **Probing Sample Size & Planner Consistency:** Run `probe_latents.py` with enough held-out episodes (`n_test_episodes >= 10`, e.g., larger validation subset) and check both `rollout` and `rollout_plan_hs1` (`history_size=1`).
