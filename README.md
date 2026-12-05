# FoveaJEPA: Deformable Patch Embedding (`DePatch`) + Controllability-Guided LeWM / H-JEPA

**FoveaJEPA** adds a drop-in **Deformable Patch Embedding (`DePatch`)** stem to the Level-1 ViT observation encoder of [H-JEPA](https://github.com/kevinghst/H-JEPA) / [LeWorldModel (LeWM)](https://arxiv.org/abs/2603.19312), paired with H-JEPA's existing **Inverse Dynamics Modeling (IDM)** head enabled at Level 1 on simulated benchmarks.

The dynamics predictor, SIGReg, upper-level encoders (`l >= 2`), and test-time planners are kept untouched so every experiment cleanly isolates spatial foveation and controllability guidance:

| Stage | Arm | Levels | Purpose |
| :--- | :--- | :--- | :--- |
| **1. Baseline** | `conv`, `lambda_idm_l1=0` | `L=1` | Native LeWM baseline |
| **2. Pure DePatch** | `depatch`, `lambda_idm_l1=0` | `L=1` | Tests whether deformable patches drift/zoom out or split onto distractors |
| **3. DePatch + IDM** | `depatch`, `lambda_idm_l1 ∈ {1, 10, 100}` | `L=1` | Controllability-guided foveal patching |
| **4. Matched Control** | `conv`, best `lambda_idm_l1` | `L=1` | Separates raw IDM gain from `DePatch + IDM` spatial foveation gain |
| **5. Full H-JEPA** | `conv`, `conv + idm`, `depatch + idm` (`idm_levels=[1]`, best `lambda_idm_l1`) | `L=2` | Tests whether Level-1 foveation compounds with hierarchical planning against matched `L=2` controls |

---

## Key Components

- **`DeformablePatchEmbed` (`DePatch v1` & `v2`)** ([h_jepa/models/depatch.py](h_jepa/models/depatch.py))
  - Fixed-token-count (`16×16 = 256` tokens) drop-in replacement for HuggingFace `ViTPatchEmbeddings`.
  - **`DePatch v1`** (`_OffsetNet`): stride-`P` stem + two `3×3` `GroupNorm + GELU` layers (`5×5` patch RF) + exact zero-initialized `1×1` head; `K = 7` sub-grid on `224×224` (`K = 4` on `64×64`), `log2` mipmap anti-aliasing, raw `geom_pos_mlp`, and `0.25×` offset LR multiplier.
  - **`DePatch v2`** (`_OffsetNetV2`, `depatch_version=v2`): 2-stage sub-patch pyramid stem (`stride 2 → 7` for `P = 14`, preserving small-agent coordinates) + canonical `CoordConv (cx, cy)` + residual `3×3` conv + **1-layer 2-head Pre-LN grid MHSA** over all 256 cells + zero-init head; sets **`K = 8`** (`14 / 8 = 1.75 < 2.0`) with **`C¹` smoothstep** mipmap anti-aliasing (eliminating `v1`'s `eff_stride = 2.0` Step-0 zoom-out kink), bound-normalized `[-1, 1]` `geom_pos_mlp`, soft per-frame zero-mean log-scale foveation budget (`depatch_scale_balance_weight = 0.01`), and `1.0×` offset LR multiplier.
  - Executes `F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=False)` and mipmap blending in **`float32`** (AMP-safe under `bf16-mixed`, pure `bf16`, and `16-mixed`), predicting bounded per-patch shifts (`±1.5` patches) and scales (`[0.5×, 2.0×]`) with exact Step-0 rigid-grid identity.
- **Level-1 IDM on Simulated Benchmarks** ([h_jepa/loss.py](h_jepa/loss.py), [h_jepa/hjepa_utils.py](h_jepa/hjepa_utils.py))
  - Reuses H-JEPA's `InverseDynamicsModel` / `InverseDynamicsLoss` (`concat` `[z_t, z_{t+1}]` or `delta` `z_{t+1} - z_t`), with `.detach()` strictly on the action target `a_t` so gradients flow cleanly into `offset_net`.
  - Targets `output["action_level1"]` with configurable `idm_action_agg` (`stack` for smooth expert trajectories like Push-T; `mean` net action for noisy exploration envs like FourRoom), taps `pixel_embed_1` when `use_proprio=true` (AntMaze) to prevent proprio shortcutting, preserves task-native `SIGReg` weights, and is ignored at test-time planning.
- **Opt-In Planning-Landscape Fixes** ([h_jepa/hjepa_utils.py](h_jepa/hjepa_utils.py), [stable_worldmodel/solver/gd.py](stable_worldmodel/solver/gd.py))
  - `level1.wm.predictor_action_noise_std` (default `0.0`): injects Gaussian perturbation only into Level-1 predictor inputs during training (`fit`) to widen off-manifold GD basins on sharp long-horizon maze tasks like FourRoom.
  - `GradientSolver(..., action_manifold_proj="layernorm")` (default `None`): opt-in `LayerNorm` affine-ellipsoid retraction for Level `>= 2` planning, keeping hierarchical latent macro-actions on `SequenceEncoder.final_ln`'s manifold instead of escaping into box corners.
- **Telemetry, Probing X-Ray & Foveation Visualizer**
  - Logs `pred_loss`, `sigreg_loss`, `idm_loss`, `depatch/mean_shift`, `depatch/mean_scale`, `depatch/min_scale`, `depatch/max_scale`, `depatch/zoom_in_frac`, `depatch/zoom_out_frac`, `depatch/offset_grad_norm`, and uncentered **RankMe** / Roy & Vetterli effective rank (`erank`) of aligned pre-projector `[CLS]` (`H`), post-projector pixel (`pixel_embed_1` on AntMaze), and post-projector latent (`Z`).
  - [h_jepa/scripts/probe_latents.py](h_jepa/scripts/probe_latents.py) runs a 3-in-1 offline latent X-ray (episode-disjoint Ridge `R²`, open-loop `H=1..20` rollout NMSE, and goal-distance Spearman `ρ`).
  - [h_jepa/scripts/viz_depatch.py](h_jepa/scripts/viz_depatch.py) renders deformed patch boxes, spatial density heatmaps, zoom-in/out fractions, and FourRoom **Foveation Concentration Scores** (disjoint nearest-entity assignment & canonical-grid-normalized enrichment for controllable red agent vs. distractors vs. background).

See [h_jepa/ARCHITECTURE.md](h_jepa/ARCHITECTURE.md) for model, training, and planner internals.

---

## 1) Installation

```bash
git clone https://github.com/hanriman/foveaJEPA.git && cd foveaJEPA
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[train,env]" pytest
export HJEPA_HOME=/path/to/data   # datasets and checkpoints live here
```

Run the 45-test unit suite (shapes, `v1`/`v2` Step-0 identity, kink-free `K=8` + smoothstep anti-aliasing, `L_idm` gradients, `bf16` safety, param groups, `L=2` isolation, 2-rank DDP with `find_unused_parameters=False`, legacy `v1` unpickling, `fixed_scale` static-overlap control, `GroupKFold` probing, and `GradientSolver` LayerNorm manifold projection):

```bash
pytest -v h_jepa/tests/test_depatch_idm.py
```

---

## 2) Kaggle & Google Colab Runs (Push-T, FourRoom, Visual AntMaze & OGBench Cube)

All Kaggle notebooks live in [`notebooks/kaggle/`](notebooks/kaggle/README.md) (including 12h commit-safe **Train + Eval split notebooks** for FourRoom) and 8 matching single-GPU Google Colab notebooks (L4 / A100 with automatic Google Drive persistence) live in [`notebooks/colab/`](notebooks/colab/README.md); all default to `DEPATCH_VERSION = "v2"`. Push-T Colab notebooks default to the original full Push-T dataset (`quentinll/lewm-pusht`, toggleable to `Hanifanrn/pusht-5k`) and automatically pull pretrained upstream `jepa-world-models/h-jepa` `conv` baselines instead of retraining them:

| Kaggle Notebook | Colab Notebook | Dataset (HuggingFace) | Levels | Eval Planner |
| :--- | :--- | :--- | :--- | :--- |
| [`pusht_lewm_l1.ipynb`](notebooks/kaggle/pusht_lewm_l1.ipynb) | [`pusht_lewm_l1.ipynb`](notebooks/colab/pusht_lewm_l1.ipynb) | [`quentinll/lewm-pusht`](https://huggingface.co/datasets/quentinll/lewm-pusht) (Colab default) / [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `L=1` (2×2 arm selector) | `pusht_flat` |
| [`pusht_hjepa_l2.ipynb`](notebooks/kaggle/pusht_hjepa_l2.ipynb) | [`pusht_hjepa_l2.ipynb`](notebooks/colab/pusht_hjepa_l2.ipynb) | [`quentinll/lewm-pusht`](https://huggingface.co/datasets/quentinll/lewm-pusht) (Colab default) / [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `L=2` (`depatch_idm` L1 / `conv`) | `pusht_l2` |
| [`fourroom_lewm_l1_train.ipynb`](notebooks/kaggle/fourroom_lewm_l1_train.ipynb) + [`_eval.ipynb`](notebooks/kaggle/fourroom_lewm_l1_eval.ipynb) | [`fourroom_lewm_l1.ipynb`](notebooks/colab/fourroom_lewm_l1.ipynb) | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) | `L=1` (2×2 arm selector) | `fourroom_flat` |
| [`fourroom_hjepa_l2_train.ipynb`](notebooks/kaggle/fourroom_hjepa_l2_train.ipynb) + [`_eval.ipynb`](notebooks/kaggle/fourroom_hjepa_l2_eval.ipynb) | [`fourroom_hjepa_l2.ipynb`](notebooks/colab/fourroom_hjepa_l2.ipynb) | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) | `L=2` (`depatch_idm` L1 / `conv`) | `fourroom_l2` |
| [`antmaze_lewm_l1.ipynb`](notebooks/kaggle/antmaze_lewm_l1.ipynb) | [`antmaze_lewm_l1.ipynb`](notebooks/colab/antmaze_lewm_l1.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `L=1` (2×2 arm selector) | `ant_flat` |
| [`antmaze_hjepa_l2.ipynb`](notebooks/kaggle/antmaze_hjepa_l2.ipynb) | [`antmaze_hjepa_l2.ipynb`](notebooks/colab/antmaze_hjepa_l2.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `L=2` (`depatch_idm` L1 / `conv`) | `ant_l2` |
| [`cube_lewm_l1.ipynb`](notebooks/kaggle/cube_lewm_l1.ipynb) | [`cube_lewm_l1.ipynb`](notebooks/colab/cube_lewm_l1.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) | `L=1` (2×2 arm selector) | `cube_flat` |
| [`cube_hjepa_l2.ipynb`](notebooks/kaggle/cube_hjepa_l2.ipynb) | [`cube_hjepa_l2.ipynb`](notebooks/colab/cube_hjepa_l2.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) | `L=2` (`depatch_idm` L1 / `conv`) | `cube_l2` |

To download datasets, pretrained upstream `conv` checkpoints, and evaluation trajectories locally:

```bash
export HJEPA_HOME=/path/to/data
bash scripts/download_eval_trajs.sh
PUSHT_DATASET=full bash scripts/download_datasets.sh pusht   # or default 5k | fourroom | ant | cube | all
bash scripts/download_pretrained_ckpt.sh pusht pusht_lewm 42 # official upstream conv baseline (no retraining)
```

---

## 3) Running Training, Evaluation & the Experiment Matrix

Run commands from `h_jepa/`:

### Single Run Examples

```bash
cd h_jepa

# Push-T: L=1 DePatch v2 + IDM (recommended default: lam=1.0, K=8, lr_mult=1.0, scale_balance=0.01)
python main_hjepa.py --config-name pusht_lewm seed=42 \
  output_model_name=pusht_lewm_depatch_idm_concat_lam1_v2 \
  level1.encoder.patch_type=depatch \
  level1.encoder.depatch_version=v2 \
  idm_levels=[1] lambda_idm_l1=1.0

# FourRoom Distractors: L=1 DePatch v2 + IDM + predictor action-noise smoothing
python main_hjepa.py --config-name fourroom_lewm seed=42 \
  output_model_name=fourroom_lewm_depatch_idm_concat_lam1_v2_an0p05 \
  level1.encoder.patch_type=depatch \
  level1.encoder.depatch_version=v2 \
  level1.wm.predictor_action_noise_std=0.05 \
  idm_levels=[1] lambda_idm_l1=1.0

# Push-T: L=2 H-JEPA with DePatch v2 + IDM at Level 1 only (Level 2 untouched)
python main_hjepa.py --config-name pusht_hjepa_l2 seed=42 \
  output_model_name=pusht_hjepa_l2_depatch_idm_concat_lam1_v2 \
  level1.encoder.patch_type=depatch \
  level1.encoder.depatch_version=v2 \
  idm_levels=[1] lambda_idm_l1=1.0

# Visual AntMaze (FusionEncoder): note pixel_encoder prefix
python main_hjepa.py --config-name ant_lewm seed=42 \
  output_model_name=ant_lewm_depatch_idm_lam1_v2 \
  level1.encoder.pixel_encoder.encoder.patch_type=depatch \
  level1.encoder.pixel_encoder.encoder.depatch_version=v2 \
  idm_levels=[1] lambda_idm_l1=1.0
```

### Staged 2×2 + L=2 Matrix Launcher

```bash
cd h_jepa

# Fast seed-42 go/no-go (Stages 1-3)
STAGES="1 2 3" ENVS="fourroom pusht" SEEDS="42" \
  bash scripts/run_foveajepa_matrix.sh

# Matched Control + Full L=2 H-JEPA across 3 seeds (Stages 4-5)
STAGES="4 5" BEST_LAMBDA=10 ENVS="fourroom pusht cube" SEEDS="42 43 44" \
  bash scripts/run_foveajepa_matrix.sh
```

### Standalone Planning Evaluation

```bash
cd h_jepa
python eval.py --config-name pusht_flat seed=42 output.dir=eval_flat \
  policy="$HJEPA_HOME/ckpts/pusht/pusht_lewm_depatch_idm_lam10/seed42/pusht_lewm_depatch_idm_lam10_object.ckpt"
```

### Offline Latent X-Ray & Foveation Visualizer

```bash
cd h_jepa

# 3-in-1 Latent X-Ray (Ridge state probing, H=1..20 rollout NMSE, goal-distance monotonicity)
python scripts/probe_latents.py \
  --dataset pusht_expert_val \
  --cache-dir "$HJEPA_HOME" \
  --out-dir ./xray_pusht \
  --ckpts \
    Conv="$HJEPA_HOME/ckpts/pusht/pusht_lewm_conv/seed42/pusht_lewm_conv_object.ckpt" \
    DePatch+IDM="$HJEPA_HOME/ckpts/pusht/pusht_lewm_depatch_idm_concat_lam1_v2/seed42/pusht_lewm_depatch_idm_concat_lam1_v2_object.ckpt"

# Smoke test on synthetic FourRoom frames (no dataset required)
python scripts/viz_depatch.py --synthetic-demo --out-dir /tmp/viz_smoke

# Compare trained checkpoints on held-out frames
python scripts/viz_depatch.py \
  --ckpts \
    Conv2d="$HJEPA_HOME/ckpts/fourroom/fourroom_lewm_conv/seed42/fourroom_lewm_conv_object.ckpt" \
    DePatch="$HJEPA_HOME/ckpts/fourroom/fourroom_lewm_depatch/seed42/fourroom_lewm_depatch_object.ckpt" \
    DePatch+IDM="$HJEPA_HOME/ckpts/fourroom/fourroom_lewm_depatch_idm_concat_lam1_v2/seed42/fourroom_lewm_depatch_idm_concat_lam1_v2_object.ckpt" \
  --dataset fourroom_tp35_d1_val --num-frames 64 --out-dir ./viz_fourroom
```

---

## 4) Configuration Flags Reference

All new flags default to safe no-ops in `h_jepa/config/train/base/{fourroom,pusht,cube,ant}.yaml`, preserving upstream H-JEPA / DROID behavior bit-for-bit.

| Config Key | Default | Description |
| :--- | :--- | :--- |
| `level1.encoder.patch_type` *(or `level1.encoder.pixel_encoder.encoder.patch_type` on AntMaze)* | `"conv"` | `"conv"` (native ViT stem) or `"depatch"` (`DeformablePatchEmbed`) |
| `...depatch_version` | `"v1"` | `"v1"` (legacy `_OffsetNet`, `K=7`, `log2` AA, raw geom) or `"v2"` (`_OffsetNetV2`, `K=8`, `C¹` smoothstep AA, normalized geom, `0.01` scale balance) |
| `...depatch_sample_k` | `null` (`7`/`8` on `P=14`, `4` on `P=4`) | `K×K` bilinear sampling sub-grid per patch |
| `...depatch_max_shift_patches` | `1.5` | Max per-axis shift bound in canonical patch units |
| `...depatch_max_scale` | `2.0` | Scale range `[1/s, s]` (`[0.5×, 2.0×]`) |
| `...depatch_offset_lr_mult` | `null` (`0.25` v1 / `1.0` v2) | AdamW LR multiplier for `offset_net` param group |
| `...depatch_reg_weight` | `0.0` | Optional dimensionless bound-normalized L2 penalty weight on `(dx, dy, log_sx, log_sy)` |
| `...depatch_scale_balance_weight` | `null` (`0.0` v1 / `0.01` v2) | Soft per-frame zero-mean log-scale budget (`mean(log_s)²`) encouraging fovea + periphery |
| `...depatch_anti_alias` | `true` | Trilinear 2× mipmap anti-aliasing when zoom-out sampling stride exceeds `2 px` |
| `...depatch_checkpoint_grid_sample` | `true` | Gradient checkpointing around `grid_sample` (set `false` on Kaggle for ~20% faster backward) |
| `level1.wm.predictor_action_noise_std` | `0.0` | Opt-in Gaussian action noise injected only into Level-1 predictor inputs during training |
| `idm_levels` | `[]` | Levels enabling FoveaJEPA IDM (use `[1]` so `l >= 2` stays untouched) |
| `lambda_idm_l1` | `0.0` | Level-1 IDM loss weight (sweep `1.0, 10.0, 100.0`) |
| `idm_input_mode` | `"concat"` | `"concat"` (`[z_t, z_{t+1}]`) or `"delta"` (`z_{t+1} - z_t`) |
| `idm_action_agg` | `"stack"` | `"stack"` (all `frameskip * action_dim` sub-actions) or `"mean"` (net displacement) |
| `idm_hidden_dim` | `256` | Hidden width of the 3-layer ReLU IDM MLP |
| `solver.solvers.level2.action_manifold_proj` *(eval YAML)* | `null` | `null` (upstream quantile clipping) or `"layernorm"` (retract L2 GD onto `final_ln` ellipsoid) |

---

## 5) Upstream H-JEPA Reference & Acknowledgments

FoveaJEPA is built directly on [H-JEPA](https://github.com/kevinghst/H-JEPA), [LeWorldModel](https://github.com/lucas-maes/le-wm), [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), and deformable patching inspired by [Deformable Patch-based Transformer (DPT)](https://arxiv.org/abs/2107.14467).

- Theoretical references & literature mapping: [docs/THEORETICAL_REFERENCES.md](docs/THEORETICAL_REFERENCES.md)
- Codebase & experimental validity audit: [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md)
- Empirical results (v1 & H-JEPA baselines): [docs/RESULTS.md](docs/RESULTS.md)
- SLURM cluster guide: [docs/SLURM.md](docs/SLURM.md)
- Model & planner internals: [h_jepa/ARCHITECTURE.md](h_jepa/ARCHITECTURE.md)

```bibtex
@article{zhang2026hjepa,
  title   = {{H-JEPA}: End-to-End Learning of Hierarchical World Models for Visual Planning},
  author  = {Zhang, Wancong and Terver, Basile and Rabbat, Mike and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint arXiv:2610.06805},
  year    = {2026}
}
```

## License

MIT (see [LICENSE](LICENSE)).
