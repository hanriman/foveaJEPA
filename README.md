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

- **`DeformablePatchEmbed`** ([h_jepa/models/depatch.py](h_jepa/models/depatch.py))
  - Fixed-token-count (`16×16 = 256` tokens) drop-in replacement for HuggingFace `ViTPatchEmbeddings`.
  - Lightweight `_OffsetNet` (stride-`P` stem + two `3×3` `GroupNorm + GELU` spatial context layers giving a `5×5` patch receptive field + **exact zero-initialized** `1×1` head) predicts bounded per-patch shifts (`±1.5` patches) and scales (`[0.5×, 2.0×]`).
  - Samples a cell-centered `K×K` sub-grid per patch (`K=7` on `224×224`, `K=4` on `64×64`) via batched `F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=False)` in **`float32`** (AMP-safe under `bf16-mixed`, pure `bf16`, and `16-mixed`), with differentiable **trilinear mipmap anti-aliasing** when zoom-out stride exceeds `2 px` and Step-0 variance-matched HF ViT projection init.
  - Adds a zero-initialized residual `geom_pos_mlp(eff_dx, eff_dy, log_sx, log_sy)` so Step 0 is an exact identity rigid grid.
  - Optimizes `offset_net` in its own AdamW parameter group scaled by `depatch_offset_lr_mult` (default `0.25×`).
- **Level-1 IDM on Simulated Benchmarks** ([h_jepa/loss.py](h_jepa/loss.py), [h_jepa/hjepa_utils.py](h_jepa/hjepa_utils.py))
  - Reuses H-JEPA's `InverseDynamicsModel` / `InverseDynamicsLoss` (`concat` `[z_t, z_{t+1}]` or `delta` `z_{t+1} - z_t`), with `.detach()` strictly on the action target `a_t` so gradients flow cleanly into `offset_net`.
  - Targets the raw synchronously cropped stacked action `output["action_level1"]` (`dim = frameskip * action_dim`), taps `pixel_embed_1` when `use_proprio=true` (AntMaze) to prevent proprio shortcutting, preserves task-native `SIGReg` weights, and is ignored at test-time planning.
- **Telemetry, Verification & Foveation Visualizer**
  - Logs `pred_loss`, `sigreg_loss`, `idm_loss`, `depatch/mean_shift`, `depatch/mean_scale`, `depatch/min_scale`, `depatch/max_scale`, `depatch/offset_grad_norm`, and uncentered **RankMe** / Roy & Vetterli effective rank (`erank`) of aligned pre-projector `[CLS]` (`H`), post-projector pixel (`pixel_embed_1` on AntMaze), and post-projector latent (`Z`).
  - [h_jepa/scripts/viz_depatch.py](h_jepa/scripts/viz_depatch.py) renders deformed patch boxes, spatial density heatmaps, side-by-side grids, and FourRoom **Foveation Concentration Scores** (disjoint nearest-entity assignment & canonical-grid-normalized enrichment for controllable red agent vs. distractors vs. background).

See [h_jepa/ARCHITECTURE.md](h_jepa/ARCHITECTURE.md) for model, training, and planner internals.

---

## 1) Installation

```bash
git clone https://github.com/hanriman/foveaJEPA.git && cd foveaJEPA
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[train,env]" pytest
export HJEPA_HOME=/path/to/data   # datasets and checkpoints live here
```

Run the unit-test suite (shapes, Step-0 identity, `L_idm`-alone gradient flow into `offset_net`, `bf16` safety, param groups, `L=2` isolation, checkpoint pickling):

```bash
pytest -v h_jepa/tests/test_depatch_idm.py
```

---

## 2) Kaggle Test Runs (Push-T 5k & Visual AntMaze 10k)

Ready-to-run Kaggle notebooks live in [`notebooks/kaggle/`](notebooks/kaggle/README.md). Each notebook clones `https://github.com/hanriman/foveaJEPA.git`, installs dependencies via `uv`, downloads the subset HDF5 datasets from HuggingFace, runs training + closed-loop MPC planning eval + telemetry & foveation plots, and packages results into `/kaggle/working/*_results.zip`:

| Notebook | Dataset (HuggingFace) | Levels | Eval Planner |
| :--- | :--- | :--- | :--- |
| [`notebooks/kaggle/pusht_lewm_l1.ipynb`](notebooks/kaggle/pusht_lewm_l1.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `L=1` (2×2 arm selector) | `pusht_flat` |
| [`notebooks/kaggle/pusht_hjepa_l2.ipynb`](notebooks/kaggle/pusht_hjepa_l2.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `L=2` (`depatch_idm` L1 / `conv`) | `pusht_l2` |
| [`notebooks/kaggle/antmaze_lewm_l1.ipynb`](notebooks/kaggle/antmaze_lewm_l1.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `L=1` (2×2 arm selector) | `ant_flat` |
| [`notebooks/kaggle/antmaze_hjepa_l2.ipynb`](notebooks/kaggle/antmaze_hjepa_l2.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `L=2` (`depatch_idm` L1 / `conv`) | `ant_l2` |

To download datasets and evaluation trajectories locally:

```bash
export HJEPA_HOME=/path/to/data
bash scripts/download_eval_trajs.sh
bash scripts/download_datasets.sh pusht   # or: ant | all
```

---

## 3) Running Training, Evaluation & the Experiment Matrix

Run commands from `h_jepa/`:

### Single Run Examples

```bash
cd h_jepa

# FourRoom Distractors: L=1 DePatch + IDM
python main_hjepa.py --config-name fourroom_lewm seed=42 \
  output_model_name=fourroom_lewm_depatch_idm_lam10 \
  level1.encoder.patch_type=depatch \
  idm_levels=[1] lambda_idm_l1=10

# Push-T: L=2 H-JEPA with DePatch + IDM at Level 1 only (Level 2 untouched)
python main_hjepa.py --config-name pusht_hjepa_l2 seed=42 \
  output_model_name=pusht_hjepa_l2_depatch_idm_lam10 \
  level1.encoder.patch_type=depatch \
  idm_levels=[1] lambda_idm_l1=10

# Visual AntMaze (FusionEncoder): note pixel_encoder prefix
python main_hjepa.py --config-name ant_lewm seed=42 \
  output_model_name=ant_lewm_depatch_idm_lam10 \
  level1.encoder.pixel_encoder.encoder.patch_type=depatch \
  idm_levels=[1] lambda_idm_l1=10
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

### Foveation Visualizer & Concentration Score

```bash
cd h_jepa

# Smoke test on synthetic FourRoom frames (no dataset required)
python scripts/viz_depatch.py --synthetic-demo --out-dir /tmp/viz_smoke

# Compare trained checkpoints on held-out frames
python scripts/viz_depatch.py \
  --ckpts \
    Conv2d="$HJEPA_HOME/ckpts/fourroom/fourroom_lewm_conv/seed42/fourroom_lewm_conv_object.ckpt" \
    DePatch="$HJEPA_HOME/ckpts/fourroom/fourroom_lewm_depatch/seed42/fourroom_lewm_depatch_object.ckpt" \
    DePatch+IDM="$HJEPA_HOME/ckpts/fourroom/fourroom_lewm_depatch_idm_concat_lam10/seed42/fourroom_lewm_depatch_idm_concat_lam10_object.ckpt" \
  --dataset fourroom_tp35_d1_val --num-frames 64 --out-dir ./viz_fourroom
```

---

## 4) Configuration Flags Reference

All new flags default to safe no-ops in `h_jepa/config/train/base/{fourroom,pusht,cube,ant}.yaml`, preserving upstream H-JEPA / DROID behavior bit-for-bit.

| Config Key | Default | Description |
| :--- | :--- | :--- |
| `level1.encoder.patch_type` *(or `level1.encoder.pixel_encoder.encoder.patch_type` on AntMaze)* | `"conv"` | `"conv"` (native ViT stem) or `"depatch"` (`DeformablePatchEmbed`) |
| `...depatch_sample_k` | `7` (`224×224`) / `4` (`64×64`) | `K×K` bilinear sampling sub-grid per patch |
| `...depatch_max_shift_patches` | `1.5` | Max per-axis shift bound in canonical patch units |
| `...depatch_max_scale` | `2.0` | Scale range `[1/s, s]` (`[0.5×, 2.0×]`) |
| `...depatch_offset_lr_mult` | `0.25` | AdamW LR multiplier for `offset_net` param group |
| `...depatch_reg_weight` | `0.0` | Optional dimensionless bound-normalized L2 penalty weight on `(dx, dy, log_sx, log_sy)` |
| `...depatch_anti_alias` | `true` | Trilinear 2× mipmap anti-aliasing when zoom-out sampling stride exceeds `2 px` |
| `idm_levels` | `[]` | Levels enabling FoveaJEPA IDM (use `[1]` so `l >= 2` stays untouched) |
| `lambda_idm_l1` | `0.0` | Level-1 IDM loss weight (sweep `1.0, 10.0, 100.0`) |
| `idm_input_mode` | `"concat"` | `"concat"` (`[z_t, z_{t+1}]`) or `"delta"` (`z_{t+1} - z_t`) |
| `idm_hidden_dim` | `256` | Hidden width of the 3-layer ReLU IDM MLP |

---

## 5) Upstream H-JEPA Reference & Acknowledgments

FoveaJEPA is built directly on [H-JEPA](https://github.com/kevinghst/H-JEPA), [LeWorldModel](https://github.com/lucas-maes/le-wm), [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), and deformable patching inspired by [Deformable Patch-based Transformer (DPT)](https://arxiv.org/abs/2107.14467).

- Theoretical references & literature mapping: [docs/THEORETICAL_REFERENCES.md](docs/THEORETICAL_REFERENCES.md)
- Upstream paper benchmark numbers: [docs/RESULTS.md](docs/RESULTS.md)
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
