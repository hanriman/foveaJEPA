# Kaggle Notebooks for FoveaJEPA

Self-contained notebooks for test runs and ablations on Kaggle GPUs (`T4 x2` or `P100 16 GB`), including dedicated **Train + Eval split notebooks for FourRoom** so training and 50-task planning evaluation each run cleanly within Kaggle's 12-hour `Save & Run All` commit limit. For single-GPU **Google Colab** (`L4` / `A100`) with automatic Google Drive persistence, see [`notebooks/colab/README.md`](../colab/README.md).

| Notebook | Dataset (HuggingFace) | Model | Eval Planner | Default Arm |
| :--- | :--- | :--- | :--- | :--- |
| [pusht_lewm_l1.ipynb](pusht_lewm_l1.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `pusht_lewm` (`L=1`) | `pusht_flat` | `depatch_idm` |
| [pusht_hjepa_l2.ipynb](pusht_hjepa_l2.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `pusht_hjepa_l2` (`L=2`) | `pusht_l2` | `depatch_idm` (L1 only) |
| [antmaze_lewm_l1.ipynb](antmaze_lewm_l1.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_lewm` (`L=1`) | `ant_flat` | `depatch_idm` |
| [antmaze_hjepa_l2.ipynb](antmaze_hjepa_l2.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_hjepa_l2` (`L=2`) | `ant_l2` | `depatch_idm` (L1 only) |
| [fourroom_lewm_l1_train.ipynb](fourroom_lewm_l1_train.ipynb) / [fourroom_lewm_l1_eval.ipynb](fourroom_lewm_l1_eval.ipynb) *(Recommended split)* | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (original, ~4.3 GB) | `fourroom_lewm` (`L=1`) | `fourroom_flat` | `depatch_idm` |
| [fourroom_hjepa_l2_train.ipynb](fourroom_hjepa_l2_train.ipynb) / [fourroom_hjepa_l2_eval.ipynb](fourroom_hjepa_l2_eval.ipynb) *(Recommended split)* | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (original, ~4.3 GB) | `fourroom_hjepa_l2` (`L=2`) | `fourroom_l2` | `depatch_idm` (L1 only) |
| [fourroom_smoke_test.ipynb](fourroom_smoke_test.ipynb) *(1-epoch + 1-eval test run)* | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (original, ~4.3 GB) | `fourroom_lewm` / `l2` (`NUM_LEVELS=1` or `2`) | `fourroom_flat` / `l2` | `depatch_idm` (`1 ep`, `1 eval`) |
| [fourroom_lewm_l1.ipynb](fourroom_lewm_l1.ipynb) / [fourroom_hjepa_l2.ipynb](fourroom_hjepa_l2.ipynb) *(All-in-one)* | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (original, ~4.3 GB) | `fourroom_lewm` / `l2` | `fourroom_flat` / `l2` | `depatch_idm` |
| [cube_lewm_l1.ipynb](cube_lewm_l1.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) (original, 46.2 GB archive) | `cube_lewm` (`L=1`) | `cube_flat` | `depatch_idm` |
| [cube_hjepa_l2.ipynb](cube_hjepa_l2.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) (original, 46.2 GB archive) | `cube_hjepa_l2` (`L=2`) | `cube_l2` | `depatch_idm` (L1 only) |

## Split Train → Eval Workflow for FourRoom (Kaggle 12h Commit-Safe)
Because full 10-epoch FourRoom DDP training + 50-task long-horizon (`H=23`) planning evaluation can exceed Kaggle's 12-hour timeout in a single run, use the split notebooks:
1. **Commit Training (`fourroom_lewm_l1_train.ipynb` or `fourroom_hjepa_l2_train.ipynb`)** via **Save & Run All (Commit)**:
   - Clones repo and builds `.venv` inside `/tmp/foveaJEPA` so Kaggle Output persists **only** `/kaggle/working/ckpts/fourroom/<model>/seed<seed>/` (fast commit save, small output footprint).
   - Defaults to `RESUME_EVERY_N_STEPS = 2000` (saving `lightning_resume/last.ckpt` every ~20 min and at every epoch end). If a 10-epoch commit hits Kaggle's 12-hour limit, attach that commit's output via **+ Add Input → Notebook Output** and re-run — it auto-discovers `lightning_resume/last.ckpt` under `/kaggle/input/**/` and finishes the remaining epochs seamlessly.
   - Runs fast (~2 min) offline telemetry, FourRoom foveation concentration (`--env-mode fourroom`), and 3-in-1 Latent X-ray right after training.
2. **Run Evaluation (`fourroom_lewm_l1_eval.ipynb` or `fourroom_hjepa_l2_eval.ipynb`)**:
   - In Kaggle's right sidebar, click **"+ Add Input" → "Notebook Output"** and attach your completed training commit (no manual path configuration needed — Cell 3 auto-discovers `*_object.ckpt` + `normalizer.pt` + `spt/` logs under `/kaggle/input/**/`).
   - Downloads **only** the 50-task eval trajectories + 0.2 GB validation HDF5 (`FOURROOM_VAL_ONLY=1`, skipping the 4.1 GB training file), runs 2-GPU sharded 50-task planning eval, plots X-ray/foveation side-by-side against the official pretrained `jepa-world-models/h-jepa` `conv` baseline, and exports a results zip.
   - To evaluate the official upstream pretrained `conv` baseline directly without training it, simply set `EVAL_UPSTREAM_CONV_BASELINE = True` in the Eval notebook!

## Required Kaggle Notebook Settings
- **Accelerator:** GPU (`T4 x2` or `P100 16 GB`)
- **Internet:** ON
- *(Optional)* Add a Kaggle Secret named `GITHUB_TOKEN` only if `hanriman/foveaJEPA` is set to private.

## How Each Notebook Works
1. **Clones code from GitHub:** Pulls `https://github.com/hanriman/foveaJEPA.git` (`BRANCH = "main"`) into `/kaggle/working/foveaJEPA`.
2. **Disk-safe storage:** Downloads HDF5 datasets into `/tmp/hjepa_data` (`HJEPA_HOME`) and symlinks `/tmp/hjepa_data/ckpts -> /kaggle/working/ckpts` so checkpoints, logs, and eval outputs persist without hitting `/kaggle/working`'s 20 GB limit (`SAVE_EVERY_N_EPOCHS = 2` keeps periodic ~60 MB checkpoints excluded from the zip; `RESUME_EVERY_N_STEPS = 0`).
3. **2× T4 DDP & Auto GPU Precision:** Uses `bf16-mixed` on Ampere+ GPUs (`SM >= 8.0`) and `16-mixed` on Kaggle T4/P100. Defaults to `NUM_DEVICES = 2` (auto-clamped to available GPUs) and `GLOBAL_BATCH_SIZE = 128` (`64/GPU` on `T4 x2` via `torch.distributed.run`, clean `+trainer.strategy=ddp` with `use_mask_token=false`, `+ddp_timeout_sec=600`, `loader.prefetch_factor=2`, `depatch_checkpoint_grid_sample=false`, and `NCCL_P2P_DISABLE=1` / `NCCL_SHM_DISABLE=1` / `NCCL_IB_DISABLE=1`), keeping exact paper `SIGReg` batch-size scaling while avoiding Kaggle `/dev/shm` and PCIe P2P deadlocks.
4. **Pipe-safe training (with target step & ETA) & 2-GPU sharded evaluation:** Streams `main_hjepa.py` output to `train.log` (polling `spt/runs/**/summary.json` every 30s with `+trainer.enable_progress_bar=false`, printing `ep/total`, `step/total_steps`, `%`, `left`, and `ETA`) and shards `eval.py` across up to `NUM_DEVICES` GPUs (`+eval.num_shards` / `+eval.shard_idx` streaming to `eval_shard*.log`, polling `chunks/tasks_*.json` every 10s, then aggregating canonical `metrics.yaml` + `planning_compute.json`) so verbose logs cannot block Kaggle's 64 KB Jupyter `stdout` pipe and evaluation runs ~2× faster on `T4 x2`.
5. **1-line arm & DePatch version switching (Cell 1):**
   - `ARM = "conv"` — native Conv2d baseline (no IDM)
   - `ARM = "depatch"` — DePatch without IDM
   - `ARM = "conv_idm"` — matched Conv2d + IDM control (`LAMBDA_IDM_L1 = 1.0` default)
   - `ARM = "depatch_idm"` — FoveaJEPA (DePatch + Level-1 IDM, `LAMBDA_IDM_L1 = 1.0` default)
   - **FourRoom defaults:** All FourRoom Kaggle notebooks (`_train`, `_smoke_test`, and all-in-one) default to `LAMBDA_IDM_L1 = 0.5`, `IDM_ACTION_AGG = "mean"`, and `PREDICTOR_ACTION_NOISE_STD = 0.05` (keeping IDM loss share around ~25–35% to preserve long-horizon `Δt=75` goal geometry while widening `H=23` GD planning basins).
   - **DePatch v2, static-overlap & landscape knobs:** `DEPATCH_VERSION = "v2"` (`_v2` checkpoint tag), `DEPATCH_OFFSET_LR_MULT = None` (auto `1.0` for `v2`, `0.25` for `v1`), `DEPATCH_SCALE_BALANCE_WEIGHT = None` (auto `0.01` for `v2`, `0.0` for `v1`), `DEPATCH_FIXED_SCALE = None` (static-overlap control, e.g. `1.2` → `_fs1p2` tag), `SYNC_BATCHNORM = True`, `IDM_INPUT_MODE = "concat"`, `IDM_ACTION_AGG = "stack"` (`"mean"` on FourRoom), opt-in `PREDICTOR_ACTION_NOISE_STD = 0.0` (`0.05` on FourRoom, `_an...` tag), and on L2 notebooks `ACTION_MANIFOLD_PROJ = None` (or `"layernorm"`, passed via `+solver.solvers.level2.action_manifold_proj=`).
6. **End-to-end outputs:** Runs `pytest` sanity gate → training → closed-loop planning eval (`eval.py`, auto-resuming `EVAL_OUT_DIR/chunks/` when `SKIP_TRAINING=True`) → `spt/runs/**/metrics.csv` telemetry curves + `viz_depatch.py` foveation overlays + `probe_latents.py` 3-in-1 offline latent x-ray (Ridge state probing `R²/NMSE`, `H=1..20` open-loop rollout error, and goal-distance Spearman `ρ`) → exports `/kaggle/working/<stem>_results.zip`.

## Paper-Exact Full-Run Defaults vs. Quick Smoke Tests
All 8 notebooks default to **paper-exact training & eval settings** (`GLOBAL_BATCH_SIZE = 128`, `LIMIT_TRAIN_BATCHES = None`, `LIMIT_VAL_BATCHES = 50`, `NUM_EVAL = 50`, `EVAL_NUM_SAMPLES = None`, and paper `MAX_EPOCHS`: Push-T `10/9`, FourRoom `10/7`, AntMaze `7/5`, Cube `10/8`).
For a fast 5–10 minute smoke test in Cell 1, simply set:
- `MAX_EPOCHS = 1` (or `3`)
- `LIMIT_TRAIN_BATCHES = 500`
- `NUM_EVAL = 10`

> **Important methodological & disk notes:**
> - **SIGReg batch-size scaling:** `SIGReg` multiplies the Epps-Pulley statistic by global batch size `n = per_gpu_bs * world_size` (synchronized via `all_reduce` across DDP ranks). With `GLOBAL_BATCH_SIZE = 128` across `NUM_DEVICES = 2` (`64/GPU` on `T4 x2`), every arm matches the paper's exact `n = 128` scaling. Always keep `GLOBAL_BATCH_SIZE` identical across compared arms (`conv`, `depatch`, `conv_idm`, `depatch_idm`).
> - **OGBench Cube disk budget:** Original `quentinll/lewm-cube` ships `cube_single_expert.tar.zst` (46.2 GB). `scripts/download_datasets.sh cube` streams it directly into `tar -I unzstd` (avoiding storing the archive), runs `scripts/data/split_cube.py`, and deletes the raw `cube_single_expert.h5`, but the split still peaks at **~100 GB** disk space. If Kaggle's `/tmp` has <105 GB free, attach pre-split `cube_single_expert_{train,val}.h5` via `KAGGLE_INPUT_DATA_DIR` or point `HF_DATASET_REPO` to a pre-split/subset HF repo.
> - **Planner sample counts:** `EVAL_NUM_SAMPLES` (`EVAL_NUM_SAMPLES_L1` / `EVAL_NUM_SAMPLES_L2` on L2) defaults to `None`, which uses each eval YAML's exact paper sample count (`pusht_flat`: 800, `fourroom_flat`: 200, `cube_flat`: 800, etc.). Lower them temporarily if you only want a quick smoke eval.
> - **Visualizer entity mode:** FourRoom notebooks run `viz_depatch.py --env-mode fourroom` to compute **Foveation Concentration Scores** (red controllable agent vs. blue distractors vs. background). Push-T, AntMaze, and Cube notebooks use `--env-mode none` (global DePatch shift/scale stats + visual overlays).
