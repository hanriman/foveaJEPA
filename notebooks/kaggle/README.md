# Kaggle Notebooks for FoveaJEPA

Eight self-contained notebooks for fast test runs and ablations on Kaggle GPUs (`T4 x2` or `P100 16 GB`):

| Notebook | Dataset (HuggingFace) | Model | Eval Planner | Default Arm |
| :--- | :--- | :--- | :--- | :--- |
| [pusht_lewm_l1.ipynb](pusht_lewm_l1.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `pusht_lewm` (`L=1`) | `pusht_flat` | `depatch_idm` |
| [pusht_hjepa_l2.ipynb](pusht_hjepa_l2.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `pusht_hjepa_l2` (`L=2`) | `pusht_l2` | `depatch_idm` (L1 only) |
| [antmaze_lewm_l1.ipynb](antmaze_lewm_l1.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_lewm` (`L=1`) | `ant_flat` | `depatch_idm` |
| [antmaze_hjepa_l2.ipynb](antmaze_hjepa_l2.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_hjepa_l2` (`L=2`) | `ant_l2` | `depatch_idm` (L1 only) |
| [fourroom_lewm_l1.ipynb](fourroom_lewm_l1.ipynb) | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (original, ~4.3 GB) | `fourroom_lewm` (`L=1`) | `fourroom_flat` | `depatch_idm` |
| [fourroom_hjepa_l2.ipynb](fourroom_hjepa_l2.ipynb) | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (original, ~4.3 GB) | `fourroom_hjepa_l2` (`L=2`) | `fourroom_l2` | `depatch_idm` (L1 only) |
| [cube_lewm_l1.ipynb](cube_lewm_l1.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) (original, 46.2 GB archive) | `cube_lewm` (`L=1`) | `cube_flat` | `depatch_idm` |
| [cube_hjepa_l2.ipynb](cube_hjepa_l2.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) (original, 46.2 GB archive) | `cube_hjepa_l2` (`L=2`) | `cube_l2` | `depatch_idm` (L1 only) |

## Required Kaggle Notebook Settings
- **Accelerator:** GPU (`T4 x2` or `P100 16 GB`)
- **Internet:** ON
- *(Optional)* Add a Kaggle Secret named `GITHUB_TOKEN` only if `hanriman/foveaJEPA` is set to private.

## How Each Notebook Works
1. **Clones code from GitHub:** Pulls `https://github.com/hanriman/foveaJEPA.git` (`BRANCH = "main"`) into `/kaggle/working/foveaJEPA`.
2. **Disk-safe storage:** Downloads HDF5 datasets into `/tmp/hjepa_data` (`HJEPA_HOME`) and symlinks `/tmp/hjepa_data/ckpts -> /kaggle/working/ckpts` so checkpoints, logs, and eval outputs persist without hitting `/kaggle/working`'s 20 GB limit (`SAVE_EVERY_N_EPOCHS = 0`, `RESUME_EVERY_N_STEPS = 0`).
3. **Auto GPU precision:** Uses `bf16-mixed` on Ampere+ GPUs (`SM >= 8.0`) and falls back automatically to `16-mixed` on Kaggle T4/P100.
4. **Pipe-safe training & evaluation:** Streams `main_hjepa.py` output to `train.log` (polling `spt/runs/**/summary.json` every 30s with `+trainer.enable_progress_bar=false`) and `eval.py` output to `<EVAL_OUT_DIR>/eval.log` (polling `chunks/tasks_*.json` every 10s) so verbose logs cannot block Kaggle's 64 KB Jupyter `stdout` pipe.
5. **1-line arm switching (Cell 1):**
   - `ARM = "conv"` — native Conv2d baseline (no IDM)
   - `ARM = "depatch"` — DePatch without IDM
   - `ARM = "conv_idm"` — matched Conv2d + IDM control
   - `ARM = "depatch_idm"` — FoveaJEPA (DePatch + Level-1 IDM)
6. **End-to-end outputs:** Runs `pytest` sanity gate → training → closed-loop planning eval (`eval.py`) → `spt/runs/**/metrics.csv` telemetry curves + `viz_depatch.py` foveation overlays → exports `/kaggle/working/<stem>_results.zip`.

## Scaling from Quick Test Run to Full Benchmark
In Cell 1, adjust:
- `LIMIT_TRAIN_BATCHES = None` (default `500` for fast Kaggle test runs)
- `LIMIT_VAL_BATCHES = None` (default `50`)
- `MAX_EPOCHS = 10` (Push-T / FourRoom `L=1` / Cube `L=1`), `8` (Cube `L=2`), `7` (AntMaze `L=1` / FourRoom `L=2`), or `5` (AntMaze `L=2`)
- `NUM_EVAL = 50` (default `10`)

> **Important methodological & disk notes:**
> - **SIGReg batch-size scaling:** The 224×224 Kaggle notebooks (`pusht`, `fourroom`, `cube`) default to `BATCH_SIZE = 64` (to fit comfortably on 16 GB T4/P100 GPUs) vs. the paper's `BATCH_SIZE = 128`. Because `SIGReg` multiplies the Epps-Pulley statistic by global batch size `n`, `BATCH_SIZE = 64` halves the effective `SIGReg` gradient strength relative to `BATCH_SIZE = 128`. Always keep `BATCH_SIZE` identical across compared arms (`conv`, `depatch`, `conv_idm`, `depatch_idm`), and use `BATCH_SIZE = 128` for paper-scale reproductions.
> - **OGBench Cube disk budget:** Original `quentinll/lewm-cube` ships `cube_single_expert.tar.zst` (46.2 GB). `scripts/download_datasets.sh cube` streams it directly into `tar -I unzstd` (avoiding storing the archive), runs `scripts/data/split_cube.py`, and deletes the raw `cube_single_expert.h5`, but the split still peaks at **~100 GB** disk space. If Kaggle's `/tmp` has <105 GB free, attach pre-split `cube_single_expert_{train,val}.h5` via `KAGGLE_INPUT_DATA_DIR` or point `HF_DATASET_REPO` to a pre-split/subset HF repo.
> - **Planner sample counts:** For fast T4 test runs, some notebooks lower `EVAL_NUM_SAMPLES` relative to the paper eval YAMLs (`pusht_flat`: 200 vs 800, `fourroom_l2` L2: 200 vs 800, `cube_flat`: 200 vs 800, `cube_l2` L1: 200 vs 400). Set them to `None` for exact paper defaults.
> - **Visualizer entity mode:** FourRoom notebooks run `viz_depatch.py --env-mode fourroom` to compute **Foveation Concentration Scores** (red controllable agent vs. blue distractors vs. background). Push-T, AntMaze, and Cube notebooks use `--env-mode none` (global DePatch shift/scale stats + visual overlays).
