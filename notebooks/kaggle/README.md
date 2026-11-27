# Kaggle Notebooks for FoveaJEPA

Four self-contained notebooks for fast test runs and ablations on Kaggle GPUs (`T4 x2` or `P100 16 GB`):

| Notebook | Dataset (HuggingFace) | Model | Eval Planner | Default Arm |
| :--- | :--- | :--- | :--- | :--- |
| [pusht_lewm_l1.ipynb](pusht_lewm_l1.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `pusht_lewm` (`L=1`) | `pusht_flat` | `depatch_idm` |
| [pusht_hjepa_l2.ipynb](pusht_hjepa_l2.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `pusht_hjepa_l2` (`L=2`) | `pusht_l2` | `depatch_idm` (L1 only) |
| [antmaze_lewm_l1.ipynb](antmaze_lewm_l1.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_lewm` (`L=1`) | `ant_flat` | `depatch_idm` |
| [antmaze_hjepa_l2.ipynb](antmaze_hjepa_l2.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_hjepa_l2` (`L=2`) | `ant_l2` | `depatch_idm` (L1 only) |

## Required Kaggle Notebook Settings
- **Accelerator:** GPU (`T4 x2` or `P100 16 GB`)
- **Internet:** ON
- *(Optional)* Add a Kaggle Secret named `GITHUB_TOKEN` only if `hanriman/foveaJEPA` is set to private.

## How Each Notebook Works
1. **Clones code from GitHub:** Pulls `https://github.com/hanriman/foveaJEPA.git` (`BRANCH = "main"`) into `/kaggle/working/foveaJEPA`.
2. **Disk-safe storage:** Downloads the ~9–10 GB HDF5 dataset into `/tmp/hjepa_data` (`HJEPA_HOME`) and symlinks `/tmp/hjepa_data/ckpts -> /kaggle/working/ckpts` so checkpoints, logs, and eval outputs persist without hitting `/kaggle/working`'s 20 GB limit (`SAVE_EVERY_N_EPOCHS = 0`, `RESUME_EVERY_N_STEPS = 0`).
3. **Auto GPU precision:** Uses `bf16-mixed` on Ampere+ GPUs and falls back automatically to `16-mixed` on Kaggle T4/P100.
4. **1-line arm switching (Cell 1):**
   - `ARM = "conv"` — native Conv2d baseline (no IDM)
   - `ARM = "depatch"` — DePatch without IDM
   - `ARM = "conv_idm"` — matched Conv2d + IDM control
   - `ARM = "depatch_idm"` — FoveaJEPA (DePatch + Level-1 IDM)
5. **End-to-end outputs:** Runs `pytest` sanity gate → training → closed-loop planning eval (`eval.py`) → telemetry curves + `viz_depatch.py` foveation overlays → exports `/kaggle/working/<stem>_results.zip`.

## Scaling from Quick Test Run to Full Benchmark
In Cell 1, adjust:
- `LIMIT_TRAIN_BATCHES = None` (default `500` for fast Kaggle test runs)
- `LIMIT_VAL_BATCHES = None` (default `50`)
- `MAX_EPOCHS = 10` (Push-T) or `7` (AntMaze `L=1`) / `5` (AntMaze `L=2`)
- `NUM_EVAL = 50` (default `10`)
