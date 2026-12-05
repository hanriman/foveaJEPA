# Google Colab Notebooks for FoveaJEPA

Eight self-contained notebooks configured for single-GPU **Google Colab** (`L4 24 GB` or `A100 40/80 GB`) with automatic Google Drive persistence under `/content/drive/MyDrive/Document/research/foveaJEPA`:

| Notebook | Dataset (HuggingFace) | Model | Eval Planner | Default Epochs |
| :--- | :--- | :--- | :--- | :---: |
| [pusht_lewm_l1.ipynb](pusht_lewm_l1.ipynb) | [`quentinll/lewm-pusht`](https://huggingface.co/datasets/quentinll/lewm-pusht) (`full`, default) or [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) (`5k`) | `pusht_lewm` (`L=1`) | `pusht_flat` | `10` |
| [pusht_hjepa_l2.ipynb](pusht_hjepa_l2.ipynb) | [`quentinll/lewm-pusht`](https://huggingface.co/datasets/quentinll/lewm-pusht) (`full`, default) or [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) (`5k`) | `pusht_hjepa_l2` (`L=2`) | `pusht_l2` | `9` |
| [fourroom_lewm_l1.ipynb](fourroom_lewm_l1.ipynb) | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (~4.3 GB) | `fourroom_lewm` (`L=1`) | `fourroom_flat` | `10` |
| [fourroom_hjepa_l2.ipynb](fourroom_hjepa_l2.ipynb) | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (~4.3 GB) | `fourroom_hjepa_l2` (`L=2`) | `fourroom_l2` | `7` |
| [antmaze_lewm_l1.ipynb](antmaze_lewm_l1.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_lewm` (`L=1`) | `ant_flat` | `7` |
| [antmaze_hjepa_l2.ipynb](antmaze_hjepa_l2.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_hjepa_l2` (`L=2`) | `ant_l2` | `5` |
| [cube_lewm_l1.ipynb](cube_lewm_l1.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) (46.2 GB archive) | `cube_lewm` (`L=1`) | `cube_flat` | `10` |
| [cube_hjepa_l2.ipynb](cube_hjepa_l2.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) (46.2 GB archive) | `cube_hjepa_l2` (`L=2`) | `cube_l2` | `8` |

## Original Push-T (`full`) & Pretrained Upstream Baselines
- Both Push-T Colab notebooks default to `PUSHT_DATASET = "full"` (`quentinll/lewm-pusht`, streaming `pusht_expert_train.h5.zst` ~13.1 GB directly through `zstd -d` -> ~38–40 GB uncompressed on `/tmp` without storing the archive on disk, plus `pusht_expert_val.h5` from `jepa-world-models/h-jepa`). Requires **~42+ GB free** on `/tmp` (use **A100/L4** for `"full"`, or set `PUSHT_DATASET = "5k"` for quick T4 smoke tests); `_full` runs are tagged separately in Drive so they never collide with `pusht-5k` runs.
- **FourRoom defaults:** Both FourRoom Colab notebooks default to `LAMBDA_IDM_L1 = 0.5`, `IDM_ACTION_AGG = "mean"`, and `PREDICTOR_ACTION_NOISE_STD = 0.05` (balanced ~25–35% IDM loss share, noise-free net-displacement IDM target, and smoothed long-horizon `H=23` GD planning basins).
- **No need to retrain native `conv` (`λ=0`):** With `USE_PRETRAINED_CONV = True` (default) on `PUSHT_DATASET = "full"`, setting `ARM = "conv"` downloads the official pretrained `jepa-world-models/h-jepa` checkpoint (`pusht_lewm` or `pusht_hjepa_l2`, seeds `42/43/44`), skips training, and downloads only the 16 MB validation HDF5 (`PUSHT_VAL_ONLY=1`).
- With `DOWNLOAD_UPSTREAM_CONV_BASELINE = True` (default), Stage 6 automatically pulls the official upstream `conv` checkpoint for side-by-side comparison in `foveation_comparison.png` and `latent_xray.png`.

## Recommended Colab GPUs

| Colab GPU | VRAM | Precision | Est. Push-T `10`-Epoch + Eval | Best For |
| :--- | :---: | :---: | :---: | :--- |
| **A100** *(Recommended for full Push-T)* | 40 / 80 GB | `bf16-mixed` + TF32 | ~8–11 hrs (`full`) / ~2–3 hrs (`5k`) | Original full Push-T (`quentinll/lewm-pusht`) & fast multi-arm runs |
| **L4** *(Recommended for `5k` / eval)* | 24 GB | `bf16-mixed` + TF32 | ~4.5–6 hrs (`5k`) | Best Compute-Unit efficiency for `pusht-5k`, FourRoom, or eval-only |
| **T4** | 16 GB | `16-mixed` | ~13–15 hrs (`5k`, timeout risk) | Quick 1-ep smoke tests or `64×64` FourRoom only |

## Google Drive Persistence & Local-SSD Execution

To avoid Google Drive FUSE `fsync`/atomic-rename errors during rapid training and chunked evaluation writes, each notebook:
1. Mounts Google Drive in Cell 1 and sets `DRIVE_PROJECT_DIR = Path("/content/drive/MyDrive/Document/research/foveaJEPA")`.
2. Stores HDF5 datasets on Colab's fast local SSD (`/tmp/hjepa_data`) and runs training/eval in `/content/ckpts` (symlinked from `/tmp/hjepa_data/ckpts`).
3. **Auto-pulls** existing checkpoints, `lightning_resume/`, and `eval_*/chunks/` from `MyDrive/Document/research/foveaJEPA/ckpts/<env>/<model>/seed<seed>/` before starting so disconnected sessions resume cleanly.
4. **Auto-syncs** to Drive on every epoch completion, every 10 eval chunks, and at the end of training, evaluation, and visualizations.
5. *(Optional)* Checks `MyDrive/Document/research/foveaJEPA/datasets/` for pre-cached `*.h5` files and copies them to `/tmp/hjepa_data` before falling back to HuggingFace download.

## Optional Colab Secrets
Add these in Colab's left sidebar (**Secrets** key icon) if needed:
- `GITHUB_TOKEN`: only required if `hanriman/foveaJEPA` is private.
- `HF_TOKEN`: optional HuggingFace token for faster/higher-rate dataset downloads.
