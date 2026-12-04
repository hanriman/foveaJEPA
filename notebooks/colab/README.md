# Google Colab Notebooks for FoveaJEPA

Eight self-contained notebooks configured for single-GPU **Google Colab** (`L4 24 GB` or `A100 40/80 GB`) with automatic Google Drive persistence under `/content/drive/MyDrive/Document/research/foveaJEPA`:

| Notebook | Dataset (HuggingFace) | Model | Eval Planner | Default Epochs |
| :--- | :--- | :--- | :--- | :---: |
| [pusht_lewm_l1.ipynb](pusht_lewm_l1.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `pusht_lewm` (`L=1`) | `pusht_flat` | `10` |
| [pusht_hjepa_l2.ipynb](pusht_hjepa_l2.ipynb) | [`Hanifanrn/pusht-5k`](https://huggingface.co/datasets/Hanifanrn/pusht-5k) | `pusht_hjepa_l2` (`L=2`) | `pusht_l2` | `9` |
| [fourroom_lewm_l1.ipynb](fourroom_lewm_l1.ipynb) | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (~4.3 GB) | `fourroom_lewm` (`L=1`) | `fourroom_flat` | `10` |
| [fourroom_hjepa_l2.ipynb](fourroom_hjepa_l2.ipynb) | [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) (~4.3 GB) | `fourroom_hjepa_l2` (`L=2`) | `fourroom_l2` | `7` |
| [antmaze_lewm_l1.ipynb](antmaze_lewm_l1.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_lewm` (`L=1`) | `ant_flat` | `7` |
| [antmaze_hjepa_l2.ipynb](antmaze_hjepa_l2.ipynb) | [`Hanifanrn/antmaze-10k`](https://huggingface.co/datasets/Hanifanrn/antmaze-10k) | `ant_hjepa_l2` (`L=2`) | `ant_l2` | `5` |
| [cube_lewm_l1.ipynb](cube_lewm_l1.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) (46.2 GB archive) | `cube_lewm` (`L=1`) | `cube_flat` | `10` |
| [cube_hjepa_l2.ipynb](cube_hjepa_l2.ipynb) | [`quentinll/lewm-cube`](https://huggingface.co/datasets/quentinll/lewm-cube) (46.2 GB archive) | `cube_hjepa_l2` (`L=2`) | `cube_l2` | `8` |

## Recommended Colab GPUs

| Colab GPU | VRAM | Precision | Est. Push-T `10`-Epoch + Eval | Best For |
| :--- | :---: | :---: | :---: | :--- |
| **L4** *(Recommended)* | 24 GB | `bf16-mixed` + TF32 | ~4.5–6 hrs | Best Compute-Unit efficiency for 10-epoch runs & ablations |
| **A100** | 40 / 80 GB | `bf16-mixed` + TF32 | ~2–3 hrs *(20 ep in ~4–6 hrs)* | Fast turnaround & 20-epoch `pusht-5k` step-parity runs |
| **T4** | 16 GB | `16-mixed` | ~13–15 hrs *(timeout risk)* | Quick 1-ep smoke tests or `64×64` FourRoom only |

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
