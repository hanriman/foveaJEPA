# Paper-reported results

These are the results reported in the [H-JEPA paper](https://arxiv.org/abs/2610.06805),
transcribed from the original repository README. They are reference values for reproduction,
not measurements from a new validation run.

## Depth comparison (Figure 6)

[Reproduction instructions](../README.md#35-depth-comparison-figure-6).

Planning success rate (%), mean ± standard error over model seeds 42, 43, 44,
with the planner seed paired to the model seed. Each environment uses 50 fixed start/goal tasks.
LeWM uses flat planning; H-JEPA and HWM use the planner matching their model depth.
The numbers in the column headings indicate model depth.

| | LeWM | H-JEPA 2 | H-JEPA 3 | H-JEPA 4 | HWM 2 | HWM 3 | HWM 4 |
|---|---|---|---|---|---|---|---|
| Visual AntMaze | 18.0 ± 3.5 | 39.3 ± 3.7 | 73.3 ± 3.5 | 67.3 ± 2.4 | 34.0 ± 1.2 | 38.7 ± 3.5 | 14.0 ± 2.0 |
| FourRoom Distractors | 40.7 ± 6.8 | 81.3 ± 6.7 | 96.0 ± 1.1 | 88.0 ± 2.3 | 75.3 ± 3.3 | 99.3 ± 0.7 | 92.7 ± 4.4 |
| OGBench Cube | 32.0 ± 6.1 | 47.3 ± 2.7 | 60.0 ± 5.0 | 62.7 ± 2.4 | 46.7 ± 2.9 | 53.3 ± 5.2 | 34.0 ± 3.1 |
| Push-T | 40.0 ± 2.3 | 45.3 ± 1.3 | 17.3 ± 3.5 | 0.7 ± 0.7 | 42.0 ± 6.4 | 12.0 ± 2.0 | 0.0 ± 0.0 |


## Cost ladder (Tables 1 and 9)

[Reproduction instructions](../README.md#36-cost-ladder-tables-1-and-9).

Planning success rate (%), mean ± standard error over model seeds 42, 43, 44,
with paired planner seeds and the same 50 fixed tasks per environment.
All entries use level-1 planning. Native L1 measures cost in the level-1 latent space;
L2/L3/L4 cost projects predictions and the goal into the corresponding upper latent space.
Blank cells indicate a cost level above the model's depth.

| | Model | Native L1 | L2 cost | L3 cost | L4 cost |
|---|---|---|---|---|---|
| Visual AntMaze | 2 levels | 23.3 ± 3.3 | 31.3 ± 2.7 | | |
| | 3 levels | 16.7 ± 1.8 | 20.7 ± 4.8 | 22.0 ± 2.3 | |
| | 4 levels | 10.0 ± 0.0 | 20.7 ± 1.8 | 21.3 ± 4.7 | 26.7 ± 2.9 |
| FourRoom Distractors | 2 levels | 9.3 ± 0.7 | 38.7 ± 6.6 | | |
| | 3 levels | 43.3 ± 8.7 | 65.3 ± 5.5 | 71.3 ± 4.1 | |
| | 4 levels | 68.7 ± 4.7 | 72.0 ± 3.1 | 66.0 ± 3.1 | 70.7 ± 2.7 |
| OGBench Cube | 2 levels | 24.0 ± 1.2 | 13.3 ± 0.7 | | |
| | 3 levels | 24.7 ± 1.3 | 28.0 ± 4.2 | 14.0 ± 3.5 | |
| | 4 levels | 26.7 ± 2.7 | 25.3 ± 2.4 | 12.0 ± 2.0 | 12.0 ± 2.3 |
| Push-T | 2 levels | 36.7 ± 1.8 | 38.0 ± 3.1 | | |
| | 3 levels | 30.7 ± 1.8 | 28.0 ± 4.0 | 24.7 ± 4.1 | |
| | 4 levels | 1.3 ± 0.7 | 1.3 ± 0.7 | 0.7 ± 0.7 | 1.3 ± 1.3 |

## DROID planning (Figure 9b)

[Reproduction instructions](../README.md#44-planning-evaluation).

Open-loop planning on 16 DROID evaluation clips at 5 fps, using the released epoch-100 checkpoints.
Fréchet fidelity (%) is reported as mean ± standard error over training seeds 1, 1000, 10000;
each training seed's result is first averaged over planner seeds 1, 2, 3.

| Model | Fréchet fidelity (%) |
|---|---|
| LeWM + IDM | 33.57 ± 1.52 |
| HWM | 35.65 ± 2.22 |
| H-JEPA | 38.42 ± 0.94 |

Fréchet fidelity is `1 − F(planned, expert) / F(zero motion, expert)`, where `F` is the discrete
Fréchet distance between cumulative xyz end-effector paths. The metric is computed per clip and
averaged over the 16 clips. Zero motion scores 0%, an exact path match scores 100%, and negative
values indicate worse fidelity than zero motion. This is an offline path metric, not closed-loop task success.
The `frechet/skill_mean` column in `eval.csv` stores the unscaled value; multiply by 100 for this table.

This table covers the three models evaluated by `scripts/eval_droid.sh`; it does not include
the no-IDM LeWM bar or the compute sweep in Figure 9(c).

---

## FoveaJEPA Empirical Results (`DePatch v1`, Seed 42)

> **Audit Notice:** See [docs/AUDIT_REPORT.md](AUDIT_REPORT.md) for critical caveats on the `DePatch v1` Seed-42 tables below (Push-T 5k under-training, missing multi-GPU `sync_batchnorm`, `probe_latents.py` LOO-CV / small-test-episode effects, and near-zero v1 spatial foveation).

All runs below used Kaggle `T4 x2` DDP (`GLOBAL_BATCH_SIZE = 128`, exact paper epochs & 50-task eval), offline `probe_latents.py` on held-out validation episodes, and `viz_depatch.py`.

### Push-T 5k (`Hanifanrn/pusht-5k`) — 6-Arm L1 & L2 Comparison

| Arm | Level-1 `agent_xy` R² | Level-1 `block_xy` R² | Level-1 `block_ori` R² | L1 `H=15` Rollout NMSE | L2 `H=8` NMSE (GT / SHUF) | 50-Task Planning Eval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L1_conv` (`λ=0`) | `0.181` | `0.745` | `-0.328` | `1.412` | — | `0.0%` |
| `L1_conv_idm` (`λ=1`) | `0.985` | `0.728` | `-0.608` | `1.574` | — | `4.0%` |
| **`L1_depatch_idm` (`λ=1`, v1)** | **`0.995`** | **`0.920`** | **`+0.653`** | **`0.908`** | — | **`30.0%`** |
| `L2_conv` (`λ=0`) | `0.565` | `0.650` | `-0.880` | `1.700` | `1.760 / 1.736` | `0.0%` (`eval_l2`) |
| `L2_depatch` (`λ=0`, v1) | `0.422` | `0.803` | **`+0.781`** | `1.711` | `1.150 / 1.360` | `0.0%` (`eval_l2`) |
| **`L2_depatch_idm` (`λ=1`, v1)** | `0.978` (`0.987` pre) | `0.866` (`0.913` pre) | `+0.637` (`0.724` pre) | `0.949` | **`0.947 / 1.428`** | `0.0%` (`eval_l2`; `0/10` local `eval_flat`) |

Key findings on Push-T:
- **Double dissociation (`DePatch` + `IDM`):** `Conv+IDM` recovers `agent_xy` (`0.985`) but fails on T-block pose (`block_ori = -0.608`, `4.0%`). `DePatch` alone captures `block_ori` (`+0.781`) via content-adaptive multi-scale overlap (`+1.03 R²` in zero-retraining component ablation), and pairing **`DePatch + IDM`** captures both simultaneously (`agent_xy=0.995`, `block_xy=0.920`, `block_ori=+0.653`) to jump `0% → 30.0%` at Level 1.
- **Why L2 Push-T scored `0.0%`:** Under 9 joint epochs, `z2` drops `block_ori` (`0.603 → 0.079` on probing episodes) and `GradientSolver` box clamping lets 31.8% of planned `a2` coordinates escape into off-manifold corners (`nn_to_queue = 0.608` vs `0.038`; fixed cleanly by opt-in `action_manifold_proj="layernorm"` which brings `nn_to_queue` back to `0.076` locally), while joint L2 training degraded Level 1 rollout error by `+53–56%` (`0/10` local `eval_flat`).

### FourRoom Distractors (`fourroom_tp35_d1`, L1 `horizon=23`)

| Arm (10 epochs) | Ridge `xy` R² | Ridge `distractor0_xy` R² *(lower = less distracted)* | `H=20` Rollout NMSE | `xy` Spearman `ρ` (`Δt=15 / 75`) | 50-Task Planning Eval |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `conv` (`λ=0`) | `0.980` | `0.927` | `0.731` | `0.743 / 0.684` | **`46.0%`** (`23/50`) |
| `depatch` (`λ=0`, v1) | `0.987` | `0.872` | `0.383` | `0.865 / 0.700` | `24.0%` (`12/50`) |
| **`depatch_idm` (`λ=1`, v1)** | **`0.988`** | **`0.398`** (`-57%`) | **`0.256`** (`2.9×` better) | **`0.891 / 0.601`** | `20.0%` (`10/50`) |

Key findings on FourRoom (the FourRoom paradox):
- **`depatch_idm` beats `conv` on every representation and dynamics metric** (cutting blue-distractor leakage `0.927 → 0.398` and open-loop `H=20` rollout NMSE `0.731 → 0.256`), yet scores lower under long-horizon (`H=23`) flat GD because sharp teacher-forced dynamics form a narrow "inverted crater" cost basin (`‖∂C/∂a‖ = 16.1–17.5` at GT vs. `6.5–7.8` off-manifold). On short horizons (`cos_3step`), `depatch_idm` outperforms `conv` by `2.6–3.8×`.
- Across all 5 trained `DePatch v1` checkpoints, `zoom_in_frac == 0.0%` (`scale` stayed strictly `>= 1.0`) due to the `eff_stride = 2.0` Step-0 mipmap kink and small `5×5` RF — directly motivating **`DePatch v2`** (`K = 8`, `C¹` smoothstep AA, `CoordConv + 2-head grid MHSA`, normalized `geom_pos_mlp`, `0.01` zero-mean log-scale budget) and opt-in `predictor_action_noise_std`.
