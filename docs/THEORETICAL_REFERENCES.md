# Theoretical References & Literature Mapping

This document indexes the primary theoretical reference for every algorithmic module, model architecture, objective function, solver, and evaluation metric in **FoveaJEPA** (`h_jepa/` and `stable_worldmodel/solver/`), along with explicit notes wherever an implementation adapts or departs from the cited paper.

---

## 1. Component-to-Literature Matrix

### 1.1 FoveaJEPA Extensions (`DePatch`, Level-1 IDM, Telemetry, Visualization)

| File & Symbol | Primary Reference(s) | Core Formulation | Intentional Adaptations / Notes |
| :--- | :--- | :--- | :--- |
| `h_jepa/models/depatch.py`: `_OffsetNet`, `_OffsetNetV2`, `_GridSelfAttention2d` | Chen et al. (2021), *DPT* (`arXiv:2107.14467`, Sec. 3.2); Dai et al. (2017), *DCN* (`arXiv:1703.06211`, Sec. 2.1); Wu & He (2018), *GroupNorm* (`arXiv:1803.08494`); Hendrycks & Gimpel (2016), *GELU* (`arXiv:1606.08415`); Liu et al. (2018), *CoordConv* (`arXiv:1807.03247`); Vaswani et al. (2017), *Transformer* (`arXiv:1706.03762`) | Predicts per-patch $(\delta_x, \delta_y, \delta_{s_x}, \delta_{s_y})$ on the $G \times G$ grid with exact zero-initialized $1\times 1$ head so Step 0 is an identity rigid grid. | `v1` (`_OffsetNet`) uses a stride-$P$ stem + $5\times 5$ patch RF. `v2` (`_OffsetNetV2`) replaces that with a 2-stage sub-patch pyramid stem (`2 → P//2`), concatenated canonical `CoordConv` coordinates, residual $3\times 3$ conv, and a 1-layer 2-head Pre-LN MHSA block (`_GridSelfAttention2d`, via SDPA) so white-background cells can attend globally to agent/object coordinates. |
| `h_jepa/models/depatch.py`: `DeformablePatchEmbed` | Chen et al. (2021), *DPT* (`arXiv:2107.14467`, Sec. 3.2–3.3); Jaderberg et al. (2015), *STN* (`arXiv:1506.02025`, Sec. 3.3); Williams (1983), *Pyramidal Parametrics* (SIGGRAPH 1983); Dosovitskiy et al. (2021), *ViT* (`arXiv:2010.11929`); Peebles & Xie (2023), *DiT* (`arXiv:2212.09748`); Zhang et al. (2023), *ControlNet* (`arXiv:2302.05543`) | Bounded shifts $\Delta c = \Delta_{\max}\tanh(\cdot)$, symmetric log-scale $s = \exp(\ln s_{\max}\tanh(\cdot))$, `float32` cell-centered $K\times K$ bilinear `F.grid_sample(..., align_corners=False)`, trilinear 2× mipmap anti-aliasing, variance-matched HF ViT init ($\sigma = 0.02\sqrt{P_h P_w}/K$, zero bias), zero-init residual `geom_pos_mlp`, and optional `reg_loss` / `scale_balance_loss`. | `v2` sets $K=8$ on $P=14$ (base stride $1.75 < 2.0$), swaps the sharp `log2` hinge at $\text{stride}=2.0$ for a $C^1$ smoothstep blend over $[2.0, 4.0]$ to eliminate the one-sided Step-0 zoom-out bias, bound-normalizes `geom_pos_mlp` inputs to $[-1, 1]$, and adds a soft zero-mean log-scale budget ($\bar{s}_x^2 + \bar{s}_y^2$) to encourage fovea + periphery without fighting multi-scale overlap. |
| `h_jepa/hjepa_utils.py`: `build_hjepa_param_groups`, `hjepa_forward` | Dai et al. (2017), *DCN* (`arXiv:1703.06211`); Zhu et al. (2021), *Deformable DETR* (`arXiv:2010.04159`, Sec. 4.1) | Isolates `offset_net.parameters()` into `level1_depatch_offset` (`0.25×` LR for `v1`, `1.0×` for `v2`) and optionally injects Level-1 `predictor_action_noise_std` during training (`fit`) only. | Follows Deformable DETR's offset group separation (`0.25×` for `v1`, `1.0×` for `v2` alongside exact zero-init `head`). Opt-in predictor action noise leaves IDM targets, L2 macro-actions, and validation metrics clean while widening sharp off-manifold planning basins. |
| `h_jepa/loss.py`: `InverseDynamicsModel`, `InverseDynamicsLoss` | Pathak et al. (2017), *ICM* (`arXiv:1705.05363`, Sec. 2.1, Eq. 2); Lamb et al. (2023), *AC-State* (`arXiv:2207.08229`, Sec. 2); Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`, Sec. 4–5) | $\mathcal{L}_{\text{IDM}} = \mathbb{E}[\|g_\psi(z_t, z_{t+1}) - \mathrm{sg}(a_t)\|_2^2]$ (`concat` or `delta`; `stack` or `mean` action aggregation). | 1-step IDM filters exogenous distractors (Pathak et al., 2017); `idm_action_agg="mean"` averages `frameskip` sub-actions for noisy exploration envs (FourRoom) while `"stack"` matches fine control (Push-T). On Visual AntMaze, Level-1 IDM taps `pixel_embed_1` to prevent proprio shortcutting. |
| `h_jepa/hjepa_utils.py`: `compute_effective_rank` | Roy & Vetterli (2007), *Effective Rank* (EUSIPCO 2007, Def. 1); Garrido et al. (2023), *RankMe* (`arXiv:2210.02885`, Sec. 3, Eq. 1–2) | $\mathrm{RankMe}(Z) = \exp(-\sum_k p_k \log p_k)$, $p_k = \sigma_k(Z)/\|\sigma(Z)\|_1 + \epsilon$ on **uncentered** $Z \in \mathbb{R}^{N\times D}$. | Must be uncentered (mean-centering masks constant-vector collapse $z_i = c + 10^{-4}\varepsilon_i$ as full rank). Finite-sample batch evaluation $(N = B \cdot T)$ exhibits Marchenko-Pastur downward bias when $N \approx D$; compare only at matched $(B, T, D)$. |
| `h_jepa/scripts/viz_depatch.py` & `h_jepa/scripts/probe_latents.py` | Parzen (1962) & Silverman (1986) (Gaussian KDE); Jaderberg et al. (2015) (`align_corners=False`); Alain & Bengio (2017) (`arXiv:1610.01644`); Spearman (1904) (*Am. J. Psychol.* 15(1)) | Disjoint nearest-entity patch partition, canonical-grid-normalized enrichment, `zoom_in_frac`/`zoom_out_frac`, episode-disjoint Ridge `R²`, `H=1..20` open-loop rollout NMSE, and goal-distance Spearman `ρ`. | Entity concentration is auto-gated to FourRoom datasets (`--env-mode auto`). `probe_latents.py` diagnoses representation-vs-optimizer gaps independently of closed-loop MPC. |

---

### 1.2 World Model Architecture & Objectives (`LeJEPA` / `LeWM` / `H-JEPA`)

| File & Symbol | Primary Reference(s) | Core Formulation | Intentional Adaptations / Notes |
| :--- | :--- | :--- | :--- |
| `h_jepa/loss.py`: `SIGReg` | Balestriero & LeCun (2025), *LeJEPA* (`arXiv:2511.08544`, Sec. 3–4); Epps & Pulley (1983), *Biometrika* 70(3) (Eq. 2.1); Maes et al. (2026), *LeWM* (`arXiv:2603.19312`, Sec. 3) | Sketched 1D Epps-Pulley test $T_n = n \int_{-3}^3 |\hat{\phi}_n(t) - e^{-t^2/2}|^2 e^{-t^2/2} dt$ via 17-knot trapezoidal quadrature over $M=1024$ unit directions. | Executes in `float32` (AMP-safe under `16-mixed`/`bf16`), broadcasts `A` from rank 0, and uses a single coalesced `torch.no_grad()` `all_reduce` + straight-through estimator for exact global-batch gradients with zero `c10d::allreduce_` autograd warnings. Because $T_n$ scales by global batch size $n$, keep batch size matched across compared arms. |
| `h_jepa/loss.py`: `init_module_weights` | Dosovitskiy et al. (2021), *ViT* (`arXiv:2010.11929`); Touvron et al. (2021), *DeiT* (`arXiv:2012.12877`) | Truncated normal weight init ($\sigma = 0.02$), zero bias. | Standard ViT linear initialization. |
| `h_jepa/models/jepa.py`: `JEPA`, `ProjectedEncoder`, `FusionEncoder`, `ProjectedPredictor` | LeCun (2022), *A Path Towards Autonomous Machine Intelligence*; Assran et al. (2023), *I-JEPA* (`arXiv:2301.08243`); Maes et al. (2026), *LeWM* (`arXiv:2603.19312`); Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`) | Single-level action-conditioned latent world model: observation encoder + projector, action embedder/encoder + FIFO prior queue, causal predictor, `parallel_unroll`, autoregressive `rollout`, MSE planning `criterion`. | Exposes `pre_proj_0` and `latent_action_0` alongside `embed_0` / `action_0` for aligned RankMe telemetry and multi-level IDM. |
| `h_jepa/models/hjepa.py`: `HJEPA` | Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`, Sec. 3) | Compositional temporal hierarchy $s_t^{(l)} = \mathrm{Enc}_l(s^{(l-1)}_{t\cdot\tau : t\cdot\tau + w})$ with sparse Level-1 encoding and synchronized per-level random cropping. | Numerically identical to dense Level-1 encoding when `window_size < stride`. |
| `h_jepa/models/module.py` & `h_jepa/models/predictors/predictors.py`: `modulate`, `ConditionalBlock`, `ARPredictor`, `CausalTransformerPredictor`, `Attention`, `Embedder`, `CLSDecoder` | Vaswani et al. (2017), *Transformer* (`arXiv:1706.03762`); Xiong et al. (2020), *Pre-LN* (`arXiv:2002.04745`); Peebles & Xie (2023), *DiT AdaLN-Zero* (`arXiv:2212.09748`, Sec. 3); Zhou et al. (2024), *DINO-WM* (`arXiv:2411.04983`); Dao et al. (2022), *FlashAttention / SDPA* (`arXiv:2205.14135`); Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`) | Action-conditioned causal Transformers via AdaLN-Zero (`x * (1 + scale) + shift`, zero-init residual gates), Conv1d+MLP action embedder (`Embedder`), and cross-attention `CLSDecoder`. | Note: upstream H-JEPA `ConditionalBlock` retains a LayerNorm inside both the block (`norm1`/`norm2`) and sub-modules (`attn.norm`/`mlp.net[0]`); preserved verbatim for upstream checkpoint/baseline parity. |
| `h_jepa/models/encoders/{hf_vit,seq_encoder,encoders,build_encoder}.py` | Dosovitskiy et al. (2021), *ViT* (`arXiv:2010.11929`); Chen et al. (2021), *DPT* (`arXiv:2107.14467`); Zhou et al. (2024), *DINO-WM* (`arXiv:2411.04983`); Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`) | Level-1 ViT (`conv`/`depatch`), Level-2+ `ResidualLatentMLP`, Transformer `[CLS]` `SequenceEncoder`, and `SequenceMLPEncoder`. | Standard H-JEPA encoder registry with FoveaJEPA `patch_type="depatch"` extension. |
| `h_jepa/main_hjepa.py`: `GradClipModule`, `run` | Pascanu et al. (2013), *Gradient Clipping* (`arXiv:1211.5063`); Loshchilov & Hutter (2019), *AdamW* (`arXiv:1711.05101`); Loshchilov & Hutter (2017), *SGDR / Cosine Annealing* (`arXiv:1608.03983`); Goyal et al. (2017), *Linear Warmup* (`arXiv:1706.02677`) | End-to-end Lightning/SPT training loop with unified per-level gradient clipping (`level1` + `level1_depatch_offset` share one clip budget), seeded train/val loaders, and step-level scheduler when `warmup_ratio` is set. | Fixes upstream DROID `interval="epoch"` warmup bug and unseeded validation shuffling. |

---

### 1.3 Planning Solvers, Probing, and Offline Trajectory Metrics

| File & Symbol | Primary Reference(s) | Core Formulation | Intentional Adaptations / Notes |
| :--- | :--- | :--- | :--- |
| `stable_worldmodel/solver/gd.py`: `GradientSolver` | Mayne et al. (2000), *Constrained MPC* (*Automatica* 36(6)); Bharadhwaj et al. (2020), *Gradient-Based MPC* (`arXiv:2005.05270`); Zhou et al. (2024), *DINO-WM* (`arXiv:2411.04983`); Maes et al. (2026), *LeWM* (`arXiv:2603.19312`); Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`, Sec. 3.3) | Multi-start AdamW gradient descent through differentiable latent rollouts, FIFO latent-action prior initialization & quantile/sigma clipping (or opt-in `action_manifold_proj="layernorm"` affine-ellipsoid retraction for Level `> 1`), relative-delta early stopping. | Upstream H-JEPA planner preserved verbatim when `action_manifold_proj=None` (default). Opt-in `"layernorm"` retracts Level `>= 2` actions onto `SequenceEncoder.final_ln` via $(y - b)/w \mapsto \text{LN}(\cdot)$ instead of per-coordinate box corners. |
| `stable_worldmodel/solver/solver.py`: `decreasing_horizon_schedule`, `get_planning_horizon` | Mayne et al. (2000), *Automatica* 36(6) (shrinking-horizon MPC); Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`, Sec. 3.3) | Monotone decreasing planning horizon over evaluation budget. | Exact upstream schedule. |
| `h_jepa/hierarchical_solver.py`: `HierarchicalSolver`, `LevelCostModel` | Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`, Sec. 3.3) | Top-down subgoal generation ($N \to 1$), cross-level latent state & macro-action cost projection, terminal goal anchoring, horizon-1 upper skip, and `get_action_manifold_norm()` hook. | Upstream hierarchical planner preserved verbatim under default settings. |
| `h_jepa/traj_metrics.py` & `h_jepa/droid_eval.py`: `discrete_frechet`, `frechet_skill_over_floor`, `cumulative_delta`, `clip_metrics` | Eiter & Mannila (1994), *Computing Discrete Fréchet Distance* (TU Wien Tech. Rep. CD-TR 94/64, Alg. 1); Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`, Sec. 5 / Fig. 9b) | DP discrete Fréchet distance $d_F(P, Q)$ on cumulative 3D end-effector paths, normalized skill over zero-motion floor $(F_{\text{floor}} - F_{\text{model}})/F_{\text{floor}}$, and cumulative L1 ATE. | Numerics frozen verbatim to match published DROID benchmarks. |
| `h_jepa/droid_data.py`: `poses_to_diffs` | Murray, Li & Sastry (1994), *A Mathematical Introduction to Robotic Manipulation* ($\mathrm{SO}(3)$ relative rotation); Khazatsky et al. (2024), *DROID* (`arXiv:2403.12945`) | Relative orientation delta $\Delta R_t = R_{t+1} R_t^\top \mapsto \text{Euler}(\text{xyz})$ plus Cartesian and gripper differences. | Exact upstream DROID preprocessing. |
| `h_jepa/final_probing_decoding_eval.py` & `h_jepa/models/probers.py` | Alain & Bengio (2017), *Understanding Intermediate Layers Using Linear Classifier Probes* (`arXiv:1610.01644`); Zhang et al. (2026), *H-JEPA* (`arXiv:2610.06805`, Sec. 4) | Frozen-backbone 2-layer MLP state probes evaluated by macro-NMSE $\frac{1}{D}\sum_{d=1}^D \mathrm{MSE}_d / \mathrm{Var}_d$ and frozen-backbone `CLSDecoder` pixel MSE. | Exact upstream probing/decoding protocol. |

---

## 2. Bibliography (BibTeX)

```bibtex
@article{zhang2026hjepa,
  title   = {{H-JEPA}: End-to-End Learning of Hierarchical World Models for Visual Planning},
  author  = {Zhang, Wancong and Terver, Basile and Rabbat, Mike and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint arXiv:2610.06805},
  year    = {2026}
}

@article{maes2026lewm,
  title   = {{LeWorldModel}: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author  = {Maes, Lucas and L{\'e}ger, Quentin and Balestriero, Randall and LeCun, Yann},
  journal = {arXiv preprint arXiv:2603.19312},
  year    = {2026}
}

@article{balestriero2025lejepa,
  title   = {{LeJEPA}: Provable and Scalable Self-Supervised Learning Without the Heuristics},
  author  = {Balestriero, Randall and LeCun, Yann},
  journal = {arXiv preprint arXiv:2511.08544},
  year    = {2025}
}

@inproceedings{chen2021dpt,
  title     = {{DPT}: Deformable Patch-based Transformer for Visual Recognition},
  author    = {Chen, Zhiyang and Zhu, Yousong and Zhao, Chaoyang and Hu, Guosheng and Zeng, Wei and Wang, Jinqiao and Tang, Ming},
  booktitle = {Proceedings of the 29th ACM International Conference on Multimedia (ACM MM)},
  note      = {arXiv:2107.14467},
  year      = {2021}
}

@inproceedings{garrido2023rankme,
  title     = {{RankMe}: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank},
  author    = {Garrido, Quentin and Balestriero, Randall and Najman, Laurent and LeCun, Yann},
  booktitle = {International Conference on Machine Learning (ICML)},
  note      = {arXiv:2210.02885},
  year      = {2023}
}

@inproceedings{roy2007erank,
  title     = {The Effective Rank: A Measure of Effective Dimensionality},
  author    = {Roy, Olivier and Vetterli, Martin},
  booktitle = {European Signal Processing Conference (EUSIPCO)},
  year      = {2007}
}

@inproceedings{pathak2017icm,
  title     = {Curiosity-driven Exploration by Self-supervised Prediction},
  author    = {Pathak, Deepak and Agrawal, Pulkit and Efros, Alexei A. and Darrell, Trevor},
  booktitle = {International Conference on Machine Learning (ICML)},
  note      = {arXiv:1705.05363},
  year      = {2017}
}

@article{lamb2023acstate,
  title   = {Guaranteed Discovery of Control-Endogenous Latent States with Multi-Step Inverse Models},
  author  = {Lamb, Alex and Islam, Riashat and Efroni, Yonathan and Didolkar, Aniket and Misra, Dipendra and Foster, Dylan and Molu, Lekan and Chari, Rajan and Krishnamurthy, Akshay and Langford, John},
  journal = {Transactions on Machine Learning Research (TMLR)},
  note    = {arXiv:2207.08229},
  year    = {2023}
}

@article{epps1983normality,
  title   = {A Test for Normality Based on the Empirical Characteristic Function},
  author  = {Epps, T. W. and Pulley, Lawrence B.},
  journal = {Biometrika},
  volume  = {70},
  number  = {3},
  pages   = {723--726},
  year    = {1983}
}

@inproceedings{jaderberg2015stn,
  title     = {Spatial Transformer Networks},
  author    = {Jaderberg, Max and Simonyan, Karen and Zisserman, Andrew and Kavukcuoglu, Koray},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  note      = {arXiv:1506.02025},
  year      = {2015}
}

@inproceedings{dai2017dcn,
  title     = {Deformable Convolutional Networks},
  author    = {Dai, Jifeng and Qi, Haozhi and Xiong, Yuwen and Li, Yi and Zhang, Guodong and Hu, Han and Wei, Yichen},
  booktitle = {IEEE International Conference on Computer Vision (ICCV)},
  note      = {arXiv:1703.06211},
  year      = {2017}
}

@inproceedings{zhu2021deformabledetr,
  title     = {Deformable {DETR}: Deformable Transformers for End-to-End Object Detection},
  author    = {Zhu, Xizhou and Su, Weijie and Lu, Lewei and Li, Bin and Wang, Xiaogang and Dai, Jifeng},
  booktitle = {International Conference on Learning Representations (ICLR)},
  note      = {arXiv:2010.04159},
  year      = {2021}
}

@inproceedings{williams1983pyramidal,
  title     = {Pyramidal Parametrics},
  author    = {Williams, Lance},
  booktitle = {Proceedings of SIGGRAPH},
  pages     = {1--11},
  year      = {1983}
}

@inproceedings{dosovitskiy2021vit,
  title     = {An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
  author    = {Dosovitskiy, Alexey and Beyer, Lucas and Kolesnikov, Alexander and Weissenborn, Dirk and Zhai, Xiaohua and Unterthiner, Thomas and Dehghani, Mostafa and Minderer, Matthias and Heigold, Georg and Gelly, Sylvain and Uszkoreit, Jakob and Houlsby, Neil},
  booktitle = {International Conference on Learning Representations (ICLR)},
  note      = {arXiv:2010.11929},
  year      = {2021}
}

@inproceedings{peebles2023dit,
  title     = {Scalable Diffusion Models with Transformers},
  author    = {Peebles, William and Xie, Saining},
  booktitle = {IEEE/CVF International Conference on Computer Vision (ICCV)},
  note      = {arXiv:2212.09748},
  year      = {2023}
}

@article{zhou2024dinowm,
  title   = {{DINO-WM}: World Models on Pre-trained Visual Features enable Zero-shot Planning},
  author  = {Zhou, Gaoyue and Pan, Hengkai and LeCun, Yann and Pinto, Lerrel},
  journal = {arXiv preprint arXiv:2411.04983},
  year    = {2024}
}

@techreport{eiter1994frechet,
  title       = {Computing Discrete Fr{\'e}chet Distance},
  author      = {Eiter, Thomas and Mannila, Heikki},
  institution = {Technische Universit{\"a}t Wien},
  number      = {CD-TR 94/64},
  year        = {1994}
}

@article{mayne2000mpc,
  title   = {Constrained Model Predictive Control: Stability and Optimality},
  author  = {Mayne, David Q. and Rawlings, James B. and Rao, Christopher V. and Scokaert, Pierre O. M.},
  journal = {Automatica},
  volume  = {36},
  number  = {6},
  pages   = {789--814},
  year    = {2000}
}

@inproceedings{liu2018coordconv,
  title     = {An Intriguing Failing of Convolutional Neural Networks and the {CoordConv} Solution},
  author    = {Liu, Rosanne and Lehman, Joel and Molino, Piero and Petroski Such, Felipe and Frank, Eric and Sergeev, Alex and Yosinski, Jason},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  note      = {arXiv:1807.03247},
  year      = {2018}
}

@article{spearman1904proof,
  title   = {The Proof and Measurement of Association between Two Things},
  author  = {Spearman, Charles},
  journal = {The American Journal of Psychology},
  volume  = {15},
  number  = {1},
  pages   = {72--101},
  year    = {1904}
}
```
