# Hierarchical JEPA: Architecture Overview

This document covers the two entry points for working with the hierarchical world model:
- **Training**: `main_hjepa.py`
- **Planning eval**: `eval.py` → `planning_eval.py` / `droid_eval.py` → `hierarchical_solver.py`

---

## 1. Dataloader

### Dataset

`swm.data.HDF5Dataset` loads pre-collected trajectories from HDF5 files. Each sample is a **clip** — a short window of consecutive frames sampled at a given frameskip.

The dataset is configured per-level. It returns a single level-1 stream long
enough for the top level, and the model constructs higher levels internally. For a
2-level model on PushT with level-2 stride 3:

| Level | Frameskip | Kernel size | Clip length (`num_steps`) |
|-------|-----------|-------------|---------------------------|
| 1     | 25 real steps per frame | 1 | 4 frames (history 3 + pred 1) |
| 2     | 75 real steps per frame (= 25 × stride 3) | 1 or more | 4 frames |

The dataset span is computed from the highest loaded level by recursively
expanding `num_steps` through each upper level's `frameskip`/`stride` and
`window_size`. This ensures state chunks at higher levels are fully populated;
action chunks may still be zero-padded by the model.

### Batch keys

The dataloader initially outputs only level-1 keys for each column in
`keys_to_load`:

```
pixels_level1   : (B, T1, C, H, W)   — raw RGB, ImageNet-normalized, resized to img_size
action_level1   : (B, T1, act_dim * frameskip1)   — actions stacked over frameskip
proprio_level1  : (B, T1, proprio_dim)  — z-score normalized (if loaded)
state_level1    : (B, T1, state_dim)    — z-score normalized (if loaded)
```

`T1` may be longer than the level-1 training target length because it must
contain enough lower-level states to construct all higher-level windows. After
model-side chunking, `encode_hierarchical` adds higher-level
state targets. If `levelN.window_size > 1`, non-action targets are chunked:

```
pixels_levelN   : (B, T, K, C, H, W)
proprio_levelN  : (B, T, K, proprio_dim)
state_levelN    : (B, T, K, state_dim)
```

where `K = levelN.window_size`. The learned state/action embeddings remain unchunked at the higher level:

```
embed_N  : (B, T, D)
action_N : (B, T, A)
```

**Image preprocessing**: `ToImage` + `Resize(img_size)` + ImageNet mean/std normalization, applied to all `pixels_*` columns.

**Action stacking (level 1)**: because the dataset skips 5 real steps between observations, the `frameskip` actions taken in between are concatenated, so the level-1 action vector has dimension `frameskip × raw_action_dim`.

**Action encoding (level 2+)**: an `action_encoder` (a small sequence encoder) compresses a chunk of lower-level action embeddings into a fixed-size latent action, the macro-action the level's planner optimizes. In model-side chunking, action chunks have length `levelN.stride`, independent of `levelN.window_size`.

**Non-pixel columns** are z-score normalized using per-column mean/std computed on the training set.

---

## 2. HJEPA: Model and Training Forward Pass

### Model structure

`HJEPA` is a thin `nn.ModuleList` container for N independent `JEPA` modules. Each `JEPA` has:

- **Encoder**: maps observations → latent vector. The encoder owns its projection head as `encoder.projector`.
  - Level 1 without proprio: ViT applied to raw pixels → CLS token → `encoder.projector` → `embed_dim`.
  - Level 1 with proprio: `encoder.pixel_encoder` maps pixels to `pixel_embed`, `encoder.proprio_encoder` maps proprio to `proprio_embed`, then `encoder.projector(concat(pixel_embed, proprio_embed))` produces `embed`.
  - Level 2+: a latent encoder applied to lower-level embeddings. With `window_size=1`, this can be a pointwise latent MLP. With `window_size>1`, it can be a sequence encoder that pools a lower-level temporal window into one abstract embedding. If proprio is enabled at that level, the pixel/proprio streams consume `pixel_embed_{level-1}` and `proprio_embed_{level-1}`.
- **Action Encoder** (level 2+; identity at level 1): sequence encoder compressing a chunk of lower-level action embeddings into one latent action.
- **Action Embed**: small MLP that maps the level's actions (raw action blocks at level 1, latent actions above) → the predictor's action embedding.
- **Predictor**: `ProjectedPredictor`, where the base `ARPredictor` Transformer predicts in its hidden output space and `predictor.projector` maps the result to `embed_dim`.

### How the hierarchy is defined

The hierarchy is **temporal**: each level operates at a coarser timescale.

```
Level 1: frameskip = dataset.level1.frameskip  (set in dataset config)
Level N: frameskip = level(N-1).frameskip × levelN.stride
Level N state window length = levelN.window_size
```

Level 2's encoder takes as input the **embedding produced by level 1's encoder** — not raw pixels. The hierarchy is compositional:

```
s1_t = Enc1(o_t)
s2_T = Enc2(s1_{T·stride : T·stride + window_size})
```

To get a level-2 embedding, the model first runs the level-1 encoder, then feeds the result into the level-2 encoder.

For action alignment, the first lower-level action in upper chunk `T` starts at the last lower-level state in that state chunk:

```
state chunk  : s[start], ..., s[start + window_size - 1]
action chunk : a[start + window_size - 1], ..., length levelN.stride
```

State chunks are required to be full windows in the current training path. Action chunks may be zero-padded near the end.

### `encode_hierarchical`

The training-time encode. The dataset returns only a long `level1` stream
(`pixels_level1`, `action_level1`, targets); `encode_hierarchical` lifts it through
every level in sequence:

```python
embed_1 = JEPA[1].encode(pixels)    # level 1: raw pixels (sparse or dense, see below)
embed_2 = JEPA[2].encode(embed_1)   # level 2: chunks of level-1 embeddings
# ... and so on up to level N
```

Each higher level encodes the previous level's `embed_{N-1}` and `action_{N-1}` with
`chunk_temporal_inputs=True`, so its `JEPA.encode` does the constant-stride
chunking/subsampling. If a higher level has proprio enabled, it instead takes the
previous level's `pixel_embed_{N-1}` and `proprio_embed_{N-1}` streams into its fusion
encoder. The output holds `embed_1..embed_N` (`(B, T, D)` each), `action_1..action_N`,
`pixel_embed_N` / `proprio_embed_N` for proprio-enabled levels, and the chunked state
targets (`pixels_levelN`, `state_levelN`, `proprio_levelN`, ...).

Planning and probing do not use it: they call each level's `JEPA.encode` directly.

Lower levels may be longer than their training target length while constructing
upper levels, so before returning the output, each level's state and action
variables are randomly cropped to:

```
levelN.wm.history_size + levelN.wm.rollout_n
```

The same random time indices are used for all variables at that level. For example, with `level2.stride=3`, `level2.window_size=3`, and target length 4, level 1 is loaded long enough to produce four full level-2 windows, but returned `pixels_level1`, `action_level1`, `embed_1`, and `action_1` are cropped back to length 4.

**Sparse level-1 encoding** (`sparse_level1_encode=True`, the default): the crop
offsets are drawn *before* encoding, and the level-1 encoder runs only on the
frames that some kept step at some level actually reads (each level's crop, plus
the windows those steps expand to at the levels below). The results are scattered
into zero-filled full-length `embed_1` / `pixel_embed_1` / `proprio_embed_1`, so
the higher levels' chunking code is unchanged and the zeros only ever occupy
positions the crop discards. Actions are still encoded on the full stream. This
is numerically identical to encoding every frame (see
`unit_tests/test_sparse_level1_encode.py`) and pays off when `window_size <
stride` leaves gaps between windows: e.g. a 4-level stride-2 window-1 model
encodes ~12 of its 25 level-1 frames. When `window_size >= stride` every frame is
needed and the path degenerates to the dense one.

### `hjepa_forward` (the training step)

After encoding all levels, for each trainable level:

**1. Prediction**

For `rollout_n=1`, the training path keeps the causal teacher-forced one-step objective:

```
context  = emb[:, :history_size]          # (B, H, D)
act_ctx  = act_emb[:, :history_size]      # (B, H, A)
target   = emb[:, 1 : history_size + 1]   # (B, H, D)

pred = JEPA.predict(context, act_ctx)     # (B, H, D)
```

For `rollout_n>1`, the model rolls out autoregressively from the full `history_size` context for `rollout_n` steps, using ground-truth future actions and predicted future embeddings. When `history_size > 1`, it also keeps the teacher-forced one-step loss as an anchor: `teacher_forcing_loss + rollout_loss_weight * rollout_loss`. When `history_size == 1`, the teacher-forced term duplicates the first rollout step, so `pred_loss = rollout_loss_weight * rollout_loss`.

**2. Losses**

| Loss | Description |
|------|-------------|
| `pred_loss` | Teacher-forced one-step MSE for `rollout_n == 1`; for longer rollouts, weighted rollout MSE plus the teacher-forced anchor only when `history_size > 1` |
| `sigreg_loss` | SIGReg regularization: encourages embedding diversity and prevents collapse |
| `teacher_forcing_loss` | One-step teacher-forced MSE anchor |
| `rollout_loss` | Autoregressive full-history rollout MSE, logged when `rollout_n > 1` |

Total loss per level: `pred_loss + sigreg_weight * sigreg_loss`.

Total loss: sum across all trainable levels.

---

## 3. HierarchicalSolver (Planning)

### Overview

`HierarchicalSolver` orchestrates planning across all hierarchy levels. The intuition is:

> The top level plans coarsely (where should I be in 15-step chunks?), and each lower level plans how to get there at finer granularity.

The solver relies on the JEPA models themselves for hierarchy semantics. In
particular, planning reads each upper level's `temporal_stride` and
`temporal_window_size` from the model; eval configs should not duplicate these
as planning fields.

### Setup

```
eval.py
  └─ run_planning_eval
       └─ _build_policy
            └─ build_solver
                 └─ build_hierarchical_solver
                      └─ HierarchicalSolver
                           ├─ level_solvers[1]: GradientSolver  (fine, level-1 model)
                           └─ level_solvers[2]: GradientSolver  (coarse, level-2 model)
```

Each level gets its own gradient-descent solver wrapped in a `LevelCostModel` adapter. The adapter:
- Runs **rollout** in the level's own latent space (using `JEPA.rollout`).
- Computes **state cost** in the *upper* level's space: it encodes the predicted level-N latents through level-(N+1)'s `JEPA.encode(..., chunk_temporal_inputs=True)` before comparing against the subgoal targets.
- Optionally computes **action cost** in the upper level's action-embedding space, controlled by `hierarchical_plan_config.levelN.action_cost_weight` (default `0.0`).

### Planning loop (`HierarchicalSolver.solve`)

Planning proceeds **top-down**, one level at a time:

```
# Precompute embeddings of current obs and goal at all levels
obs_embeddings  = encode_all_levels(obs_pixels)   # embed_1, embed_2, ...
goal_embeddings = encode_all_levels(goal_pixels)

for level in [N, N-1, ..., 1]:
    obs_emb  = obs_embeddings[embed_{level}]
    goal_emb = (top level)    goal_embeddings[embed_{level}]
               (lower levels) subgoal latents from level above

    actions, subgoal_latents = level_solver.solve(obs_emb, goal_emb)

return level_1_actions
```

At the end, `outputs['actions']` contains the level-1 solver's chosen primitive actions.

### Observation and goal encoding

Before planning, `HierarchicalSolver` encodes the current observation and goal
through all hierarchy levels. For level 1 this is just the pixel encoder. For
level 2+, if the upper JEPA has `window_size > 1`, the solver builds a context
window before calling that upper encoder:

- If only one frame is available, repeat that frame until the window has length
  `window_size`.
- If a longer context stream is available, use the latest `window_size` lower
  embeddings so the encoded upper context ends at the most recent observation.
- Store only the last embedding at each level as `embed_{level}` for planning.

Example with one current observation `o_t`, `level2.stride=3`, and
`level2.window_size=3`:

```
level 1 input  : (o_t)
level 1 embed  : (e_t)
level 2 input  : (e_t, e_t, e_t)
level 2 embed  : E_t
```

This is a fallback for planning from a single observation. If the policy later
tracks real recent observations, those real embeddings can fill the higher-level
context window instead of repeating the current one.

### Key design decisions

**Subgoal passing**: the top-level solver predicts a trajectory of coarse latents `(B, T_coarse, D_top)`. A subset (`num_subgoals`) of these are extracted and passed as goals to the level below, effectively converting abstract "where I want to be" into concrete waypoints.

**Cross-level state cost**: level-N rollout produces latents in level-N space. To measure progress toward level-(N+1) subgoals, the adapter feeds the whole predicted lower-level stream into level-(N+1)'s `JEPA.encode` with `chunk_temporal_inputs=True`. The upper JEPA applies its own `temporal_stride` and `temporal_window_size`.

Each level uses an integer `horizon`, and the solver derives one horizon per
solver call from it and the eval budget (flat planning does the same). The
highest level decreases monotonically from its configured horizon to `1`; each
lower level stays at its configured horizon until the next upper level reaches
`1`, then decreases over that remaining suffix. Lower levels can set
`pre_decay_horizon` to override the horizon used before their decay segment
starts; when unset, this defaults to the next upper level's temporal stride.
When an upper level's
resolved planning horizon is `1`, that upper solve is skipped because its
predicted subgoal would not be used. By default, the next lower level then plans
directly to the actual goal embedding in its own latent space. Set
`horizon_one_goal_cost_space: upper` on the skipped upper level's plan config to
instead compare the lower rollout after projection through that upper encoder
against the actual upper-level goal embedding.

For `window_size=1`, this reduces to stride subsampling. With `stride=3`:

```
(s0), (s3), (s6), ...
```

For `window_size=3`, the adapter first prefix-repeats the current context state
so the first upper chunk contains no predictions:

```
lower rollout        : (s0, s1, s2, s3, s4, s5, s6)
prepared upper input : (s0, s0, s0, s1, s2, s3, s4, s5, s6)
upper chunks         : (s0,s0,s0), (s1,s2,s3), (s4,s5,s6)
```

`JEPA.criterion()` drops the first encoded timestep, so cost is applied only to
prediction chunks:

```
Enc(s1,s2,s3), Enc(s4,s5,s6), ...
```

**Cross-level action cost**: lower-level actions can also be projected into the
upper level's action embedding space and compared against the upper solver's
chosen macro-actions. This term is disabled by default:

```
hierarchical_plan_config:
  level1:
    action_cost_weight: 0.0
```

When enabled, level-N candidate actions are first embedded with level N's
`action_embed`, then encoded by level N+1's `action_encoder`, and this pooled
macro-action is compared directly against the upper solver's optimized
macro-action.

For `stride=3`, `window_size=1`:

```
upper plan actions : A0, A1
lower actions      : a0, a1, a2, a3, a4, a5
pooled action cost : mse(A0, enc_upper(embed_lower(a0:a2)))
                   + mse(A1, enc_upper(embed_lower(a3:a5)))
```

For `window_size>1`, action embeddings are padded at the front to stay aligned
with the prefix-repeated state stream. The final projected upper action is
dropped because it points beyond the last encoded upper state.

**Goal anchoring**: if the top-level planner's last predicted state is known to converge toward the true goal, the last subgoal is replaced with the ground-truth goal embedding to prevent drift propagation down the chain.

**Temporal span**: the number of real environment steps spanned by one prediction step at each level:

```
span(1) = action_block
span(N) = span(N-1) × horizon(N-1)
```

For the offline PushT example: `span(1) = 5`, `span(2) = 5 × 15 = 75` real steps.

### Solvers

| Solver | Strategy |
|--------|----------|
| `GradientSolver` | Backpropagate through the differentiable rollout to optimize actions directly |

Each level can use a different solver and budget. The hierarchical eval configs
use separate level-specific settings for horizon, `num_subgoals`, `cost_last_n`,
`intermediate_cost_weight`, and solver-specific optimization parameters.

---

## 4. FoveaJEPA Extensions (`DePatch` + Level-1 IDM)

FoveaJEPA modifies **only** the Level-1 ViT patch stem, Level-1 IDM wiring, optimizer grouping, and training telemetry. The dynamics predictor, SIGReg, upper-level encoders (`l >= 2`), and planners above are untouched.

### 4.1 Deformable Patch Embedding (`models/depatch.py`)

When `patch_type: depatch` is enabled on the Level-1 ViT config (`models/encoders/hf_vit.py:create_hf_vit`), `ViTModel.embeddings.patch_embeddings` is swapped for `DeformablePatchEmbed`, keeping `[CLS]`, `position_embeddings`, all ViT blocks, and the projector intact. Both `depatch_version: v1` (legacy checkpoints) and `depatch_version: v2` are supported:

```
pixel_values (B, 3, H, W)
  ├─► _OffsetNet (v1: stride-P stem + 2x 3x3 convs) or
  │   _OffsetNetV2 (v2: 2-stage sub-patch stem + CoordConv + local 3x3 + 2-head grid MHSA)
  │     └─► float32 bounded (dx, dy, log_sx, log_sy) ─► clamped (cx, cy, hw, hh)
  └─► float32 batched F.grid_sample (grid: [B, G*G, K*K, 2], K=8 in v2 for P=14, align_corners=False)
        └─► projection Linear(3*K*K -> D) [+ optional LayerNorm]
              + zero-init geom_pos_mlp (raw in v1; bound-normalized [-1, 1] in v2)
                └─► patch tokens (B, G*G, D)
```

Key invariants:
- **Step-0 identity & init parity:** Both `_OffsetNet`/`_OffsetNetV2.head` and `geom_pos_mlp[-1]` are exact zero-initialized, `projection` uses variance-matched HF ViT initialization (`std = 0.02 * sqrt(P_h * P_w) / K`, zero bias), and the `K×K` sub-grid is cell-centered in `[-1 + 1/K, 1 - 1/K]`, yielding an exact uniform rigid grid at Step 0.
- **Anti-aliasing & mixed-precision safety:** Coordinate transforms, `F.grid_sample`, and trilinear 2× mipmap anti-aliasing (Williams, 1983) execute in `float32` (portable across CUDA, CPU, and MPS). In `v2`, setting `sample_k=8` on `P=14` lowers Step-0 stride to `1.75 < 2.0` and replaces the sharp `log2` hinge at `eff_stride = 2.0` with a `C^1` smoothstep blend over `[2.0, 4.0]`, eliminating the one-sided zoom-out kink while keeping full zoom-out anti-aliasing.
- **Scale balance budget & optimizer grouping:** `v2` adds an optional per-frame zero-mean log-scale budget (`scale_balance_weight = 0.01`) that penalizes uniform zoom-out while remaining zero under balanced foveation (`s < 1` on foreground, `s > 1` on background). `hjepa_utils.build_hjepa_param_groups` isolates `offset_net.parameters()` into `level1_depatch_offset` with `lr = level1.lr * depatch_offset_lr_mult` (`0.25` default for `v1`, `1.0` default for `v2`), clipped jointly per level when `grad_clip_per_level=true`.
- **Clean serialization:** `DeformablePatchEmbed.__getstate__` and `ProjectedEncoder.__getstate__` strip transient batch caches (`last_patch_boxes`, `last_metrics`, `_last_reg_loss`, `_last_scale_balance_loss`, `last_pre_proj`) so `ModelObjectCallBack`'s `torch.save` never pickles stale batch tensors or autograd graphs.

### 4.2 Level-1 Inverse Dynamics & Opt-In Planning Fixes (`loss.py`, `hjepa_utils.py`, `gd.py`)

`resolve_level_idm_cfg` supports both FoveaJEPA top-level flags (`idm_levels`, `lambda_idm_l1`, `idm_input_mode`, `idm_action_agg`, `idm_hidden_dim`) and upstream DROID per-level fields (`levelN.idm_coeff`, `levelN.idm.hidden_dim`):
- **Action target:** At Level 1, `idm_loss_fn` predicts the raw, synchronously cropped action `output["action_level1"]` aggregated via `aggregate_level1_idm_action`: `"stack"` (`dim = frameskip * action_dim`: `10` on FourRoom/Push-T, `25` on Cube, `40` on AntMaze, `7` on DROID) or `"mean"` (net displacement per Level-1 step for noisy exploration datasets such as FourRoom), rather than the trainable `Embedder` latent `action_1`. At Level `>= 2`, IDM targets the pre-embedder latent macro-action `output["latent_action_N"]` (`dim = action_encoder.output_dim`). Only the target action is detached (`target.detach()`), so `L_idm` backpropagates directly through `z_t, z_{t+1}` → ViT → `DePatch.offset_net`.
- **Proprio-safe feature tap:** On `use_proprio=true` environments (Visual AntMaze), Level-1 IDM taps `output["pixel_embed_1"]` instead of fused `embed_1` so IDM cannot shortcut through proprioception.
- **Opt-in predictor action-noise smoothing (`level1.wm.predictor_action_noise_std`):** When `> 0.0` during `stage == "fit"`, Gaussian noise is added solely to `action_level1` before `jepa.action_embed(...)` for the Level-1 predictor (leaving IDM targets, Level `>= 2` macro-actions, and validation clean) to widen off-manifold GD basins on sharp long-horizon maze tasks.
- **Opt-in Level-`>= 2` manifold retraction (`GradientSolver.action_manifold_proj`):** When set to `"layernorm"` on upper-level solvers (`level > 1`), replaces per-coordinate bounding-box clamping with exact affine-ellipsoid retraction (`(y - b) / w -> final_ln(.)` via `LevelCostModel.get_action_manifold_norm()`), preventing H-JEPA macro-actions from escaping into box corners (`default = None`).
- **Training-only IDM:** `idm_loss_fn` is never called during `JEPA.rollout`, `JEPA.get_cost`, or `HierarchicalSolver.solve`.

### 4.3 Training Telemetry, Probing X-Ray & Foveation Inspection

Every step logs:
- Standard losses: `pred_loss_level1`, `sigreg_loss_level1`, `idm_loss_level1`, optional `depatch_reg_loss_level1` and `depatch_scale_balance_loss_level1`.
- DePatch geometry & gradients: `depatch/mean_shift` (in canonical patch units), `depatch/mean_scale`, `depatch/min_scale`, `depatch/max_scale`, `depatch/zoom_in_frac`, `depatch/zoom_out_frac`, and `train/depatch/offset_grad_norm` (via `DePatchGradNormCallback`).
- Representation rank: Uncentered **RankMe** (Garrido et al., ICML 2023) / Roy & Vetterli (2007) effective rank `erank/pre_proj_level1` (aligned cropped `[CLS]` `H`), `erank/post_proj_pixel_level1` (`pixel_embed_1` when `use_proprio=true`), and `erank/post_proj_level1` (`Z`).
- Post-hoc inspection:
  - `scripts/probe_latents.py` runs a 3-in-1 offline latent X-ray (episode-disjoint Ridge `R²`, `H=1..20` open-loop rollout NMSE, and goal-distance Spearman `ρ`).
  - `scripts/viz_depatch.py` extracts `last_patch_boxes` from saved checkpoints to plot patch-box overlays, spatial density heatmaps, `global_zoom_in_frac`/`global_zoom_out_frac`, and FourRoom Foveation Concentration Scores (auto-gated to FourRoom datasets, with disjoint nearest-entity partitioning and exact canonical-grid enrichment).
- Full literature mapping: see [`docs/THEORETICAL_REFERENCES.md`](../docs/THEORETICAL_REFERENCES.md).
