"""World-model construction, training step, optimizer grouping, and RankMe telemetry.

References:
    - Zhang et al. (2026), "H-JEPA: End-to-End Learning of Hierarchical World
      Models for Visual Planning", arXiv:2610.06805, Sec. 3–4.
    - Maes et al. (2026), "LeWorldModel: Stable End-to-End Joint-Embedding
      Predictive Architecture from Pixels", arXiv:2603.19312, Sec. 3.
    - Roy & Vetterli (2007), "The effective rank: A measure of effective
      dimensionality", EUSIPCO 2007, Def. 1.
    - Garrido et al. (2023), "RankMe: Assessing the Downstream Performance of
      Pretrained Self-Supervised Representations by Their Rank", ICML 2023
      (arXiv:2210.02885), Sec. 3, Eq. (1)–(2).
    - Zhu et al. (2021), "Deformable DETR", ICLR 2021 (arXiv:2010.04159),
      Sec. 4.1 (lower LR multiplier for sampling-offset parameters).
"""

import torch
from torch.nn import functional as F


def _find_depatch_module(module):
    from models.depatch import DeformablePatchEmbed

    for sub in module.modules():
        if isinstance(sub, DeformablePatchEmbed):
            return sub
    return None


def _get_pre_proj_hidden(jepa) -> torch.Tensor | None:
    enc = getattr(jepa, "encoder", None)
    if enc is None:
        return None
    if hasattr(enc, "last_pre_proj") and enc.last_pre_proj is not None:
        return enc.last_pre_proj
    pixel_enc = getattr(enc, "pixel_encoder", None)
    if pixel_enc is not None and getattr(pixel_enc, "last_pre_proj", None) is not None:
        return pixel_enc.last_pre_proj
    return None


@torch.no_grad()
def compute_effective_rank(
    x: torch.Tensor,
    *,
    center: bool = False,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Effective rank (Roy & Vetterli, 2007) / RankMe (Garrido et al., 2023).

    Computes ``exp(-sum_k p_k log p_k)`` over normalized singular values
    ``p_k = sigma_k(Z) / ||sigma(Z)||_1`` of ``Z`` reshaped to ``(N, D)``.

    Defaults to **uncentered** SVD (``center=False``) per RankMe Eq. (1)–(2) so
    that constant-vector collapse (``z_i = c + 1e-4 * noise``) yields
    ``erank ≈ 1.0`` rather than cancelling ``c`` and falsely reporting full rank.

    References:
        - Roy & Vetterli (2007), EUSIPCO 2007, Def. 1.
        - Garrido et al. (2023), RankMe, ICML 2023 (arXiv:2210.02885), Eq. (1)–(2).
    """
    mat = x.detach().float().reshape(-1, x.size(-1))
    if mat.size(0) < 2 or mat.size(1) < 2:
        return mat.new_tensor(1.0)
    if center:
        mat = mat - mat.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(mat)
    s_sum = s.sum()
    if s_sum <= eps:
        return mat.new_tensor(0.0)
    p = s / s_sum + eps
    p = p / p.sum()
    entropy = -(p * torch.log(p)).sum()
    return torch.exp(entropy)


def _should_compute_erank(module, stage: str) -> bool:
    """Compute expensive GPU SVD effective rank only on validation or fit log steps.

    Always returns True during validation and when no Lightning Trainer is attached
    (e.g., standalone unit tests). During training, runs only on step 0, every
    ``log_every_n_steps``-th step (matching Lightning's logger cadence), or the last
    batch, eliminating ~98% of synchronous cuSOLVER SVD calls while keeping all
    logged telemetry identical. Every DDP rank observes the same ``global_step``
    and ``is_last_batch``, so ``sync_dist=True`` remains synchronized.
    """
    if stage != "fit":
        return True
    trainer = getattr(module, "_trainer", None)
    if trainer is None:
        return True
    log_every = max(1, int(getattr(trainer, "log_every_n_steps", 50)))
    step = int(getattr(trainer, "global_step", 0))
    return (
        step == 0
        or ((step + 1) % log_every == 0)
        or bool(getattr(trainer, "is_last_batch", False))
    )


def resolve_level_idm_cfg(cfg, level: int) -> tuple[float, int, str]:
    """Resolve (idm_coeff, idm_hidden_dim, idm_input_mode) for a hierarchy level.

    Supports both FoveaJEPA top-level controls (`idm_levels`, `lambda_idm_l1`,
    `idm_input_mode`, `idm_hidden_dim`) and upstream DROID per-level fields
    (`levelN.idm_coeff`, `levelN.idm.hidden_dim`).
    """
    level_cfg = cfg[f"level{level}"]
    idm_levels_raw = cfg.get("idm_levels", None)
    idm_levels = (
        {int(lv) for lv in idm_levels_raw}
        if idm_levels_raw is not None and len(idm_levels_raw) > 0
        else set()
    )

    if idm_levels:
        if level not in idm_levels:
            idm_coeff = 0.0
        elif level == 1 and cfg.get("lambda_idm_l1", None) is not None:
            idm_coeff = float(cfg.lambda_idm_l1)
        else:
            idm_coeff = float(level_cfg.get("idm_coeff", 0.0))
    else:
        idm_coeff = float(level_cfg.get("idm_coeff", 0.0))

    level_idm_cfg = level_cfg.get("idm", None) or {}
    hidden_dim = int(level_idm_cfg.get("hidden_dim", cfg.get("idm_hidden_dim", 256)))
    input_mode = str(level_idm_cfg.get("input_mode", cfg.get("idm_input_mode", "concat")))
    return idm_coeff, hidden_dim, input_mode


def resolve_level1_idm_action_agg(cfg) -> str:
    """Resolve Level-1 IDM action aggregation ('stack' or 'mean')."""
    agg = str(cfg.get("idm_action_agg", "stack")).lower()
    if agg not in ("stack", "mean"):
        raise ValueError(
            f"Invalid idm_action_agg {agg!r}. Choose from ('stack', 'mean')."
        )
    return agg


def aggregate_level1_idm_action(cfg, action_level1: torch.Tensor) -> torch.Tensor:
    """Aggregate stacked Level-1 actions (B, T, frameskip * A) -> (B, T, A) when 'mean'."""
    agg = resolve_level1_idm_action_agg(cfg)
    if agg == "stack":
        return action_level1
    frameskip = int(cfg.data.dataset.level1.frameskip)
    action_dim = int(cfg.level1.wm.action_dim)
    if action_level1.size(-1) != frameskip * action_dim:
        raise ValueError(
            f"Expected action_level1 last dim {frameskip * action_dim} "
            f"(frameskip={frameskip} * action_dim={action_dim}), got {action_level1.size(-1)}."
        )
    return action_level1.reshape(
        *action_level1.shape[:-1], frameskip, action_dim
    ).mean(dim=-2)


def _loss_components(loss_cfg):
    components = {name: loss_cfg[name] for name in ("embed", "pixel", "proprio") if name in loss_cfg}
    return components or {"embed": loss_cfg}


def _loss_term_enabled(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return True
    if name not in component_cfg:
        return False
    return bool(component_cfg[name].get("enabled", False))


def _loss_term_weight(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return 1.0
    return float(component_cfg[name].get("weight", 1.0))


def _component_key(component, level):
    if component == "embed":
        return f"embed_{level}"
    return f"{component}_embed_{level}"


def _component_loss_key(loss_name, component, level_suffix):
    if component == "embed":
        return f"{loss_name}_loss{level_suffix}"
    return f"{loss_name}_loss_{component}{level_suffix}"


def _sigreg_module_name(component, level):
    if component == "embed":
        return f"sigreg_level{level}"
    return f"sigreg_{component}_level{level}"


def _pred_component(pred, output, level, component):
    # Fusion-level predictions are [pixel | proprio] along the channel dim (2 for patch
    # tokens, last otherwise).
    if component == "embed":
        return pred
    pixel_embed = output[f"pixel_embed_{level}"]
    dim = 2 if pixel_embed.ndim >= 5 else -1
    pixel_size = pixel_embed.size(dim)
    if component == "pixel":
        return pred.narrow(dim, 0, pixel_size)
    return pred.narrow(dim, pixel_size, pred.size(dim) - pixel_size)


def hjepa_forward(self, batch, stage, cfg, *, normalize_batch):
    """Encode HJEPA inputs, predict next states, and compute per-level losses."""
    normalize_batch(batch)

    output = self.model.encode_hierarchical(batch)

    total_loss = None
    idm_target_stds: dict[str, torch.Tensor] = {}
    for level in range(1, int(cfg.num_levels) + 1):
        level_suffix = f"_level{level}"
        level_cfg = cfg[f"level{level}"]
        history_size = int(level_cfg.wm.history_size)
        rollout_n = int(level_cfg.wm.get("rollout_n", 1))
        rollout_loss_weight = float(level_cfg.wm.get("rollout_loss_weight", 1.0))
        jepa = self.model.get_level(level)
        emb = output[f"embed_{level}"]
        act_emb = output[f"action_{level}"]
        pred_act_noise_std = float(level_cfg.wm.get("predictor_action_noise_std", 0.0))
        if (
            stage == "fit"
            and level == 1
            and pred_act_noise_std > 0.0
            and "action_level1" in output
        ):
            noisy_raw_action = (
                output["action_level1"]
                + pred_act_noise_std * torch.randn_like(output["action_level1"])
            )
            act_emb = jepa.action_embed(noisy_raw_action)

        nsteps = level_cfg.wm.get("nsteps", None)
        if nsteps is not None:
            pred_passes = jepa.parallel_unroll(emb, act_emb, int(nsteps))
            pred_emb = pred_passes.mean(dim=0)[:, 1:]
            tgt_emb = emb[:, 1:]
        elif rollout_n == 1:
            teacher_pred = jepa.predict(emb[:, :history_size], act_emb[:, :history_size])
            pred_emb = teacher_pred
            tgt_emb = emb[:, 1 : history_size + 1]
        else:
            teacher_pred = jepa.predict(emb[:, :history_size], act_emb[:, :history_size])
            rollout = emb[:, :history_size]
            for step in range(rollout_n):
                pred_step = jepa.predict(
                    rollout[:, -history_size:], act_emb[:, step : step + history_size]
                )[:, -1:]
                rollout = torch.cat([rollout, pred_step], dim=1)
            pred_emb = rollout[:, history_size:]
            tgt_emb = emb[:, history_size : history_size + rollout_n]

        with torch.no_grad():
            output[f"mse_loss{level_suffix}"] = F.mse_loss(pred_emb, tgt_emb)
            output[f"l1_loss{level_suffix}"] = F.smooth_l1_loss(pred_emb, tgt_emb)
            output[f"dim_mean_loss{level_suffix}"] = tgt_emb.mean()
            output[f"dim_std_loss{level_suffix}"] = tgt_emb.std()
            output[f"dim_min_loss{level_suffix}"] = tgt_emb.min()
            output[f"dim_max_loss{level_suffix}"] = tgt_emb.max()

        level_loss = None
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            component_emb = output[_component_key(component, level)]
            component_loss = None
            tgt_component = (
                component_emb.detach() if level_cfg.wm.get("detach_pred_target") else component_emb
            )

            if _loss_term_enabled(component_cfg, "pred") and nsteps is not None:
                # Position 0 is the re-injected ground truth: score frames 1..T only, as teacher forcing.
                pred_component = _pred_component(pred_passes, output, level, component)[:, :, 1:]
                pred_loss = F.mse_loss(pred_component, tgt_component[:, 1:].unsqueeze(0).expand_as(pred_component))
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss
            elif _loss_term_enabled(component_cfg, "pred"):
                teacher_forcing_loss = F.mse_loss(
                    _pred_component(teacher_pred, output, level, component),
                    tgt_component[:, 1 : history_size + 1],
                )
                output[_component_loss_key("teacher_forcing", component, level_suffix)] = (
                    teacher_forcing_loss
                )
                if rollout_n == 1:
                    pred_loss = teacher_forcing_loss
                else:
                    rollout_loss = F.mse_loss(
                        _pred_component(pred_emb, output, level, component),
                        tgt_component[:, history_size : history_size + rollout_n],
                    )
                    output[_component_loss_key("rollout", component, level_suffix)] = rollout_loss
                    if history_size > 1:
                        pred_loss = teacher_forcing_loss + rollout_loss_weight * rollout_loss
                    else:
                        pred_loss = rollout_loss_weight * rollout_loss
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss

            if _loss_term_enabled(component_cfg, "sigreg"):
                sigreg = getattr(self, _sigreg_module_name(component, level))
                sigreg_loss = sigreg(component_emb.flatten(2).transpose(0, 1))
                output[_component_loss_key("sigreg", component, level_suffix)] = sigreg_loss
                weighted_sigreg_loss = _loss_term_weight(component_cfg, "sigreg") * sigreg_loss
                component_loss = (
                    weighted_sigreg_loss
                    if component_loss is None
                    else component_loss + weighted_sigreg_loss
                )

            if component_loss is None:
                continue
            output[f"{component}_loss{level_suffix}"] = component_loss
            level_loss = component_loss if level_loss is None else level_loss + component_loss

        action_sigreg_coeff = float(level_cfg.get("action_sigreg_coeff", 0.0))
        if action_sigreg_coeff > 0:
            action_sigreg_loss = getattr(self, _sigreg_module_name("action", level))(
                act_emb[:, : emb.size(1) - 1].transpose(0, 1)
            )
            output[_component_loss_key("sigreg", "action", level_suffix)] = action_sigreg_loss
            level_loss = level_loss + action_sigreg_coeff * action_sigreg_loss

        idm_coeff, _, _ = resolve_level_idm_cfg(cfg, level)
        if idm_coeff > 0:
            if level == 1 and level_cfg.wm.get("use_proprio", False):
                # Tap pixel_embed_1 on proprio-enabled envs (AntMaze) so IDM cannot
                # shortcut through proprioception. Note: predicting 5-step joint torques
                # from 64x64 pixels alone is partially observable (Pathak et al., 2017;
                # Lamb et al., 2023).
                idm_emb = output["pixel_embed_1"]
            else:
                idm_emb = emb
            if level == 1 and "action_level1" in output:
                idm_action = aggregate_level1_idm_action(cfg, output["action_level1"])
            elif level > 1 and f"latent_action_{level}" in output:
                idm_action = output[f"latent_action_{level}"]
            else:
                idm_action = act_emb
            idm_loss = jepa.idm_loss_fn(idm_emb, idm_action)
            output[f"idm_loss{level_suffix}"] = idm_loss
            idm_target_stds[f"{stage}/idm/target_std{level_suffix}"] = (
                idm_action.detach().float().std()
            )
            weighted_idm = idm_coeff * idm_loss
            level_loss = weighted_idm if level_loss is None else level_loss + weighted_idm

        if level == 1:
            depatch = _find_depatch_module(jepa)
            if depatch is not None:
                reg_loss = depatch.pop_reg_loss()
                if reg_loss is not None and depatch.reg_weight > 0.0:
                    output["depatch_reg_loss_level1"] = reg_loss
                    weighted_reg = depatch.reg_weight * reg_loss
                    level_loss = (
                        weighted_reg if level_loss is None else level_loss + weighted_reg
                    )
                sb_weight = float(getattr(depatch, "scale_balance_weight", 0.0))
                sb_loss = (
                    depatch.pop_scale_balance_loss()
                    if hasattr(depatch, "pop_scale_balance_loss")
                    else None
                )
                if sb_loss is not None and sb_weight > 0.0:
                    output["depatch_scale_balance_loss_level1"] = sb_loss
                    weighted_sb = sb_weight * sb_loss
                    level_loss = (
                        weighted_sb if level_loss is None else level_loss + weighted_sb
                    )

        if level_loss is None:
            continue
        output[f"loss{level_suffix}"] = level_loss
        total_loss = level_loss if total_loss is None else total_loss + level_loss

    if total_loss is not None:
        trainer = getattr(self, "_trainer", None)
        precision_str = str(getattr(trainer, "precision", "")) if trainer is not None else ""
        is_fp16_fit = stage == "fit" and precision_str.startswith("16")
        if not torch.isfinite(total_loss):
            if is_fp16_fit:
                # Under 16-mixed AMP, transient FP16 overflows are handled cleanly by
                # GradScaler skipping the optimizer step (keeping DDP ranks synchronized).
                # Only abort if non-finite losses persist across consecutive steps.
                bad_streak = int(getattr(self, "_consecutive_nonfinite_losses", 0)) + 1
                self._consecutive_nonfinite_losses = bad_streak
                if bad_streak >= 5:
                    raise ValueError(
                        f"Persistent non-finite loss ({bad_streak} consecutive 16-mixed steps)!"
                    )
            else:
                for level in range(1, int(cfg.num_levels) + 1):
                    lv_loss = output.get(f"loss_level{level}")
                    if lv_loss is not None and not torch.isfinite(lv_loss):
                        raise ValueError(f"NaN loss encountered at level {level}!")
                raise ValueError("Non-finite total loss encountered!")
        elif is_fp16_fit:
            self._consecutive_nonfinite_losses = 0

    output["loss"] = total_loss

    telemetry = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    telemetry.update(idm_target_stds)
    jepa_l1 = self.model.get_level(1)
    depatch_l1 = _find_depatch_module(jepa_l1)
    if depatch_l1 is not None and depatch_l1.last_metrics:
        m = depatch_l1.last_metrics
        telemetry[f"{stage}/depatch/mean_shift"] = m["mean_abs_shift"]
        telemetry[f"{stage}/depatch/mean_scale"] = m["mean_scale"]
        telemetry[f"{stage}/depatch/min_scale"] = m["min_scale"]
        telemetry[f"{stage}/depatch/max_scale"] = m["max_scale"]
        if "zoom_in_frac" in m:
            telemetry[f"{stage}/depatch/zoom_in_frac"] = m["zoom_in_frac"]
        if "zoom_out_frac" in m:
            telemetry[f"{stage}/depatch/zoom_out_frac"] = m["zoom_out_frac"]
    if _should_compute_erank(self, stage):
        telemetry[f"{stage}/erank/post_proj_level1"] = compute_effective_rank(output["embed_1"])
        if cfg.level1.wm.get("use_proprio", False) and "pixel_embed_1" in output:
            telemetry[f"{stage}/erank/post_proj_pixel_level1"] = compute_effective_rank(
                output["pixel_embed_1"]
            )
        pre_proj_l1 = (
            output["pre_proj_1"]
            if "pre_proj_1" in output
            else _get_pre_proj_hidden(jepa_l1)
        )
        if pre_proj_l1 is not None:
            telemetry[f"{stage}/erank/pre_proj_level1"] = compute_effective_rank(pre_proj_l1)

    batch_size = int(output["embed_1"].size(0))
    # Only sync validation telemetry across DDP ranks; skipping per-step NCCL
    # all_reduce on ~25 fit scalars cuts NCCL collective traffic by ~90% with
    # zero impact on training gradients or SIGReg synchronization.
    self.log_dict(
        telemetry,
        on_step=True,
        sync_dist=(stage != "fit"),
        batch_size=batch_size,
    )

    return output


def create_world_model(cfg):
    from loss import InverseDynamicsLoss, InverseDynamicsModel, SIGReg
    from models.encoders.build_encoder import build_encoder
    from models.encoders.seq_encoder import SequenceEncoder, SequenceMLPEncoder
    from models.hjepa import HJEPA
    from models.jepa import FusionEncoder, JEPA, ProjectedEncoder, ProjectedPredictor
    from models.module import Embedder, build_projector
    from models.predictors.predictors import ARPredictor, CausalTransformerPredictor

    jepas = []
    embed_dims = {}
    pixel_embed_dims = {}
    proprio_embed_dims = {}

    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        target_length = int(level_cfg.wm.history_size) + int(level_cfg.wm.get("rollout_n", 1))
        encoder_cfg = dict(level_cfg.encoder)
        encoder_projector_cfg = encoder_cfg.pop("projector")

        if level_cfg.wm.get("use_proprio", False):
            pixel_spec = encoder_cfg.pop("pixel_encoder")
            proprio_spec = encoder_cfg.pop("proprio_encoder")

            pixel_base_encoder, hidden_dim = build_encoder(
                dict(pixel_spec["encoder"]),
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            pixel_output_dim = int(pixel_spec["projector"].get("output_dim", hidden_dim))
            pixel_encoder = ProjectedEncoder(
                pixel_base_encoder,
                build_projector(
                    pixel_spec["projector"],
                    input_dim=hidden_dim,
                    output_dim=pixel_output_dim,
                ),
            )

            proprio_encoder_cfg = dict(proprio_spec["encoder"])
            proprio_encoder_cfg.setdefault("input_dim", int(level_cfg.wm.proprio_dim))
            proprio_encoder_cfg.setdefault("output_dim", int(level_cfg.wm.proprio_emb_dim))
            proprio_base_encoder, proprio_hidden_dim = build_encoder(
                proprio_encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            proprio_output_dim = int(
                proprio_spec["projector"].get("output_dim", proprio_encoder_cfg["output_dim"])
            )
            proprio_encoder = ProjectedEncoder(
                proprio_base_encoder,
                build_projector(
                    proprio_spec["projector"],
                    input_dim=proprio_hidden_dim,
                    output_dim=proprio_output_dim,
                ),
            )

            hidden_dim = int(hidden_dim)
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            pixel_embed_dims[level] = pixel_output_dim
            proprio_embed_dims[level] = proprio_output_dim
            encoder = FusionEncoder(
                pixel_encoder=pixel_encoder,
                proprio_encoder=proprio_encoder,
                projector=build_projector(
                    encoder_projector_cfg,
                    input_dim=pixel_output_dim + proprio_output_dim,
                    output_dim=embed_dim,
                ),
                proprio_key="proprio" if level == 1 else "proprio_input",
            )
        else:
            base_encoder, hidden_dim = build_encoder(
                encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            encoder = ProjectedEncoder(
                base_encoder,
                build_projector(
                    encoder_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )
        embed_dims[level] = embed_dim

        predictor_cfg = dict(level_cfg.predictor)
        if predictor_cfg.pop("type", None) == "causal_transformer":
            predictor = CausalTransformerPredictor(input_dim=embed_dim, **predictor_cfg)
        else:
            predictor_projector_cfg = predictor_cfg.pop("projector")
            predictor = ProjectedPredictor(
                ARPredictor(
                    num_frames=level_cfg.wm.history_size,
                    input_dim=embed_dim,
                    output_dim=hidden_dim,
                    **predictor_cfg,
                ),
                build_projector(
                    predictor_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )

        action_encoder = None
        queue_size = 0
        if "action_encoder" in level_cfg:
            action_encoder_kwargs = dict(level_cfg.action_encoder)
            queue_size = int(action_encoder_kwargs.pop("queue_size", 0))
            if action_encoder_kwargs.pop("type", "sequence") == "mlp":
                action_encoder = SequenceMLPEncoder(
                    temporal_stride=int(level_cfg.get("stride", 1)), **action_encoder_kwargs
                )
            else:
                action_encoder = SequenceEncoder(**action_encoder_kwargs)

        action_embed_kwargs = dict(level_cfg.get("action_embed", {}))
        if action_embed_kwargs.pop("type", None) == "identity":
            action_embed = torch.nn.Identity()
        else:
            if level == 1:
                action_embed_kwargs["input_dim"] = (
                    cfg.data.dataset.level1.frameskip * cfg.level1.wm.action_dim
                )
            action_embed_kwargs["emb_dim"] = embed_dim
            action_embed = Embedder(**action_embed_kwargs)

        jepa = JEPA(
            encoder=encoder,
            predictor=predictor,
            action_embed=action_embed,
            action_encoder=action_encoder,
            level=level,
            action_queue_size=queue_size,
            temporal_stride=int(level_cfg.get("stride", 1)),
            temporal_window_size=int(level_cfg.get("window_size", 1)),
            target_length=target_length,
        )

        idm_coeff, idm_hidden_dim, idm_input_mode = resolve_level_idm_cfg(cfg, level)
        if idm_coeff > 0:
            if level == 1 and level_cfg.wm.get("use_proprio", False):
                idm_state_dim = int(pixel_embed_dims[1])
            else:
                idm_state_dim = int(embed_dim)
            if level == 1:
                if resolve_level1_idm_action_agg(cfg) == "mean":
                    idm_action_dim = int(cfg.level1.wm.action_dim)
                else:
                    idm_action_dim = int(cfg.data.dataset.level1.frameskip) * int(
                        cfg.level1.wm.action_dim
                    )
            elif "action_encoder" in level_cfg and "output_dim" in level_cfg.action_encoder:
                idm_action_dim = int(level_cfg.action_encoder.output_dim)
            elif "action_dim" in level_cfg.predictor:
                idm_action_dim = int(level_cfg.predictor.action_dim)
            else:
                idm_action_dim = int(embed_dim)
            jepa.idm_loss_fn = InverseDynamicsLoss(
                InverseDynamicsModel(
                    state_dim=idm_state_dim,
                    hidden_dim=idm_hidden_dim,
                    action_dim=idm_action_dim,
                    input_mode=idm_input_mode,
                )
            )

        jepas.append(jepa)

    world_model = HJEPA(jepas=jepas)
    world_model.embed_dims = embed_dims
    world_model.pixel_embed_dims = pixel_embed_dims
    world_model.proprio_embed_dims = proprio_embed_dims

    losses = {}
    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            if not _loss_term_enabled(component_cfg, "sigreg"):
                continue
            sigreg_cfg = component_cfg.sigreg
            sigreg_kwargs = {
                k: v for k, v in sigreg_cfg.items() if k not in {"enabled", "weight"}
            }
            losses[_sigreg_module_name(component, level)] = SIGReg(**sigreg_kwargs)
        if float(level_cfg.get("action_sigreg_coeff", 0.0)) > 0:
            losses[_sigreg_module_name("action", level)] = SIGReg()

    return world_model, losses


def get_depatch_offset_lr_mult(cfg) -> float:
    level1_enc = cfg.level1.encoder
    enc_cfg = (
        level1_enc.pixel_encoder.encoder
        if ("pixel_encoder" in level1_enc and "encoder" in level1_enc.pixel_encoder)
        else level1_enc
    )
    lr_mult = level1_enc.get("depatch_offset_lr_mult", None)
    if lr_mult is None:
        lr_mult = enc_cfg.get("depatch_offset_lr_mult", None)
    if lr_mult is not None:
        return float(lr_mult)
    depatch_version = str(
        level1_enc.get("depatch_version", enc_cfg.get("depatch_version", "v1"))
    ).lower()
    return 1.0 if depatch_version == "v2" else 0.25


def build_hjepa_param_groups(model, cfg) -> list[dict]:
    """Build per-level AdamW param groups, isolating DePatch offset_net at L1."""
    param_groups = []
    depatch_l1 = _find_depatch_module(model.get_level(1))
    offset_param_ids = (
        {id(p) for p in depatch_l1.offset_net.parameters() if p.requires_grad}
        if depatch_l1 is not None
        else set()
    )

    for level in range(1, int(cfg.num_levels) + 1):
        level_params = [
            param
            for param in model.get_level(level).parameters()
            if param.requires_grad
        ]
        if level == 1 and offset_param_ids:
            main_params = [p for p in level_params if id(p) not in offset_param_ids]
            offset_params = [p for p in level_params if id(p) in offset_param_ids]
            lr_mult = get_depatch_offset_lr_mult(cfg)
            param_groups.append(
                {
                    "params": main_params,
                    "lr": float(cfg.level1.lr),
                    "name": "level1",
                }
            )
            param_groups.append(
                {
                    "params": offset_params,
                    "lr": float(cfg.level1.lr) * lr_mult,
                    "name": "level1_depatch_offset",
                }
            )
        else:
            param_groups.append(
                {
                    "params": level_params,
                    "lr": float(cfg[f"level{level}"].lr),
                    "name": f"level{level}",
                }
            )

    return param_groups


def clip_grad_norm_per_level(optimizer, max_norm: float) -> None:
    """Clip gradient L2 norm jointly per hierarchy level across optimizer param groups.

    Sub-groups sharing a level prefix (e.g., ``level1`` and
    ``level1_depatch_offset``) share one level norm budget rather than receiving
    separate budgets.

    References:
        - Pascanu et al. (2013), ICML 2013 (arXiv:1211.5063).
        - Zhang et al. (2026), H-JEPA, arXiv:2610.06805.
    """
    by_level: dict[str, list[torch.nn.Parameter]] = {}
    for idx, group in enumerate(optimizer.param_groups):
        name = str(group.get("name", f"group_{idx}"))
        level_key = name.split("_", 1)[0] if name.startswith("level") else name
        params = [p for p in group["params"] if p.grad is not None]
        if params:
            by_level.setdefault(level_key, []).extend(params)
    for params in by_level.values():
        torch.nn.utils.clip_grad_norm_(params, float(max_norm))
