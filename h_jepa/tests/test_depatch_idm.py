"""Unit tests for FoveaJEPA: DeformablePatchEmbed + Level-1 IDM + H-JEPA integration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

HJEPA_DIR = Path(__file__).resolve().parents[1]
if str(HJEPA_DIR) not in sys.path:
    sys.path.insert(0, str(HJEPA_DIR))

from hjepa_utils import (
    _find_depatch_module,
    build_hjepa_param_groups,
    compute_effective_rank,
    create_world_model,
    get_depatch_offset_lr_mult,
    hjepa_forward,
)
from models.depatch import DeformablePatchEmbed, _OffsetNet, _OffsetNetV2
from models.encoders.hf_vit import create_hf_vit


def _make_sim_cfg(
    *,
    num_levels: int = 1,
    img_size: int = 224,
    patch_size: int = 14,
    patch_type: str = "depatch",
    depatch_version: str = "v1",
    depatch_sample_k: int | None = None,
    depatch_offset_lr_mult: float | None = 0.25,
    depatch_reg_weight: float = 0.0,
    depatch_scale_balance_weight: float | None = None,
    predictor_action_noise_std: float = 0.0,
    idm_levels: list[int] | None = None,
    lambda_idm_l1: float = 10.0,
    idm_input_mode: str = "concat",
    use_proprio: bool = False,
):
    action_dim = 8 if use_proprio else 2
    embed_dim = 384 if use_proprio else 192
    if use_proprio:
        l1_encoder = {
            "projector": {"type": "identity"},
            "pixel_encoder": {
                "encoder": {
                    "type": "vit",
                    "scale": "tiny",
                    "patch_type": patch_type,
                    "depatch_version": depatch_version,
                    "depatch_sample_k": depatch_sample_k,
                    "depatch_max_shift_patches": 1.5,
                    "depatch_max_scale": 2.0,
                    "depatch_offset_lr_mult": depatch_offset_lr_mult,
                    "depatch_reg_weight": depatch_reg_weight,
                    "depatch_scale_balance_weight": depatch_scale_balance_weight,
                },
                "projector": {"type": "mlp", "output_dim": 256},
            },
            "proprio_encoder": {
                "encoder": {"type": "mlp", "hidden_dim": 64, "output_dim": 128},
                "projector": {"type": "identity"},
            },
        }
    else:
        l1_encoder = {
            "type": "vit",
            "scale": "tiny",
            "patch_type": patch_type,
            "depatch_version": depatch_version,
            "depatch_sample_k": depatch_sample_k,
            "depatch_max_shift_patches": 1.5,
            "depatch_max_scale": 2.0,
            "depatch_offset_lr_mult": depatch_offset_lr_mult,
            "depatch_reg_weight": depatch_reg_weight,
            "depatch_scale_balance_weight": depatch_scale_balance_weight,
            "projector": {"type": "mlp"},
        }

    cfg_dict = {
        "num_levels": num_levels,
        "img_size": img_size,
        "patch_size": patch_size,
        "idm_levels": idm_levels if idm_levels is not None else [1],
        "lambda_idm_l1": lambda_idm_l1,
        "idm_input_mode": idm_input_mode,
        "idm_hidden_dim": 128,
        "data": {
            "dataset": {
                "level1": {"frameskip": 5, "num_steps": 4},
            }
        },
        "level1": {
            "lr": 5.0e-5,
            "wm": {
                "history_size": 3,
                "rollout_n": 1,
                "rollout_loss_weight": 1.0,
                "embed_dim": embed_dim,
                "use_proprio": use_proprio,
                "action_dim": action_dim,
                "predictor_action_noise_std": predictor_action_noise_std,
                **({"proprio_dim": 27, "proprio_emb_dim": 128} if use_proprio else {}),
            },
            "encoder": l1_encoder,
            "predictor": {
                "depth": 2,
                "heads": 4,
                "mlp_dim": 256,
                "dim_head": 32,
                "dropout": 0.0,
                "emb_dropout": 0.0,
                "hidden_dim": 192,
                "projector": {"type": "mlp"},
            },
            "loss": {
                "embed": {
                    "sigreg": {"enabled": True, "weight": 0.72, "num_proj": 64},
                }
            },
        },
    }

    if num_levels >= 2:
        cfg_dict["data"]["dataset"]["level2"] = {
            "frameskip": 2,
            "window_size": 1,
            "num_steps": 4,
        }
        cfg_dict["level2"] = {
            "lr": 1.0e-5,
            "stride": 2,
            "window_size": 1,
            "wm": {
                "history_size": 3,
                "rollout_n": 1,
                "rollout_loss_weight": 1.0,
                "embed_dim": embed_dim,
                "use_proprio": False,
            },
            "encoder": {
                "type": "latent_mlp",
                "input_dim": embed_dim,
                "hidden_dim": 256,
                "final_ln": False,
                "output_dim": embed_dim,
                "projector": {"type": "identity"},
            },
            "action_encoder": {
                "output_dim": 4,
                "input_dim": embed_dim,
                "max_chunk": 3,
                "queue_size": 100,
            },
            "action_embed": {
                "patch_embed": False,
                "input_dim": 4,
            },
            "predictor": {
                "depth": 2,
                "heads": 4,
                "mlp_dim": 256,
                "dim_head": 32,
                "dropout": 0.0,
                "emb_dropout": 0.0,
                "hidden_dim": 192,
                "projector": {"type": "mlp"},
            },
            "loss": {
                "embed": {
                    "sigreg": {"enabled": True, "weight": 0.18, "num_proj": 64},
                }
            },
        }

    return OmegaConf.create(cfg_dict)


class _DummyModule:
    """Minimal harness mimicking spt.Module for hjepa_forward unit tests."""

    def __init__(self, model, losses):
        self.model = model
        for name, mod in losses.items():
            setattr(self, name, mod)
        self.logged = {}

    def log_dict(self, d, **kwargs):
        self.logged.update(d)


@pytest.mark.parametrize(
    "img_size,patch_size,size,expected_dim,sample_k",
    [
        (224, 14, "tiny", 192, 7),
        (64, 4, "tiny", 192, 4),
        (256, 16, "small", 384, 7),
    ],
)
def test_depatch_matches_conv_shapes(img_size, patch_size, size, expected_dim, sample_k):
    """Shape parity between DePatch and native HF Conv2d PatchEmbeddings."""
    vit_conv = create_hf_vit(size=size, patch_size=patch_size, image_size=img_size, patch_type="conv")
    vit_dep = create_hf_vit(
        size=size,
        patch_size=patch_size,
        image_size=img_size,
        patch_type="depatch",
        depatch_sample_k=sample_k,
    )
    assert isinstance(vit_dep.embeddings.patch_embeddings, DeformablePatchEmbed)

    x = torch.randn(2, 3, img_size, img_size)
    p_conv = vit_conv.embeddings.patch_embeddings(x)
    p_dep = vit_dep.embeddings.patch_embeddings(x)
    assert p_conv.shape == (2, 256, expected_dim)
    assert p_dep.shape == p_conv.shape

    out_conv = vit_conv(x, interpolate_pos_encoding=True).last_hidden_state
    out_dep = vit_dep(x, interpolate_pos_encoding=True).last_hidden_state
    assert out_dep.shape == out_conv.shape == (2, 257, expected_dim)


def test_step0_exact_identity():
    """At Step 0, zero-initialized offset_net head yields exact canonical grid (dx=dy=0, sx=sy=1)."""
    depatch = DeformablePatchEmbed(
        image_size=224,
        patch_size=14,
        in_chans=3,
        embed_dim=192,
        sample_k=7,
    )
    x = torch.randn(2, 3, 224, 224)
    tokens = depatch(x)
    assert tokens.shape == (2, 256, 192)
    assert depatch.last_patch_boxes is not None
    boxes = depatch.last_patch_boxes  # [B, 256, 4] -> (cx, cy, hw, hh)

    assert torch.allclose(boxes[..., 0], depatch.base_cx.expand(2, -1), atol=1e-6)
    assert torch.allclose(boxes[..., 1], depatch.base_cy.expand(2, -1), atol=1e-6)
    assert torch.allclose(boxes[..., 2], torch.full((2, 256), depatch.hw_0), atol=1e-6)
    assert torch.allclose(boxes[..., 3], torch.full((2, 256), depatch.hh_0), atol=1e-6)

    assert float(depatch.last_metrics["mean_abs_shift"]) == pytest.approx(0.0, abs=1e-6)
    assert float(depatch.last_metrics["mean_scale"]) == pytest.approx(1.0, abs=1e-6)
    assert float(depatch.last_metrics["min_scale"]) == pytest.approx(1.0, abs=1e-6)
    assert float(depatch.last_metrics["max_scale"]) == pytest.approx(1.0, abs=1e-6)

    # geom_pos_mlp output is identically zero at Step 0
    zero_geom = torch.zeros(2, 256, 4)
    assert torch.allclose(depatch.geom_pos_mlp(zero_geom), torch.zeros(2, 256, 192))


@pytest.mark.parametrize("idm_input_mode", ["concat", "delta"])
def test_idm_alone_backprops_into_depatch_offset_net(idm_input_mode):
    """CRITICAL: L_idm alone must deliver non-zero, finite gradients into offset_net."""
    torch.manual_seed(0)
    cfg = _make_sim_cfg(
        num_levels=1,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        idm_levels=[1],
        lambda_idm_l1=10.0,
        idm_input_mode=idm_input_mode,
    )
    model, _ = create_world_model(cfg)
    model.train()
    jepa1 = model.get_level(1)
    depatch = _find_depatch_module(jepa1)
    assert depatch is not None
    assert hasattr(jepa1, "idm_loss_fn")

    batch = {
        "pixels_level1": torch.randn(2, 4, 3, 64, 64),
        "action_level1": torch.randn(2, 4, 10),
    }

    # Step 0: head.weight is zero-init, so head params receive non-zero grads immediately
    out = model.encode_hierarchical(batch)
    loss_idm = jepa1.idm_loss_fn(out["embed_1"], out["action_level1"])
    loss_idm.backward()

    head_w_grad = depatch.offset_net.head.weight.grad
    head_b_grad = depatch.offset_net.head.bias.grad
    assert head_w_grad is not None and torch.isfinite(head_w_grad).all()
    assert head_b_grad is not None and torch.isfinite(head_b_grad).all()
    assert head_w_grad.abs().max().item() > 0.0
    assert head_b_grad.abs().max().item() > 0.0

    # After 1 optimizer step on offset_net, ALL offset_net params receive non-zero, finite grads
    opt = torch.optim.AdamW(depatch.offset_net.parameters(), lr=1e-2)
    opt.step()
    model.zero_grad(set_to_none=True)

    out2 = model.encode_hierarchical(batch)
    loss_idm2 = jepa1.idm_loss_fn(out2["embed_1"], out2["action_level1"])
    loss_idm2.backward()

    for name, p in depatch.offset_net.named_parameters():
        assert p.grad is not None, f"Missing grad on offset_net.{name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on offset_net.{name}"
        assert p.grad.abs().max().item() > 0.0, f"Zero grad on offset_net.{name}"


def test_idm_proprio_taps_pixel_embed():
    """When use_proprio=True (AntMaze), IDM taps pixel_embed_1 so gradients still hit DePatch."""
    torch.manual_seed(1)
    cfg = _make_sim_cfg(
        num_levels=1,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        idm_levels=[1],
        lambda_idm_l1=10.0,
        use_proprio=True,
    )
    model, losses = create_world_model(cfg)
    jepa1 = model.get_level(1)
    # 256 pixel_embed * 2 for concat = 512 input dim, NOT 384*2
    assert jepa1.idm_loss_fn.idm.model[0].in_features == 256 * 2
    assert jepa1.idm_loss_fn.idm.model[-1].out_features == 40

    batch = {
        "pixels_level1": torch.randn(2, 4, 3, 64, 64),
        "proprio_level1": torch.randn(2, 4, 27),
        "action_level1": torch.randn(2, 4, 40),
    }
    out = model.encode_hierarchical(batch)
    loss_idm = jepa1.idm_loss_fn(out["pixel_embed_1"], out["action_level1"])
    loss_idm.backward()

    depatch = _find_depatch_module(jepa1)
    assert depatch.offset_net.head.weight.grad is not None
    assert depatch.offset_net.head.weight.grad.abs().max().item() > 0.0


def test_bfloat16_autocast_and_pure_bf16_safety():
    """Verify zero NaNs/Infs in forward + backward under bf16 autocast and pure bf16 weights."""
    torch.manual_seed(2)
    depatch = DeformablePatchEmbed(
        image_size=64,
        patch_size=4,
        in_chans=3,
        embed_dim=192,
        sample_k=4,
        reg_weight=1e-3,
    )
    # Perturb head so offsets & scales are non-trivial under bf16
    with torch.no_grad():
        depatch.offset_net.head.weight.normal_(std=0.1)
        depatch.offset_net.head.bias.normal_(std=0.1)

    x = torch.randn(2, 3, 64, 64, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        tokens = depatch(x)
        reg = depatch.pop_reg_loss()
        loss = tokens.float().pow(2).mean() + 1e-3 * reg
    loss.backward()

    assert torch.isfinite(tokens).all()
    assert torch.isfinite(x.grad).all()
    for name, p in depatch.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name} under bf16 autocast"

    # Pure bf16 weights (matching trainer.precision: bf16 on AntMaze/DROID)
    depatch_bf16 = DeformablePatchEmbed(
        image_size=64, patch_size=4, in_chans=3, embed_dim=192, sample_k=4
    ).to(dtype=torch.bfloat16)
    x_fp32 = torch.randn(2, 3, 64, 64)
    tokens_bf16 = depatch_bf16(x_fp32)
    assert tokens_bf16.dtype == torch.bfloat16
    assert torch.isfinite(tokens_bf16).all()
    tokens_bf16.float().pow(2).mean().backward()
    for name, p in depatch_bf16.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_optimizer_param_groups_and_l2_isolation_and_telemetry():
    """Check 0.25x offset_net LR group, L2 isolation, telemetry keys, and planning isolation."""
    torch.manual_seed(3)
    cfg = _make_sim_cfg(
        num_levels=2,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        depatch_offset_lr_mult=0.25,
        depatch_reg_weight=1e-3,
        idm_levels=[1],
        lambda_idm_l1=10.0,
    )
    model, losses = create_world_model(cfg)
    assert hasattr(model.get_level(1), "idm_loss_fn")
    assert not hasattr(model.get_level(2), "idm_loss_fn")

    groups = build_hjepa_param_groups(model, cfg)
    by_name = {g["name"]: g for g in groups}
    assert set(by_name.keys()) == {"level1", "level1_depatch_offset", "level2"}
    assert by_name["level1"]["lr"] == pytest.approx(5.0e-5)
    assert by_name["level1_depatch_offset"]["lr"] == pytest.approx(5.0e-5 * 0.25)
    assert by_name["level2"]["lr"] == pytest.approx(1.0e-5)

    # Ensure disjoint coverage of all trainable parameters
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    model_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(model_ids)
    assert set(grouped_ids) == set(model_ids)

    # Full hjepa_forward check (T1=7 for L2 stride=2, num_steps=4)
    harness = _DummyModule(model, losses)
    batch = {
        "pixels_level1": torch.randn(4, 7, 3, 64, 64),
        "action_level1": torch.randn(4, 7, 10),
    }
    out = hjepa_forward(harness, batch, "train", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    for key in (
        "train/pred_loss_level1",
        "train/sigreg_loss_level1",
        "train/idm_loss_level1",
        "train/depatch_reg_loss_level1",
        "train/depatch/mean_shift",
        "train/depatch/mean_scale",
        "train/depatch/min_scale",
        "train/depatch/max_scale",
        "train/erank/pre_proj_level1",
        "train/erank/post_proj_level1",
    ):
        assert key in harness.logged, f"Missing telemetry key {key}"
        assert torch.isfinite(harness.logged[key])

    # Confirm test-time rollout/planning completely ignores idm_loss_fn
    model.eval()
    jepa1 = model.get_level(1)
    called = {"idm": False}

    def _mark_called(module, inp, output):
        called["idm"] = True

    handle = jepa1.idm_loss_fn.register_forward_hook(_mark_called)
    try:
        info_plan = {
            "pixels": torch.randn(1, 2, 1, 3, 64, 64),
            "goal": torch.randn(1, 2, 1, 3, 64, 64),
            "action": torch.zeros(1, 2, 1, 10),
        }
        action_candidates = torch.randn(1, 2, 3, 10)
        cost = jepa1.get_cost(info_plan, action_candidates)
        assert cost.shape == (1, 2)
        assert not called["idm"]
    finally:
        handle.remove()


def test_effective_rank_bounds():
    """Effective rank of isotropic features >> rank-1 collapsed features."""
    torch.manual_seed(4)
    iso = torch.randn(256, 64)
    v = torch.randn(1, 64)
    rank1 = torch.randn(256, 1) @ v
    er_iso = float(compute_effective_rank(iso))
    er_r1 = float(compute_effective_rank(rank1))
    assert er_iso > 40.0
    assert er_r1 == pytest.approx(1.0, abs=1e-3)


def test_pickle_strips_transient_caches():
    """torch.save must not serialize stale batch tensors or autograd graphs."""
    import io

    cfg = _make_sim_cfg(
        num_levels=1,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        depatch_reg_weight=1e-2,
        idm_levels=[1],
        lambda_idm_l1=10.0,
    )
    model, _ = create_world_model(cfg)
    model.train()
    batch = {
        "pixels_level1": torch.randn(2, 4, 3, 64, 64),
        "action_level1": torch.randn(2, 4, 10),
    }
    model.encode_hierarchical(batch)

    depatch = _find_depatch_module(model)
    assert depatch.last_patch_boxes is not None
    assert depatch._last_reg_loss is not None
    assert model.get_level(1).encoder.last_pre_proj is not None

    buf = io.BytesIO()
    torch.save(model, buf)
    buf.seek(0)
    reloaded = torch.load(buf, map_location="cpu", weights_only=False)
    reloaded_depatch = _find_depatch_module(reloaded)
    assert reloaded_depatch.last_patch_boxes is None
    assert reloaded_depatch.last_metrics == {}
    assert reloaded_depatch._last_reg_loss is None
    assert reloaded.get_level(1).encoder.last_pre_proj is None


def test_reg_loss_consistent_in_eval_and_idm_only_loss():
    """reg_loss is computed in eval mode too, and hjepa_forward works when pred & sigreg are off."""
    cfg = _make_sim_cfg(
        num_levels=1,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        depatch_reg_weight=1e-2,
        idm_levels=[1],
        lambda_idm_l1=10.0,
    )
    cfg.level1.loss.embed.pred = {"enabled": False}
    cfg.level1.loss.embed.sigreg.enabled = False
    model, losses = create_world_model(cfg)
    model.eval()

    harness = _DummyModule(model, losses)
    batch = {
        "pixels_level1": torch.randn(2, 4, 3, 64, 64),
        "action_level1": torch.randn(2, 4, 10),
    }
    with torch.no_grad():
        out = hjepa_forward(harness, batch, "val", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    assert "val/idm_loss_level1" in harness.logged
    assert "val/depatch_reg_loss_level1" in harness.logged


def test_viz_extract_boxes_on_fusion_encoder_without_proprio():
    """viz_depatch.extract_boxes_from_model must work on AntMaze FusionEncoder checkpoints."""
    import numpy as np
    from scripts.viz_depatch import extract_boxes_from_model

    cfg = _make_sim_cfg(
        num_levels=1,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        use_proprio=True,
    )
    model, _ = create_world_model(cfg)
    frames = np.random.randint(0, 256, size=(3, 64, 64, 3), dtype=np.uint8)
    boxes = extract_boxes_from_model(model, frames, device=torch.device("cpu"))
    assert boxes.shape == (3, 256, 4)
    assert np.isfinite(boxes).all()


def test_model_object_callback_epoch_interval_zero(tmp_path):
    """save_every_n_epochs=0 must not ZeroDivisionError and must still save final ckpt."""
    from types import SimpleNamespace
    from utils import ModelObjectCallBack

    cb = ModelObjectCallBack(dirpath=tmp_path, filename="test_model", epoch_interval=0)
    pl_module = SimpleNamespace(model=torch.nn.Linear(2, 2))
    trainer_mid = SimpleNamespace(is_global_zero=True, current_epoch=0, max_epochs=2)
    cb.on_train_epoch_end(trainer_mid, pl_module)
    assert not (tmp_path / "test_model_epoch_1_object.ckpt").exists()
    assert not (tmp_path / "test_model_object.ckpt").exists()

    trainer_end = SimpleNamespace(is_global_zero=True, current_epoch=1, max_epochs=2)
    cb.on_train_epoch_end(trainer_end, pl_module)
    assert (tmp_path / "test_model_object.ckpt").exists()


def test_depatch_grid_sample_checkpointing_exact_parity():
    """Checkpointed grid_sample must match non-checkpointed forward and gradients."""
    torch.manual_seed(7)
    dep_ckpt = DeformablePatchEmbed(
        image_size=64, patch_size=4, in_chans=3, embed_dim=192, sample_k=4, checkpoint_grid_sample=True
    )
    dep_ref = DeformablePatchEmbed(
        image_size=64, patch_size=4, in_chans=3, embed_dim=192, sample_k=4, checkpoint_grid_sample=False
    )
    with torch.no_grad():
        dep_ckpt.offset_net.head.weight.normal_(std=0.1)
        dep_ckpt.offset_net.head.bias.normal_(std=0.1)
    dep_ref.load_state_dict(dep_ckpt.state_dict())

    x1 = torch.randn(2, 3, 64, 64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = dep_ckpt(x1)
    y2 = dep_ref(x2)
    assert torch.allclose(y1, y2, atol=1e-6)

    y1.pow(2).mean().backward()
    y2.pow(2).mean().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(dep_ckpt.named_parameters(), dep_ref.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6), f"Grad mismatch on {n1}"


# ---------------------------------------------------------------------------
# Audit Regression Tests (F1 - F11)
# ---------------------------------------------------------------------------


def test_effective_rank_detects_constant_plus_noise_collapse():
    """F1: Uncentered RankMe must detect constant-vector + tiny-noise collapse (erank ≈ 1)."""
    torch.manual_seed(10)
    const = torch.randn(1, 64) * 5.0
    collapsed = const.expand(256, -1) + 1e-4 * torch.randn(256, 64)
    er_uncentered = float(compute_effective_rank(collapsed))
    er_centered = float(compute_effective_rank(collapsed, center=True))
    assert er_uncentered < 1.15, f"Uncentered RankMe failed to detect collapse: {er_uncentered}"
    assert er_centered > 40.0, "Sanity check: mean-centering masks constant collapse"


def test_effective_rank_l2_and_antmaze_alignment():
    """F1: pre_proj_1 is cropped synchronously on L=2 and AntMaze logs pixel erank."""
    torch.manual_seed(11)
    cfg_l2 = _make_sim_cfg(
        num_levels=2,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
    )
    model_l2, losses_l2 = create_world_model(cfg_l2)
    harness_l2 = _DummyModule(model_l2, losses_l2)
    batch_l2 = {
        "pixels_level1": torch.randn(4, 7, 3, 64, 64),
        "action_level1": torch.randn(4, 7, 10),
    }
    out_l2 = hjepa_forward(harness_l2, batch_l2, "train", cfg_l2, normalize_batch=lambda b: None)
    assert out_l2["pre_proj_1"].shape[:2] == out_l2["embed_1"].shape[:2] == (4, 4)

    cfg_ant = _make_sim_cfg(
        num_levels=1,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        use_proprio=True,
    )
    model_ant, losses_ant = create_world_model(cfg_ant)
    harness_ant = _DummyModule(model_ant, losses_ant)
    batch_ant = {
        "pixels_level1": torch.randn(4, 4, 3, 64, 64),
        "proprio_level1": torch.randn(4, 4, 27),
        "action_level1": torch.randn(4, 4, 40),
    }
    hjepa_forward(harness_ant, batch_ant, "train", cfg_ant, normalize_batch=lambda b: None)
    assert "train/erank/post_proj_pixel_level1" in harness_ant.logged
    assert "train/erank/post_proj_level1" in harness_ant.logged
    assert "train/erank/pre_proj_level1" in harness_ant.logged


def test_step0_init_parity_and_antialias_mipmap():
    """F3: Variance-matched HF ViT init at Step 0 + differentiable mipmap anti-aliasing."""
    torch.manual_seed(12)
    vit_conv = create_hf_vit(size="tiny", patch_size=14, image_size=224, patch_type="conv")
    vit_dep = create_hf_vit(
        size="tiny",
        patch_size=14,
        image_size=224,
        patch_type="depatch",
        depatch_sample_k=7,
        depatch_anti_alias=True,
    )
    dep = vit_dep.embeddings.patch_embeddings
    assert torch.allclose(dep.projection.bias, torch.zeros_like(dep.projection.bias))
    # Weight std should be ~ 0.02 * (14 / 7) = 0.04
    assert 0.035 < float(dep.projection.weight.std()) < 0.045

    # Smooth constant-patch image: Step-0 output std matches Conv2d within ~15%
    smooth = torch.randn(8, 3, 16, 16).repeat_interleave(14, dim=2).repeat_interleave(14, dim=3)
    std_conv = float(vit_conv.embeddings.patch_embeddings(smooth).std())
    std_dep = float(dep(smooth).std())
    assert abs(std_dep - std_conv) / std_conv < 0.15

    # At Step 0 (sx=sy=1, stride=2px), anti_alias=True is identical to anti_alias=False
    dep_no_aa = DeformablePatchEmbed(
        image_size=224, patch_size=14, in_chans=3, embed_dim=192, sample_k=7, anti_alias=False
    )
    dep_no_aa.load_state_dict(dep.state_dict())
    x = torch.randn(2, 3, 224, 224)
    assert torch.allclose(dep(x), dep_no_aa(x), atol=1e-6)

    # Under 2x zoom-out (stride=4px > 2px), anti_alias activates with finite gradients
    with torch.no_grad():
        dep.offset_net.head.bias.copy_(torch.tensor([0.0, 0.0, 2.0, 2.0]))
        dep_no_aa.offset_net.head.bias.copy_(torch.tensor([0.0, 0.0, 2.0, 2.0]))
    out_aa = dep(x)
    out_no_aa = dep_no_aa(x)
    assert not torch.allclose(out_aa, out_no_aa, atol=1e-4)
    out_aa.pow(2).mean().backward()
    for name, p in dep.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"


def test_depatch_reg_loss_grid_invariance_and_balance():
    """F8: Bound-normalized reg_loss is grid-size invariant and balanced across shift/scale."""
    dp16 = DeformablePatchEmbed(image_size=64, patch_size=4, embed_dim=32, sample_k=4, reg_weight=1.0)
    dp8 = DeformablePatchEmbed(image_size=64, patch_size=8, embed_dim=32, sample_k=4, reg_weight=1.0)
    x = torch.randn(2, 3, 64, 64)

    # Pure shift bias = 0.5 vs pure scale bias = 0.5 must give identical reg_loss across grids
    with torch.no_grad():
        dp16.offset_net.head.bias.copy_(torch.tensor([0.5, 0.0, 0.0, 0.0]))
        dp8.offset_net.head.bias.copy_(torch.tensor([0.5, 0.0, 0.0, 0.0]))
    dp16(x)
    reg_shift_16 = float(dp16.pop_reg_loss())
    dp8(x)
    reg_shift_8 = float(dp8.pop_reg_loss())

    with torch.no_grad():
        dp16.offset_net.head.bias.copy_(torch.tensor([0.0, 0.0, 0.5, 0.0]))
    dp16(x)
    reg_scale_16 = float(dp16.pop_reg_loss())

    assert reg_shift_16 == pytest.approx(reg_shift_8, rel=1e-5)
    assert reg_shift_16 == pytest.approx(reg_scale_16, rel=1e-5)


def test_sigreg_float32_under_fp16_and_bf16():
    """F6: SIGReg runs in float32 safely under bf16 autocast, pure bf16, and fp16."""
    from loss import SIGReg

    torch.manual_seed(13)
    sigreg = SIGReg(knots=17, num_proj=64)

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        z = torch.randn(4, 16, 32, dtype=dtype, requires_grad=True)
        val = sigreg(z)
        assert val.dtype == torch.float32
        assert torch.isfinite(val)
        val.backward()
        assert z.grad is not None and torch.isfinite(z.grad).all()

    z_ac = torch.randn(4, 16, 32, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        val_ac = sigreg(z_ac)
    assert val_ac.dtype == torch.float32 and torch.isfinite(val_ac)
    val_ac.backward()
    assert z_ac.grad is not None and torch.isfinite(z_ac.grad).all()


def test_level2_idm_on_simulated_config():
    """F7: Enabling IDM at level 2 on simulated L=2 configs targets latent_action_2 cleanly."""
    torch.manual_seed(14)
    cfg = _make_sim_cfg(
        num_levels=2,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        idm_levels=[1, 2],
        lambda_idm_l1=5.0,
    )
    cfg.level2.idm_coeff = 2.0
    model, losses = create_world_model(cfg)
    assert hasattr(model.get_level(1), "idm_loss_fn")
    assert hasattr(model.get_level(2), "idm_loss_fn")
    assert model.get_level(2).idm_loss_fn.idm.model[-1].out_features == 4

    harness = _DummyModule(model, losses)
    batch = {
        "pixels_level1": torch.randn(4, 7, 3, 64, 64),
        "action_level1": torch.randn(4, 7, 10),
    }
    out = hjepa_forward(harness, batch, "train", cfg, normalize_batch=lambda b: None)
    assert "train/idm_loss_level2" in harness.logged
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_grad_clip_per_level_groups_depatch_with_level1():
    """F11: level1 and level1_depatch_offset share one Level-1 gradient norm budget."""
    from hjepa_utils import clip_grad_norm_per_level

    p_main = torch.nn.Parameter(torch.zeros(4))
    p_off = torch.nn.Parameter(torch.zeros(4))
    p_l2 = torch.nn.Parameter(torch.zeros(4))
    p_main.grad = torch.ones(4) * 3.0
    p_off.grad = torch.ones(4) * 4.0
    p_l2.grad = torch.ones(4) * 5.0

    opt = torch.optim.SGD(
        [
            {"params": [p_main], "lr": 1e-3, "name": "level1"},
            {"params": [p_off], "lr": 2.5e-4, "name": "level1_depatch_offset"},
            {"params": [p_l2], "lr": 1e-4, "name": "level2"},
        ]
    )

    clip_grad_norm_per_level(opt, max_norm=1.0)
    l1_total_norm = torch.sqrt((p_main.grad**2).sum() + (p_off.grad**2).sum()).item()
    l2_total_norm = torch.sqrt((p_l2.grad**2).sum()).item()
    assert l1_total_norm == pytest.approx(1.0, rel=1e-5)
    assert l2_total_norm == pytest.approx(1.0, rel=1e-5)


def test_viz_depatch_non_fourroom_guard_and_canonical_enrichment():
    """F2: Non-FourRoom gating, exact 1.0x canonical enrichment, and disjoint overlap partition."""
    import numpy as np
    from scripts.viz_depatch import (
        _canonical_boxes,
        _resolve_env_mode,
        compute_foveation_concentration,
    )

    assert _resolve_env_mode("auto", "visual_antmaze_medium_stitch_val", {"pixels", "action", "xy"}) == "none"
    assert _resolve_env_mode("auto", "pusht_expert_val", {"pixels", "action", "state"}) == "none"
    assert _resolve_env_mode("auto", "fourroom_tp35_d1_val", {"pixels", "action", "xy", "distractor0_xy"}) == "fourroom"

    boxes = _canonical_boxes(batch_size=3, grid_size=16)

    # Non-FourRoom mode (agent_xy=None, distractor_xy=None) still reports global geometry stats
    stats_none = compute_foveation_concentration(boxes, img_size=64, agent_xy=None, distractor_xy=None)
    assert stats_none["by_radius_px"] == {}
    assert stats_none["global_mean_shift_patches"] == pytest.approx(0.0, abs=1e-6)
    assert stats_none["global_mean_linear_scale"] == pytest.approx(1.0, abs=1e-6)

    # Overlapping agent + multi-distractor near image border:
    # 1) disjoint masks must sum to 1.0; 2) canonical rigid grid must have exact 1.00x enrichment
    agent_xy = np.array([[20.0, 20.0], [100.0, 100.0], [200.0, 200.0]], dtype=np.float32)
    dist_xy = np.array(
        [
            [[25.0, 22.0], [150.0, 150.0]],
            [[105.0, 102.0], [np.nan, np.nan]],
            [[195.0, 198.0], [50.0, 50.0]],
        ],
        dtype=np.float32,
    )
    stats_fr = compute_foveation_concentration(
        boxes, img_size=224, agent_xy=agent_xy, distractor_xy=dist_xy, radii_px=(14.0, 28.0)
    )
    for r_key in ("r14", "r28"):
        r = stats_fr["by_radius_px"][r_key]
        total = r["agent_patch_frac"] + r["distractor_patch_frac"] + r["bg_patch_frac"]
        assert total == pytest.approx(1.0, abs=1e-6)
        assert r["agent_foveation_enrichment"] == pytest.approx(1.0, abs=1e-6)


def test_should_compute_erank_gating():
    """Verify SVD erank computation is throttled during fit and always on for val/unit-tests."""
    from types import SimpleNamespace
    from hjepa_utils import _should_compute_erank

    no_trainer = SimpleNamespace()
    assert _should_compute_erank(no_trainer, "fit") is True
    assert _should_compute_erank(no_trainer, "val") is True

    def _mod(step: int, log_every: int = 50, is_last: bool = False):
        return SimpleNamespace(
            _trainer=SimpleNamespace(
                global_step=step,
                log_every_n_steps=log_every,
                is_last_batch=is_last,
            )
        )

    assert _should_compute_erank(_mod(0), "fit") is True
    assert _should_compute_erank(_mod(1), "fit") is False
    assert _should_compute_erank(_mod(48), "fit") is False
    assert _should_compute_erank(_mod(49), "fit") is True
    assert _should_compute_erank(_mod(99), "fit") is True
    assert _should_compute_erank(_mod(17, is_last=True), "fit") is True
    assert _should_compute_erank(_mod(17, is_last=False), "val") is True


def test_depatch_branchless_anti_alias_parity_and_step0():
    """Branchless mipmap anti-aliasing preserves Step-0 identity and exact zoom-out blending."""
    torch.manual_seed(7)
    depatch = DeformablePatchEmbed(
        image_size=224,
        patch_size=14,
        in_chans=3,
        embed_dim=192,
        sample_k=7,
        anti_alias=True,
        checkpoint_grid_sample=False,
    )
    depatch_no_aa = DeformablePatchEmbed(
        image_size=224,
        patch_size=14,
        in_chans=3,
        embed_dim=192,
        sample_k=7,
        anti_alias=False,
        checkpoint_grid_sample=False,
    )
    depatch_no_aa.load_state_dict(depatch.state_dict())

    x = torch.randn(2, 3, 224, 224)
    # At Step 0 (sx=sy=1, eff_stride=2.0), alpha must be exact 0.0 -> matches no_aa identically
    out_aa = depatch(x)
    out_no_aa = depatch_no_aa(x)
    assert torch.allclose(out_aa, out_no_aa, atol=1e-6)

    # With zoom-out (sx, sy > 1 -> eff_stride > 2.0), anti_alias must differ and stay finite
    with torch.no_grad():
        depatch.offset_net.head.bias.copy_(torch.tensor([0.0, 0.0, 1.0, 1.0]))
        depatch_no_aa.offset_net.head.bias.copy_(torch.tensor([0.0, 0.0, 1.0, 1.0]))
    out_zoom_aa = depatch(x)
    out_zoom_no_aa = depatch_no_aa(x)
    assert torch.isfinite(out_zoom_aa).all()
    assert not torch.allclose(out_zoom_aa, out_zoom_no_aa, atol=1e-4)


def test_hdf5_dataset_strided_read_and_fork_safety(tmp_path):
    """HDF5Dataset reads strided frames bit-identically and closes/reopens handles safely across forks."""
    import pickle
    import h5py
    import numpy as np
    import stable_worldmodel as swm

    n_frames = 30
    pixels = np.arange(n_frames * 8 * 8 * 3, dtype=np.uint8).reshape(n_frames, 8, 8, 3)
    action = np.arange(n_frames * 2, dtype=np.float32).reshape(n_frames, 2)
    state = np.arange(n_frames * 4, dtype=np.float32).reshape(n_frames, 4)

    h5_path = tmp_path / "toy_ds.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("pixels", data=pixels)
        f.create_dataset("action", data=action)
        f.create_dataset("state", data=state)
        f.create_dataset("ep_len", data=np.array([n_frames], dtype=np.int64))
        f.create_dataset("ep_offset", data=np.array([0], dtype=np.int64))

    ds = swm.data.HDF5Dataset(
        name="toy_ds",
        keys_to_load=["pixels", "action", "state", "xy"],
        keys_to_cache=["action", "state"],
        keys_to_merge={"xy": {"key": "state", "start": 0, "end": 2}},
        cache_dir=tmp_path,
        level1={"frameskip": 5, "num_steps": 4},
    )
    # Must close h5_file after merge_col so forked/spawned workers open clean handles
    assert ds.h5_file is None

    sample = ds[2]  # ep=0, start=2, span=20 -> g_start=2, g_end=22, frameskip=5
    expected_pix = torch.from_numpy(pixels[2:22][::5]).permute(0, 3, 1, 2)
    expected_act = torch.from_numpy(action[2:22].reshape(4, 10))
    expected_xy = torch.from_numpy(state[2:22, 0:2][::5])
    assert torch.equal(sample["pixels_level1"], expected_pix)
    assert torch.equal(sample["action_level1"], expected_act)
    assert torch.equal(sample["xy_level1"], expected_xy)

    # Simulate inherited parent handle after fork() by mutating _h5_pid
    old_handle = ds.h5_file
    assert old_handle is not None
    ds._h5_pid = -1
    sample_forked = ds[2]
    assert ds.h5_file is not None and ds.h5_file is not old_handle
    assert torch.equal(sample_forked["pixels_level1"], expected_pix)
    old_handle.close()

    # Pickle round-trip (spawn multiprocessing) strips h5_file and reopens cleanly
    ds_unpickled = pickle.loads(pickle.dumps(ds))
    assert ds_unpickled.h5_file is None
    assert torch.equal(ds_unpickled[2]["pixels_level1"], expected_pix)
    ds.h5_file.close()
    ds_unpickled.h5_file.close()


def test_eval_chunk_sharding_partition():
    """Multi-GPU chunk sharding splits tasks into disjoint round-robin halves covering 0..N-1."""
    from planning_eval import _select_chunk_shard

    chunks = {i: f"tasks_{i:03d}-{i+1:03d}.json" for i in range(50)}
    assert _select_chunk_shard(chunks, None, None) == chunks

    s0 = _select_chunk_shard(chunks, num_shards=2, shard_idx=0)
    s1 = _select_chunk_shard(chunks, num_shards=2, shard_idx=1)
    assert len(s0) == 25 and len(s1) == 25
    assert set(s0.keys()).isdisjoint(set(s1.keys()))
    assert set(s0.keys()) | set(s1.keys()) == set(chunks.keys())

    with pytest.raises(ValueError):
        _select_chunk_shard(chunks, num_shards=2, shard_idx=None)
    with pytest.raises(ValueError):
        _select_chunk_shard(chunks, num_shards=2, shard_idx=2)


def test_idm_action_agg_mean_shape_and_grad():
    """idm_action_agg='mean' averages frameskip sub-actions and delivers gradients into DePatch."""
    from hjepa_utils import aggregate_level1_idm_action, resolve_level1_idm_action_agg

    torch.manual_seed(11)
    cfg = _make_sim_cfg(
        num_levels=1,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_sample_k=4,
        idm_levels=[1],
        lambda_idm_l1=1.0,
    )
    assert resolve_level1_idm_action_agg(cfg) == "stack"
    cfg.idm_action_agg = "mean"
    assert resolve_level1_idm_action_agg(cfg) == "mean"

    model, losses = create_world_model(cfg)
    jepa1 = model.get_level(1)
    # Output dim must be action_dim=2, not frameskip*action_dim=10
    assert jepa1.idm_loss_fn.idm.model[-1].out_features == 2

    raw_act = torch.arange(2 * 4 * 10, dtype=torch.float32).reshape(2, 4, 10)
    mean_act = aggregate_level1_idm_action(cfg, raw_act)
    assert mean_act.shape == (2, 4, 2)
    assert torch.allclose(mean_act, raw_act.reshape(2, 4, 5, 2).mean(dim=2))

    # Full forward + backward delivers finite non-zero gradients into DePatch offset_net
    mod = _DummyModule(model, losses)
    batch = {
        "pixels_level1": torch.randn(2, 4, 3, 64, 64),
        "action_level1": torch.randn(2, 4, 10),
    }
    out = hjepa_forward(mod, batch, "fit", cfg, normalize_batch=lambda b: None)
    assert "idm_loss_level1" in out and torch.isfinite(out["idm_loss_level1"])
    out["loss"].backward()
    depatch = _find_depatch_module(jepa1)
    assert depatch.offset_net.head.weight.grad is not None
    assert depatch.offset_net.head.weight.grad.abs().max().item() > 0.0

    cfg.idm_action_agg = "invalid_mode"
    with pytest.raises(ValueError):
        resolve_level1_idm_action_agg(cfg)


def test_probe_latents_metrics_on_synthetic_data():
    """Verify episode-disjoint Ridge probing and goal-distance correlation on synthetic data."""
    import numpy as np
    from scripts.probe_latents import (
        compute_goal_distance_correlations,
        fit_episode_disjoint_ridge_probe,
    )

    rng = np.random.default_rng(0)
    n_eps, ep_len = 20, 20
    ep_ids = np.repeat(np.arange(n_eps), ep_len)
    step_ids = np.tile(np.arange(ep_len) * 5, n_eps)

    # True 2D linear trajectory positions encoded linearly in 16D latent space + noise distractor
    pos = np.cumsum(rng.normal(size=(n_eps, ep_len, 2)), axis=1).reshape(-1, 2)
    proj = rng.normal(size=(2, 16))
    embs = pos @ proj + 0.01 * rng.normal(size=(len(pos), 16))
    noise_distractor = rng.normal(size=(len(pos), 2))

    r_pos = fit_episode_disjoint_ridge_probe(embs, pos, ep_ids, seed=42)
    r_dist = fit_episode_disjoint_ridge_probe(embs, noise_distractor, ep_ids, seed=42)
    assert r_pos["r2"] > 0.99 and r_pos["nmse"] < 0.01
    assert r_dist["r2"] < 0.15

    gd = compute_goal_distance_correlations(
        embs,
        {"xy": pos, "distractor0_xy": noise_distractor},
        ep_ids,
        step_ids,
        deltas=(5, 15, 30),
        seed=42,
    )
    assert gd["xy"]["pooled"]["spearman_rho"] > 0.85
    assert abs(gd["distractor0_xy"]["pooled"]["spearman_rho"]) < 0.25


def _find_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _set_loopback_gloo_ifname() -> None:
    import os
    import sys

    if "GLOO_SOCKET_IFNAME" not in os.environ:
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"


def _sigreg_ddp_worker(rank: int, world_size: int, port: int, x_full_np, out_dir: str) -> None:
    from datetime import timedelta
    import warnings
    import torch.distributed as dist
    from loss import SIGReg

    _set_loopback_gloo_ifname()
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(123)
        sigreg = SIGReg(knots=17, num_proj=32)
        b_local = x_full_np.shape[1] // world_size
        x_local = torch.tensor(
            x_full_np[:, rank * b_local : (rank + 1) * b_local, :],
            dtype=torch.float32,
            requires_grad=True,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loss = sigreg(x_local)
            loss.backward()
        autograd_warns = [
            str(w.message) for w in caught if "c10d::allreduce_" in str(w.message)
        ]
        # DDP divides gradients by world_size; scale here to match global-batch gradient
        grad_scaled = (x_local.grad.detach() / world_size).numpy()
        torch.save(
            {"rank": rank, "loss": float(loss.item()), "grad": grad_scaled, "warns": autograd_warns},
            Path(out_dir) / f"sigreg_rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _l2_depatch_ddp_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    from datetime import timedelta
    import warnings
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    _set_loopback_gloo_ifname()
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(42 + rank)
        cfg = _make_sim_cfg(
            num_levels=2,
            img_size=64,
            patch_size=4,
            patch_type="depatch",
            depatch_sample_k=4,
            idm_levels=[1],
            lambda_idm_l1=1.0,
        )
        cfg.level1.encoder.use_mask_token = False
        cfg.level1.encoder.depatch_checkpoint_grid_sample = False

        class _DDPWrap(torch.nn.Module):
            def __init__(self, model, losses):
                super().__init__()
                self.model = model
                for k, v in losses.items():
                    setattr(self, k, v)

            def log_dict(self, *args, **kwargs):
                pass

            def forward(self, batch):
                return hjepa_forward(self, batch, "fit", cfg, normalize_batch=lambda b: None)

        wm, losses = create_world_model(cfg)
        ddp = DDP(_DDPWrap(wm, losses), find_unused_parameters=False, broadcast_buffers=True)
        opt = torch.optim.AdamW(build_hjepa_param_groups(wm, cfg))

        autograd_warns = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(2):
                batch = {
                    "pixels_level1": torch.randn(2, 7, 3, 64, 64),
                    "action_level1": torch.randn(2, 7, 10),
                }
                opt.zero_grad()
                out = ddp(batch)
                out["loss"].backward()
                opt.step()
            autograd_warns = [
                str(w.message) for w in caught if "c10d::allreduce_" in str(w.message)
            ]
        torch.save(
            {"rank": rank, "loss": float(out["loss"].item()), "warns": autograd_warns},
            Path(out_dir) / f"l2_rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_depatch_checkpoint_grid_sample_and_no_mask_token_parity():
    """Verify depatch_checkpoint_grid_sample=False matches True and use_mask_token=False removes mask_token."""
    torch.manual_seed(0)
    vit_ckpt = create_hf_vit(
        size="tiny",
        patch_size=4,
        image_size=64,
        use_mask_token=False,
        patch_type="depatch",
        depatch_sample_k=4,
        depatch_checkpoint_grid_sample=True,
    )
    vit_nockpt = create_hf_vit(
        size="tiny",
        patch_size=4,
        image_size=64,
        use_mask_token=False,
        patch_type="depatch",
        depatch_sample_k=4,
        depatch_checkpoint_grid_sample=False,
    )
    assert not hasattr(vit_ckpt.embeddings, "mask_token") or vit_ckpt.embeddings.mask_token is None
    assert vit_ckpt.embeddings.patch_embeddings.checkpoint_grid_sample is True
    assert vit_nockpt.embeddings.patch_embeddings.checkpoint_grid_sample is False
    vit_nockpt.load_state_dict(vit_ckpt.state_dict())

    x = torch.randn(2, 3, 64, 64)
    out1 = vit_ckpt(x, interpolate_pos_encoding=True).last_hidden_state
    out2 = vit_nockpt(x, interpolate_pos_encoding=True).last_hidden_state
    assert torch.allclose(out1, out2, atol=1e-6)

    out1.square().mean().backward()
    out2.square().mean().backward()
    for (n1, p1), (n2, p2) in zip(vit_ckpt.named_parameters(), vit_nockpt.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch on {n1}"


def test_sigreg_ddp_gradient_equivalence_and_zero_autograd_warnings(tmp_path):
    """Verify coalesced no-grad SIGReg all_reduce matches global-batch gradients with zero autograd warnings."""
    import numpy as np
    import torch.multiprocessing as mp
    from loss import SIGReg

    rng = np.random.default_rng(7)
    x_full_np = rng.standard_normal((4, 8, 16)).astype(np.float32)

    # Single-process reference on the exact same random projection seed (123)
    torch.manual_seed(123)
    sigreg_ref = SIGReg(knots=17, num_proj=32)
    x_ref = torch.tensor(x_full_np, dtype=torch.float32, requires_grad=True)
    loss_ref = sigreg_ref(x_ref)
    loss_ref.backward()
    grad_ref = x_ref.grad.detach().numpy()

    port = _find_free_port()
    mp.spawn(_sigreg_ddp_worker, args=(2, port, x_full_np, str(tmp_path)), nprocs=2, join=True)
    results = [
        torch.load(tmp_path / f"sigreg_rank{r}.pt", map_location="cpu", weights_only=False)
        for r in range(2)
    ]

    for res in results:
        assert not res["warns"], f"Rank {res['rank']} emitted c10d::allreduce_ warning: {res['warns']}"
        assert res["loss"] == pytest.approx(float(loss_ref.item()), rel=1e-5, abs=1e-5)

    grad_ddp = np.concatenate([r["grad"] for r in results], axis=1)
    assert np.allclose(grad_ddp, grad_ref, atol=1e-5, rtol=1e-4)


def test_l2_depatch_ddp_no_unused_parameters(tmp_path):
    """Verify 2-rank DDP with find_unused_parameters=False runs L2 DePatch+IDM cleanly."""
    import torch.multiprocessing as mp

    port = _find_free_port()
    mp.spawn(_l2_depatch_ddp_worker, args=(2, port, str(tmp_path)), nprocs=2, join=True)
    for r in range(2):
        res = torch.load(tmp_path / f"l2_rank{r}.pt", map_location="cpu", weights_only=False)
        assert not res["warns"], f"Rank {res['rank']} emitted c10d::allreduce_ warning: {res['warns']}"
        assert res["loss"] == res["loss"] and res["loss"] >= 0.0


def test_select_device_auto_avoids_mps():
    """Verify auto device selection avoids Apple Silicon MPS (grid_sample border unsupported)."""
    from scripts.probe_latents import _select_device as probe_select_device
    from scripts.viz_depatch import _select_device as viz_select_device

    assert probe_select_device("auto").type in ("cuda", "cpu")
    assert viz_select_device("auto").type in ("cuda", "cpu")


@pytest.mark.parametrize("img_size,patch_size,expected_k", [(224, 14, 8), (64, 4, 4)])
def test_depatch_v2_step0_exact_identity(img_size, patch_size, expected_k):
    """DePatch v2 preserves exact Step-0 rigid-grid identity across 224/P=14 and 64/P=4."""
    torch.manual_seed(0)
    vit = create_hf_vit(
        size="tiny",
        patch_size=patch_size,
        image_size=img_size,
        use_mask_token=False,
        patch_type="depatch",
        depatch_version="v2",
    )
    depatch = vit.embeddings.patch_embeddings
    assert isinstance(depatch, DeformablePatchEmbed)
    assert isinstance(depatch.offset_net, _OffsetNetV2)
    assert depatch.sample_k == expected_k
    assert depatch.anti_alias_mode == "smoothstep"
    assert depatch.normalize_geom_feat is True
    assert depatch.scale_balance_weight == pytest.approx(0.01)

    x = torch.randn(2, 3, img_size, img_size)
    _ = vit(x, interpolate_pos_encoding=True)
    boxes = depatch.last_patch_boxes
    assert boxes is not None
    assert torch.allclose(boxes[..., 0], depatch.base_cx.expand_as(boxes[..., 0]), atol=1e-6)
    assert torch.allclose(boxes[..., 1], depatch.base_cy.expand_as(boxes[..., 1]), atol=1e-6)
    assert torch.allclose(boxes[..., 2], torch.full_like(boxes[..., 2], depatch.hw_0), atol=1e-6)
    assert torch.allclose(boxes[..., 3], torch.full_like(boxes[..., 3], depatch.hh_0), atol=1e-6)
    assert depatch.last_metrics["mean_abs_shift"].item() == pytest.approx(0.0, abs=1e-6)
    assert depatch.last_metrics["mean_scale"].item() == pytest.approx(1.0, abs=1e-6)
    assert depatch.last_metrics["zoom_in_frac"].item() == pytest.approx(0.0, abs=1e-6)
    assert depatch.last_metrics["zoom_out_frac"].item() == pytest.approx(0.0, abs=1e-6)


def test_depatch_v2_kink_free_symmetric_scale_gradient():
    """On P=14, K=8 (base stride 1.75), smoothstep alpha is strictly zero around s=1.0."""
    dp_smooth = DeformablePatchEmbed(
        image_size=224,
        patch_size=14,
        offset_arch="v2",
        anti_alias=True,
        anti_alias_mode="smoothstep",
        scale_balance_weight=0.0,
    )
    dp_no_aa = DeformablePatchEmbed(
        image_size=224,
        patch_size=14,
        offset_arch="v2",
        anti_alias=False,
        scale_balance_weight=0.0,
    )
    assert dp_smooth.sample_k == 8

    # High-frequency checkerboard edge input so any mipmap avg_pool2d blending is immediately visible
    torch.manual_seed(1)
    x = torch.randn(1, 3, 224, 224)
    n = dp_smooth.num_patches
    cx = dp_smooth.base_cx.clone()
    cy = dp_smooth.base_cy.clone()

    for s_val in (0.99, 1.0, 1.01, 1.14):
        s = torch.full((1, n), s_val)
        p_aa = dp_smooth._sample_patches(x, cx, cy, s, s, torch.float32)
        p_raw = dp_no_aa._sample_patches(x, cx, cy, s, s, torch.float32)
        assert torch.allclose(p_aa, p_raw, atol=1e-6), f"Unexpected AA activation at s={s_val}"

    # Verify smoothstep engages smoothly above eff_stride > 2.0 (s > 1.143)
    s_hi = torch.full((1, n), 1.6)
    p_hi_aa = dp_smooth._sample_patches(x, cx, cy, s_hi, s_hi, torch.float32)
    p_hi_raw = dp_no_aa._sample_patches(x, cx, cy, s_hi, s_hi, torch.float32)
    assert (p_hi_aa - p_hi_raw).abs().max() > 1e-2

    # Verify clean finite scale gradients both below and above s=1.0
    for s_val in (0.8, 1.5):
        s = torch.full((1, n), s_val, requires_grad=True)
        out = dp_smooth._sample_patches(x, cx, cy, s, s, torch.float32)
        out.square().mean().backward()
        assert s.grad is not None and torch.isfinite(s.grad).all()
        assert s.grad.abs().sum() > 0


def test_depatch_v2_scale_balance_loss_foveation_invariance():
    """Scale balance loss penalizes uniform zoom-out while staying 0 for balanced foveation."""
    dp = DeformablePatchEmbed(
        image_size=64,
        patch_size=4,
        offset_arch="v2",
        scale_balance_weight=0.01,
    )
    x = torch.randn(2, 3, 64, 64)

    # 1. Uniform zoom-out -> scale_balance_loss > 0
    with torch.no_grad():
        dp.offset_net.head.bias.copy_(torch.tensor([0.0, 0.0, 0.4, 0.4]))
    _ = dp(x)
    sb_uniform = dp.pop_scale_balance_loss()
    assert sb_uniform is not None and sb_uniform.item() > 0.02
    assert dp.last_metrics["zoom_out_frac"].item() > 0.99

    # 2. Balanced foveation (half zoom-in, half zoom-out with zero mean log_s) -> ~0
    with torch.no_grad():
        dp.offset_net.head.bias.zero_()
    gh, gw = dp.grid_size
    n = dp.num_patches
    half = n // 2
    with torch.no_grad():
        dp.offset_net.coord_grid.zero_()
    # Inject exact antisymmetric raw offsets via temporary hook on head
    handle = dp.offset_net.head.register_forward_hook(
        lambda _mod, _inp, out: out
        + torch.cat(
            [
                out.new_zeros(out.size(0), 2, gh, gw),
                torch.cat(
                    [
                        out.new_full((out.size(0), 2, gh // 2, gw), -0.6),
                        out.new_full((out.size(0), 2, gh - gh // 2, gw), 0.6),
                    ],
                    dim=2,
                ),
            ],
            dim=1,
        )
    )
    try:
        _ = dp(x)
    finally:
        handle.remove()
    sb_balanced = dp.pop_scale_balance_loss()
    assert sb_balanced is not None and sb_balanced.item() < 1e-6
    assert dp.last_metrics["zoom_in_frac"].item() == pytest.approx(half / float(n), abs=1e-3)
    assert dp.last_metrics["zoom_out_frac"].item() == pytest.approx(1.0 - half / float(n), abs=1e-3)

    # 3. Wired into hjepa_forward with non-zero gradients into offset_net
    cfg = _make_sim_cfg(
        num_levels=1,
        img_size=64,
        patch_size=4,
        patch_type="depatch",
        depatch_version="v2",
        depatch_offset_lr_mult=None,
        depatch_scale_balance_weight=0.05,
        idm_levels=[],
        lambda_idm_l1=0.0,
    )
    assert get_depatch_offset_lr_mult(cfg) == pytest.approx(1.0)
    wm, losses = create_world_model(cfg)
    dp_wm = _find_depatch_module(wm.get_level(1))
    with torch.no_grad():
        dp_wm.offset_net.head.bias.copy_(torch.tensor([0.0, 0.0, 0.3, 0.3]))

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = wm
            for k, v in losses.items():
                setattr(self, k, v)

        def log_dict(self, *args, **kwargs):
            pass

    batch = {"pixels_level1": torch.randn(2, 4, 3, 64, 64), "action_level1": torch.randn(2, 4, 10)}
    out = hjepa_forward(_Wrap(), batch, "fit", cfg, normalize_batch=lambda b: None)
    assert "depatch_scale_balance_loss_level1" in out
    out["loss"].backward()
    assert dp_wm.offset_net.head.bias.grad is not None
    assert dp_wm.offset_net.head.bias.grad.abs().sum() > 0


def test_depatch_v2_normalized_geom_feat_and_global_shift_grad():
    """geom_feat is bounded in [-1, 1] and global MHSA propagates distant object signals."""
    dp_v1 = DeformablePatchEmbed(
        image_size=224,
        patch_size=14,
        offset_arch="v1",
        normalize_geom_feat=False,
    )
    dp_v2 = DeformablePatchEmbed(
        image_size=224,
        patch_size=14,
        offset_arch="v2",
        normalize_geom_feat=True,
    )

    captured_geom: list[torch.Tensor] = []
    h_geom = dp_v2.geom_pos_mlp[0].register_forward_hook(
        lambda _m, inp, _o: captured_geom.append(inp[0].detach())
    )
    with torch.no_grad():
        dp_v2.offset_net.head.bias.copy_(torch.tensor([10.0, -10.0, 10.0, -10.0]))
    try:
        _ = dp_v2(torch.randn(1, 3, 224, 224))
    finally:
        h_geom.remove()
    assert captured_geom and captured_geom[0].min() >= -1.0 - 1e-6 and captured_geom[0].max() <= 1.0 + 1e-6
    assert abs(captured_geom[0][..., 0].max().item() - captured_geom[0][..., 2].max().item()) < 0.1

    # Global context + CoordConv proof: moving an interior off-RF object from grid (2, 2)
    # to (2, 8) preserves GroupNorm histogram stats & zero-padding boundary counts and stays
    # outside bottom-right cell [15, 15]'s 5x5 RF, so v1 is completely blind to position
    # while v2 detects the shift via CoordConv + grid MHSA.
    torch.manual_seed(3)
    torch.nn.init.normal_(dp_v1.offset_net.head.weight, std=0.05)
    torch.nn.init.normal_(dp_v2.offset_net.head.weight, std=0.05)

    x_a = torch.zeros(1, 3, 224, 224)
    x_a[:, :, 28:42, 28:42] = 2.0
    x_b = torch.zeros(1, 3, 224, 224)
    x_b[:, :, 28:42, 112:126] = 2.0
    with torch.no_grad():
        diff_v1 = (dp_v1.offset_net(x_a)[0, :, -1, -1] - dp_v1.offset_net(x_b)[0, :, -1, -1]).abs().max().item()
        diff_v2 = (dp_v2.offset_net(x_a)[0, :, -1, -1] - dp_v2.offset_net(x_b)[0, :, -1, -1]).abs().max().item()
    assert diff_v1 < 2e-4
    assert diff_v2 > 4.0 * max(diff_v1, 1e-6)

    x2 = x_a.clone().requires_grad_(True)
    dp_v2.offset_net(x2)[0, 0, -1, -1].backward()
    assert x2.grad[:, :, 28:42, 28:42].abs().sum().item() > 0.0


def _v2_depatch_ddp_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    from datetime import timedelta
    import warnings
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    _set_loopback_gloo_ifname()
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(42 + rank)
        cfg = _make_sim_cfg(
            num_levels=2,
            img_size=64,
            patch_size=4,
            patch_type="depatch",
            depatch_version="v2",
            depatch_offset_lr_mult=None,
            depatch_scale_balance_weight=0.01,
            predictor_action_noise_std=0.05,
            idm_levels=[1],
            lambda_idm_l1=1.0,
        )
        cfg.level1.encoder.use_mask_token = False
        cfg.level1.encoder.depatch_checkpoint_grid_sample = False

        class _DDPWrap(torch.nn.Module):
            def __init__(self, model, losses):
                super().__init__()
                self.model = model
                for k, v in losses.items():
                    setattr(self, k, v)

            def log_dict(self, *args, **kwargs):
                pass

            def forward(self, batch):
                return hjepa_forward(self, batch, "fit", cfg, normalize_batch=lambda b: None)

        wm, losses = create_world_model(cfg)
        groups = build_hjepa_param_groups(wm, cfg)
        off_grp = next(g for g in groups if g["name"] == "level1_depatch_offset")
        assert off_grp["lr"] == pytest.approx(float(cfg.level1.lr) * 1.0)
        ddp = DDP(_DDPWrap(wm, losses), find_unused_parameters=False, broadcast_buffers=True)
        opt = torch.optim.AdamW(groups)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(2):
                batch = {
                    "pixels_level1": torch.randn(2, 7, 3, 64, 64),
                    "action_level1": torch.randn(2, 7, 10),
                }
                opt.zero_grad()
                out = ddp(batch)
                out["loss"].backward()
                opt.step()
            autograd_warns = [
                str(w.message) for w in caught if "c10d::allreduce_" in str(w.message)
            ]

        dp = _find_depatch_module(wm.get_level(1))
        assert dp is not None and isinstance(dp.offset_net, _OffsetNetV2)
        qkv_grad = float(dp.offset_net.global_ctx.qkv.weight.grad.abs().sum().item())
        torch.save(
            {
                "rank": rank,
                "loss": float(out["loss"].item()),
                "warns": autograd_warns,
                "qkv_grad": qkv_grad,
            },
            Path(out_dir) / f"v2_rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_depatch_v2_ddp_zero_unused_params(tmp_path):
    """Verify 2-rank DDP with find_unused_parameters=False runs DePatch v2 + scale balance + noise cleanly."""
    import torch.multiprocessing as mp

    port = _find_free_port()
    mp.spawn(_v2_depatch_ddp_worker, args=(2, port, str(tmp_path)), nprocs=2, join=True)
    for r in range(2):
        res = torch.load(tmp_path / f"v2_rank{r}.pt", map_location="cpu", weights_only=False)
        assert not res["warns"], f"Rank {res['rank']} emitted c10d::allreduce_ warning: {res['warns']}"
        assert res["loss"] == res["loss"] and res["loss"] >= 0.0
        assert res["qkv_grad"] > 0.0


def test_depatch_v1_checkpoint_backwards_compat():
    """Simulate a legacy pickled v1 DeformablePatchEmbed missing new v2 attributes."""
    dp = DeformablePatchEmbed(image_size=64, patch_size=4, offset_arch="v1")
    for legacy_missing in (
        "offset_arch",
        "anti_alias_mode",
        "normalize_geom_feat",
        "scale_balance_weight",
        "_last_scale_balance_loss",
    ):
        if hasattr(dp, legacy_missing):
            delattr(dp, legacy_missing)
    x = torch.randn(2, 3, 64, 64)
    out = dp(x)
    assert out.shape == (2, dp.num_patches, dp.embed_dim)
    assert dp.pop_scale_balance_loss() is None
    assert dp.pop_reg_loss() is None
    out.square().mean().backward()
    assert dp.offset_net.head.weight.grad is not None


def test_gradient_solver_layernorm_manifold_projection():
    """Verify action_manifold_proj='layernorm' keeps level>1 GD actions on the LayerNorm sphere."""
    import gymnasium as gym
    from types import SimpleNamespace
    from stable_worldmodel.solver.gd import GradientSolver

    ln = torch.nn.LayerNorm(4, elementwise_affine=True, eps=1e-6)
    with torch.no_grad():
        ln.weight.copy_(torch.tensor([1.5, 0.8, 1.2, 0.5]))
        ln.bias.copy_(torch.tensor([0.1, -0.2, 0.05, 0.0]))
    q_samples = ln(torch.randn(64, 4))

    class _MockL2Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.level = 2

        def get_latent_action_queue(self):
            return q_samples

        def get_action_manifold_norm(self):
            return ln

        def rollout(self, info_dict, action_candidates):
            out = dict(info_dict)
            out["predicted_embed_0"] = action_candidates
            return out

        def get_cost(self, info_dict, action_candidates):
            del info_dict
            # Pull toward an off-manifold corner [5, 5, 5, 5] so unconstrained GD tries to leave sphere
            target = action_candidates.new_full((1, 1, 1, 4), 5.0)
            return ((action_candidates - target) ** 2).sum(dim=(-2, -1))

    plan_cfg = SimpleNamespace(
        horizon=3,
        receding_horizon=1,
        action_block=1,
        action_dim=4,
        cost_last_n=1,
        intermediate_cost_weight=1.0,
    )
    act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=float)

    solver_ln = GradientSolver(
        model=_MockL2Model(),
        n_steps=10,
        min_its=10,
        num_samples=8,
        action_noise=0.1,
        action_manifold_proj="layernorm",
        device="cpu",
        seed=42,
        optimizer_cls=torch.optim.AdamW,
        optimizer_kwargs={"lr": 0.5},
    )
    solver_ln.configure(action_space=act_space, n_envs=2, config=plan_cfg, level=2)
    dummy_info = {"embed_0": torch.zeros(2, 1, 4), "goal_embed_0": torch.zeros(2, 1, 4)}
    res_ln = solver_ln.solve(info_dict=dummy_info, planning_horizon=3)
    act_ln = res_ln["actions"]  # [2, 3, 4]
    with torch.no_grad():
        # Verify idempotent retraction onto the LayerNorm affine ellipsoid {w*u + b : mean(u)=0, var(u)=1}
        u_proj = (act_ln - ln.bias) / ln.weight
        assert torch.allclose(act_ln, ln(u_proj), atol=1e-5)

    # Default None preserves legacy box clamping behavior
    solver_box = GradientSolver(
        model=_MockL2Model(),
        n_steps=10,
        min_its=10,
        num_samples=8,
        action_noise=0.0,
        action_manifold_proj=None,
        device="cpu",
        seed=42,
        optimizer_cls=torch.optim.AdamW,
        optimizer_kwargs={"lr": 0.5},
    )
    solver_box.configure(action_space=act_space, n_envs=2, config=plan_cfg, level=2)
    res_box = solver_box.solve(info_dict=dummy_info, planning_horizon=3)
    act_box = res_box["actions"]
    u_box = (act_box - ln.bias) / ln.weight
    assert not torch.allclose(act_box, ln(u_box), atol=1e-3)


def test_probe_latents_group_kfold_and_test_episode_warning():
    """Verify probe_latents uses episode-grouped CV and warns on <10 test episodes."""
    import numpy as np
    from scripts.probe_latents import fit_episode_disjoint_ridge_probe

    rng = np.random.default_rng(7)
    w_true = np.array([2.0, -1.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)

    # 12 episodes -> 80/20 gives 10 train, 2 test episodes (<10 -> RuntimeWarning)
    ep_small = np.repeat(np.arange(12), 10)
    x_small = rng.normal(size=(len(ep_small), 6))
    y_small = (x_small @ w_true)[:, None] + 0.05 * rng.normal(size=(len(ep_small), 1))
    with pytest.warns(RuntimeWarning, match="held-out test episodes"):
        res_small = fit_episode_disjoint_ridge_probe(x_small, y_small, ep_small, seed=42)
    assert res_small["cv_mode"] == "GroupKFold-5"
    assert res_small["n_train_episodes"] == 10
    assert res_small["n_test_episodes"] == 2
    assert res_small["r2"] > 0.9

    # 50 episodes -> 40 train, 10 test episodes (>=10, no low-test-episode warning)
    ep_large = np.repeat(np.arange(50), 8)
    x_large = rng.normal(size=(len(ep_large), 6))
    y_large = (x_large @ w_true)[:, None] + 0.05 * rng.normal(size=(len(ep_large), 1))
    res_large = fit_episode_disjoint_ridge_probe(x_large, y_large, ep_large, seed=42)
    assert res_large["cv_mode"] == "GroupKFold-5"
    assert res_large["n_train_episodes"] == 40
    assert res_large["n_test_episodes"] == 10
    assert res_large["r2"] > 0.9


def test_probe_latents_hs1_rollout_parity_with_jepa_rollout(tmp_path):
    """Verify evaluate_open_loop_rollout(history_size=1) matches JEPA.rollout(history_size=1)."""
    import h5py
    import numpy as np
    from scripts.probe_latents import _normalize_pixels, evaluate_open_loop_rollout

    torch.manual_seed(0)
    cfg = _make_sim_cfg(num_levels=1, img_size=56, patch_size=14, patch_type="conv", idm_levels=[])
    world_model, _ = create_world_model(cfg)
    jepa = world_model.get_level(1).eval()

    rng = np.random.default_rng(123)
    h5_path = tmp_path / "val.h5"
    n_steps = 20
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("pixels", data=rng.integers(0, 255, size=(n_steps, 56, 56, 3), dtype=np.uint8))
        h5f.create_dataset("action", data=rng.normal(size=(n_steps, 2)).astype(np.float32))
        h5f.create_dataset("ep_len", data=np.array([n_steps], dtype=np.int64))
        h5f.create_dataset("ep_offset", data=np.array([0], dtype=np.int64))

    frameskip = 5
    horizon = 2
    total_frames = 1 + horizon
    span = total_frames * frameskip
    with h5py.File(h5_path, "r") as h5f:
        res = evaluate_open_loop_rollout(
            jepa,
            h5f,
            normalizer=None,
            frameskip=frameskip,
            history_size=1,
            max_horizon=horizon,
            num_clips=1,
            batch_size=1,
            device=torch.device("cpu"),
            seed=42,
        )
        assert res["history_size"] == 1
        assert res["horizons"] == [1, 2]

        clip_rng = np.random.default_rng(42)
        ep = int(clip_rng.choice(np.array([0])))
        st = int(clip_rng.integers(0, (n_steps - span) + 1))
        g0 = int(ep * 0 + st)
        frame_idxs = [g0 + k * frameskip for k in range(total_frames)]
        pix_np = np.stack([h5f["pixels"][idx] for idx in frame_idxs], axis=0)
        x = _normalize_pixels(pix_np, device=torch.device("cpu")).reshape(1, total_frames, 3, 56, 56)
        act_slice = torch.from_numpy(
            h5f["action"][g0 : g0 + span].astype(np.float32).reshape(1, total_frames, -1)
        )
        with torch.no_grad():
            gt_emb = jepa.encoder.encode_info({"pixels": x}, key="pixels", allow_cls_token=True)["embed"]
            gt_emb = gt_emb.reshape(1, total_frames, -1).float()
            ro_out = jepa.rollout(
                {"pixels": x[:, :1].unsqueeze(2)},
                act_slice[:, :horizon].unsqueeze(1),
                history_size=1,
            )
            preds = ro_out["predicted_embed_0"][0, 0, 1:]  # (2, D)
            targets = gt_emb[0, 1:]  # (2, D)
            expected_mse = ((preds - targets) ** 2).mean(dim=-1).tolist()

    assert res["mse"] == pytest.approx(expected_mse, rel=1e-5, abs=1e-6)


def test_grad_clip_module_fp16_unscale_and_none_guard():
    """Verify GradClipModule unscales FP16 gradients before per-level clipping and handles None."""
    from types import SimpleNamespace
    from main_hjepa import GradClipModule

    param = torch.nn.Parameter(torch.ones(4))
    param.grad = torch.full((4,), 65536.0 * 0.25)  # Unscaled norm = 0.5 <= max_norm(1.0)
    optimizer = torch.optim.SGD([{"params": [param], "name": "level1"}], lr=0.1)

    unscale_calls = []

    class _FakeScaler:
        def unscale_(self, opt):
            unscale_calls.append(opt)
            for group in opt.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad.div_(65536.0)

    module = GradClipModule.__new__(GradClipModule)
    torch.nn.Module.__init__(module)
    module._train_cfg = {"grad_clip_per_level": True}
    module._trainer = SimpleNamespace(scaler=None, precision_plugin=SimpleNamespace(scaler=_FakeScaler()))

    # gradient_clip_val=None must be a safe no-op
    module.clip_gradients(optimizer, gradient_clip_val=None)
    assert len(unscale_calls) == 0

    # With max_norm=1.0, unscale_ runs first so real norm (0.5) is not scaled down by 65536x
    module.clip_gradients(optimizer, gradient_clip_val=1.0)
    assert len(unscale_calls) == 1
    assert torch.allclose(param.grad, torch.full((4,), 0.25), atol=1e-6)


def test_gradient_solver_step0_layernorm_retraction_and_seq_mlp_hook():
    """Verify Step-0 GD retraction on LayerNorm manifold (incl. negative tiny weight) and SequenceMLPEncoder hook."""
    import gymnasium as gym
    from types import SimpleNamespace
    from hierarchical_solver import LevelCostModel
    from models.encoders.seq_encoder import SequenceMLPEncoder
    from stable_worldmodel.solver.gd import GradientSolver

    ln = torch.nn.LayerNorm(4, elementwise_affine=True, eps=1e-6)
    with torch.no_grad():
        ln.weight.copy_(torch.tensor([-0.7, 0.8, 1.2, 0.5]))
        ln.bias.copy_(torch.tensor([0.1, -0.2, 0.05, 0.0]))
    q_samples = ln(torch.randn(32, 4))

    seen_step0 = []

    class _MockL2Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.level = 2

        def get_latent_action_queue(self):
            return q_samples

        def get_action_manifold_norm(self):
            return ln

        def rollout(self, info_dict, action_candidates):
            out = dict(info_dict)
            out["predicted_embed_0"] = action_candidates
            return out

        def get_cost(self, info_dict, action_candidates):
            del info_dict
            if not seen_step0:
                seen_step0.append(action_candidates.detach().clone())
            return (action_candidates ** 2).sum(dim=(-2, -1))

    plan_cfg = SimpleNamespace(
        horizon=2,
        receding_horizon=1,
        action_block=1,
        action_dim=4,
        cost_last_n=1,
        intermediate_cost_weight=1.0,
    )
    act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=float)
    solver = GradientSolver(
        model=_MockL2Model(),
        n_steps=1,
        min_its=1,
        num_samples=4,
        action_noise=0.5,
        action_manifold_proj="layernorm",
        device="cpu",
        seed=42,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={"lr": 0.1},
    )
    solver.configure(action_space=act_space, n_envs=1, config=plan_cfg, level=2)
    solver.solve(info_dict={"embed_0": torch.zeros(1, 1, 4), "goal_embed_0": torch.zeros(1, 1, 4)}, planning_horizon=2)

    assert len(seen_step0) == 1
    with torch.no_grad():
        act0 = seen_step0[0]
        u0 = (act0 - ln.bias) / ln.weight
        assert torch.allclose(act0, ln(u0), atol=1e-5)

    # Verify sign-preserving tiny-weight clamping directly on _project_layernorm_manifold
    ln_tiny = torch.nn.LayerNorm(4, elementwise_affine=True, eps=1e-6)
    with torch.no_grad():
        ln_tiny.weight.copy_(torch.tensor([-1e-8, 0.8, 1.2, 0.5]))
        ln_tiny.bias.copy_(torch.tensor([0.1, -0.2, 0.05, 0.0]))
    x_tiny = torch.tensor([[0.1 - 1e-8, -0.2, 0.05, 0.0]])
    GradientSolver._project_layernorm_manifold(x_tiny, ln_tiny)
    assert torch.isfinite(x_tiny).all()
    assert (x_tiny[0, 0] - ln_tiny.bias[0]).item() < 0.0

    # SequenceMLPEncoder trailing norm discovery via LevelCostModel
    seq_mlp = SequenceMLPEncoder(output_dim=4, hidden_dims=[8], input_dim=2, temporal_stride=2, final_ln=True)
    cost_model = LevelCostModel(model=SimpleNamespace(level=2, action_encoder=seq_mlp), upper_models=[])
    assert cost_model.get_action_manifold_norm() is seq_mlp.net.final_norm


def test_depatch_fixed_scale_static_overlap_control():
    """Verify fixed_scale freezes offset_net, skips regularizers, and wires cleanly via create_hf_vit."""
    dp = DeformablePatchEmbed(
        image_size=56,
        patch_size=14,
        in_chans=3,
        embed_dim=32,
        fixed_scale=1.25,
        reg_weight=0.5,
        scale_balance_weight=0.5,
    )
    dp.train()
    assert all(not p.requires_grad for p in dp.offset_net.parameters())

    x = torch.randn(2, 3, 56, 56)
    tokens = dp(x)
    assert tokens.shape == (2, 16, 32)
    assert dp.last_metrics["mean_abs_shift"].item() == pytest.approx(0.0, abs=1e-7)
    assert dp.last_metrics["mean_scale"].item() == pytest.approx(1.25, abs=1e-6)
    assert dp.last_metrics["min_scale"].item() == pytest.approx(1.25, abs=1e-6)
    assert dp.last_metrics["max_scale"].item() == pytest.approx(1.25, abs=1e-6)
    assert dp.pop_reg_loss() is None
    assert dp.pop_scale_balance_loss() is None

    tokens.square().mean().backward()
    assert dp.projection.weight.grad is not None
    assert all(p.grad is None for p in dp.offset_net.parameters())

    vit = create_hf_vit(
        size="tiny",
        image_size=56,
        patch_size=14,
        patch_type="depatch",
        depatch_version="v2",
        depatch_fixed_scale=1.25,
    )
    assert vit.embeddings.patch_embeddings.fixed_scale == pytest.approx(1.25)

