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
    hjepa_forward,
)
from models.depatch import DeformablePatchEmbed
from models.encoders.hf_vit import create_hf_vit


def _make_sim_cfg(
    *,
    num_levels: int = 1,
    img_size: int = 224,
    patch_size: int = 14,
    patch_type: str = "depatch",
    depatch_sample_k: int | None = None,
    depatch_offset_lr_mult: float = 0.25,
    depatch_reg_weight: float = 0.0,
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
                    "depatch_sample_k": depatch_sample_k,
                    "depatch_max_shift_patches": 1.5,
                    "depatch_max_scale": 2.0,
                    "depatch_offset_lr_mult": depatch_offset_lr_mult,
                    "depatch_reg_weight": depatch_reg_weight,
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
            "depatch_sample_k": depatch_sample_k,
            "depatch_max_shift_patches": 1.5,
            "depatch_max_scale": 2.0,
            "depatch_offset_lr_mult": depatch_offset_lr_mult,
            "depatch_reg_weight": depatch_reg_weight,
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
