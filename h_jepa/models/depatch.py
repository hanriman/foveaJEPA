"""Deformable Patch Embedding (DePatch) for Level-1 ViT encoders."""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_2tuple(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected 2-tuple, got {value}")
        return int(value[0]), int(value[1])
    v = int(value)
    return (v, v)


def _disable_autocast(device: torch.device):
    """Disable AMP autocast portably across CUDA, CPU, and MPS."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _is_autocast_active(device: torch.device) -> bool:
    if device.type in ("cuda", "cpu"):
        return bool(torch.is_autocast_enabled(device.type))
    return False


class _OffsetNet(nn.Module):
    """Lightweight CNN predicting per-patch raw (dx, dy, ds_x, ds_y) on the GxG grid.

    Uses a stride-P stem followed by two 3x3 spatial context convs (5x5 patch receptive
    field >= max_shift=1.5 patches) and an exact zero-initialized 1x1 output head so
    Step 0 is an exact identity rigid grid.
    """

    def __init__(
        self,
        in_chans: int,
        hidden_dim: int,
        patch_size: tuple[int, int],
    ) -> None:
        super().__init__()
        num_groups = 8 if hidden_dim % 8 == 0 else (4 if hidden_dim % 4 == 0 else 1)
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, hidden_dim, kernel_size=patch_size, stride=patch_size),
            nn.GroupNorm(num_groups, hidden_dim),
            nn.GELU(),
        )
        self.ctx1 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, hidden_dim),
            nn.GELU(),
        )
        self.ctx2 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Conv2d(hidden_dim, 4, kernel_size=1)
        # CRITICAL: Exact zero init so Step 0 is an exact identity rigid grid.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.ctx1(h)
        h = h + self.ctx2(h)
        return self.head(h)


class DeformablePatchEmbed(nn.Module):
    """Fixed-token-count, fully differentiable Deformable Patch Embedding.

    Drop-in replacement for HuggingFace ``ViTPatchEmbeddings``:
    accepts ``pixel_values`` of shape ``[B, C, H, W]`` and returns
    patch tokens of shape ``[B, Gh * Gw, embed_dim]``.
    """

    def __init__(
        self,
        image_size: int | tuple[int, int] = 224,
        patch_size: int | tuple[int, int] = 14,
        in_chans: int = 3,
        embed_dim: int = 192,
        sample_k: int | None = None,
        max_shift_patches: float = 1.5,
        max_scale: float = 2.0,
        offset_hidden_dim: int = 64,
        use_norm: bool = False,
        reg_weight: float = 0.0,
    ) -> None:
        super().__init__()
        img_h, img_w = _to_2tuple(image_size)
        patch_h, patch_w = _to_2tuple(patch_size)
        if img_h % patch_h != 0 or img_w % patch_w != 0:
            raise ValueError(
                f"image_size={(img_h, img_w)} must be divisible by patch_size={(patch_h, patch_w)}"
            )

        gh, gw = img_h // patch_h, img_w // patch_w
        if sample_k is None:
            sample_k = 4 if min(patch_h, patch_w) <= 4 else 7
        sample_k = int(sample_k)
        if sample_k < 1:
            raise ValueError(f"sample_k must be >= 1, got {sample_k}")
        if max_scale <= 1.0:
            raise ValueError(f"max_scale must be > 1.0, got {max_scale}")

        # Attributes expected by HuggingFace ViTEmbeddings
        self.image_size = (img_h, img_w)
        self.patch_size = (patch_h, patch_w)
        self.num_channels = int(in_chans)
        self.grid_size = (gh, gw)
        self.num_patches = int(gh * gw)

        self.embed_dim = int(embed_dim)
        self.sample_k = sample_k
        self.max_shift_patches = float(max_shift_patches)
        self.max_scale = float(max_scale)
        self.reg_weight = float(reg_weight)

        # Canonical grid centers and half-widths in [-1, 1] (align_corners=False)
        cy_1d = torch.linspace(-1.0 + 1.0 / gh, 1.0 - 1.0 / gh, gh, dtype=torch.float32)
        cx_1d = torch.linspace(-1.0 + 1.0 / gw, 1.0 - 1.0 / gw, gw, dtype=torch.float32)
        grid_cy, grid_cx = torch.meshgrid(cy_1d, cx_1d, indexing="ij")
        self.register_buffer("base_cx", grid_cx.reshape(1, self.num_patches))
        self.register_buffer("base_cy", grid_cy.reshape(1, self.num_patches))
        self.hw_0 = 1.0 / gw
        self.hh_0 = 1.0 / gh

        # Cell-centered KxK sub-grid in [-1, 1] so Step 0 tiles the image uniformly
        sub_1d = torch.linspace(
            -1.0 + 1.0 / sample_k, 1.0 - 1.0 / sample_k, sample_k, dtype=torch.float32
        )
        sub_v, sub_u = torch.meshgrid(sub_1d, sub_1d, indexing="ij")
        self.register_buffer("sub_u", sub_u.reshape(1, 1, sample_k * sample_k))
        self.register_buffer("sub_v", sub_v.reshape(1, 1, sample_k * sample_k))

        self.offset_net = _OffsetNet(
            in_chans=self.num_channels,
            hidden_dim=int(offset_hidden_dim),
            patch_size=self.patch_size,
        )

        # Named `projection` to match HuggingFace ViTPatchEmbeddings.projection
        # (ViTModel.forward checks embeddings.patch_embeddings.projection.weight.dtype).
        self.projection = nn.Linear(self.num_channels * sample_k * sample_k, self.embed_dim)
        self.norm = nn.LayerNorm(self.embed_dim) if use_norm else nn.Identity()

        # Dynamic geometry conditioning with zero-initialized output layer
        self.geom_pos_mlp = nn.Sequential(
            nn.Linear(4, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        nn.init.zeros_(self.geom_pos_mlp[-1].weight)
        nn.init.zeros_(self.geom_pos_mlp[-1].bias)

        # Inspection & regularization hooks
        self.last_patch_boxes: torch.Tensor | None = None
        self.last_metrics: dict[str, torch.Tensor] = {}
        self._last_reg_loss: torch.Tensor | None = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["last_patch_boxes"] = None
        state["last_metrics"] = {}
        state["_last_reg_loss"] = None
        return state

    def pop_reg_loss(self) -> torch.Tensor | None:
        """Return and clear the differentiable deformation regularization scalar."""
        loss = self._last_reg_loss
        self._last_reg_loss = None
        return loss

    def forward(
        self,
        pixel_values: torch.Tensor,
        interpolate_pos_encoding: bool = False,
    ) -> torch.Tensor:
        del interpolate_pos_encoding  # Fixed token count G*G
        b, c, h, w = pixel_values.shape
        if c != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} input channels, got {c}"
            )
        if (h, w) != self.image_size:
            raise ValueError(
                f"Input image size {(h, w)} does not match DeformablePatchEmbed "
                f"image_size {self.image_size}"
            )

        device = pixel_values.device
        autocast_active = _is_autocast_active(device)

        x_off = pixel_values
        if not autocast_active:
            stem_dtype = self.offset_net.stem[0].weight.dtype
            if x_off.dtype != stem_dtype:
                x_off = x_off.to(dtype=stem_dtype)
        raw_offsets = self.offset_net(x_off)

        gh, gw = self.grid_size
        max_shift_x = self.max_shift_patches * (2.0 / gw)
        max_shift_y = self.max_shift_patches * (2.0 / gh)
        log_max_scale = math.log(self.max_scale)

        # CRITICAL (bf16 safety): build sampling coordinates and run grid_sample in float32.
        with _disable_autocast(device):
            raw = raw_offsets.float().flatten(2)  # [B, 4, N]
            dx = max_shift_x * torch.tanh(raw[:, 0, :])
            dy = max_shift_y * torch.tanh(raw[:, 1, :])
            log_sx = log_max_scale * torch.tanh(raw[:, 2, :])
            log_sy = log_max_scale * torch.tanh(raw[:, 3, :])
            sx = torch.exp(log_sx)
            sy = torch.exp(log_sy)

            base_cx = self.base_cx.float()
            base_cy = self.base_cy.float()
            cx = (base_cx + dx).clamp(-1.0, 1.0)
            cy = (base_cy + dy).clamp(-1.0, 1.0)
            eff_dx = cx - base_cx
            eff_dy = cy - base_cy
            hw = self.hw_0 * sx
            hh = self.hh_0 * sy

            sub_u = self.sub_u.float()
            sub_v = self.sub_v.float()
            grid_x = cx.unsqueeze(-1) + hw.unsqueeze(-1) * sub_u  # [B, N, K*K]
            grid_y = cy.unsqueeze(-1) + hh.unsqueeze(-1) * sub_v  # [B, N, K*K]
            grid = torch.stack([grid_x, grid_y], dim=-1)  # [B, N, K*K, 2]

            sampled = F.grid_sample(
                pixel_values.float(),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )  # [B, C, N, K*K]
            sampled = sampled.permute(0, 2, 1, 3).reshape(
                b, self.num_patches, c * self.sample_k * self.sample_k
            )
            geom_feat = torch.stack([eff_dx, eff_dy, log_sx, log_sy], dim=-1)  # [B, N, 4]

            with torch.no_grad():
                self.last_patch_boxes = torch.stack([cx, cy, hw, hh], dim=-1).detach()
                shift_patches = torch.hypot(eff_dx * (gw * 0.5), eff_dy * (gh * 0.5))
                scale_geo = torch.sqrt(sx * sy)
                self.last_metrics = {
                    "mean_abs_shift": shift_patches.mean().detach(),
                    "mean_scale": scale_geo.mean().detach(),
                    "min_scale": scale_geo.min().detach(),
                    "max_scale": scale_geo.max().detach(),
                }

            if self.reg_weight > 0.0:
                self._last_reg_loss = (
                    dx.square() + dy.square() + log_sx.square() + log_sy.square()
                ).mean()
            else:
                self._last_reg_loss = None

        if not autocast_active:
            proj_dtype = self.projection.weight.dtype
            if sampled.dtype != proj_dtype:
                sampled = sampled.to(dtype=proj_dtype)
            geom_dtype = self.geom_pos_mlp[0].weight.dtype
            if geom_feat.dtype != geom_dtype:
                geom_feat = geom_feat.to(dtype=geom_dtype)

        tokens = self.norm(self.projection(sampled))
        tokens = tokens + self.geom_pos_mlp(geom_feat)
        return tokens
