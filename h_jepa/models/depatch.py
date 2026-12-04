"""Deformable Patch Embedding (DePatch) for Level-1 ViT encoders.

References:
    - Chen et al. (2021), "DPT: Deformable Patch-based Transformer for Visual
      Recognition", ACM MM 2021 (arXiv:2107.14467), Sec. 3.2–3.3.
    - Jaderberg et al. (2015), "Spatial Transformer Networks", NeurIPS 2015
      (arXiv:1506.02025), Sec. 3.3 (differentiable bilinear grid sampling).
    - Dai et al. (2017), "Deformable Convolutional Networks", ICCV 2017
      (arXiv:1703.06211), Sec. 2.1 (zero-initialized offset prediction).
    - Williams (1983), "Pyramidal Parametrics", SIGGRAPH 1983 (trilinear
      mipmap anti-aliasing under downsampling / zoom-out).
    - Peebles & Xie (2023), "Scalable Diffusion Models with Transformers",
      ICCV 2023 (arXiv:2212.09748); Zhang et al. (2023), "ControlNet",
      ICCV 2023 (arXiv:2302.05543) (zero-initialized residual conditioning).
    - Wu & He (2018), "Group Normalization", ECCV 2018 (arXiv:1803.08494);
      Hendrycks & Gimpel (2016), "Gaussian Error Linear Units (GELUs)",
      arXiv:1606.08415.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def _to_2tuple(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected 2-tuple, got {value}")
        return int(value[0]), int(value[1])
    v = int(value)
    return (v, v)


def _grid_sample_border(x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinear border-padded grid_sample with bit-exact CPU fallback on MPS."""
    if x.device.type == "mps":
        return F.grid_sample(
            x.cpu(),
            grid.cpu(),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).to(device=x.device)
    return F.grid_sample(
        x,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )


def _disable_autocast(device: torch.device):
    """Disable AMP autocast portably across CUDA, CPU, and MPS."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _is_autocast_active(device: torch.device) -> bool:
    if device.type in ("cuda", "cpu"):
        return bool(torch.is_autocast_enabled(device.type))
    return False


def _autocast_dtype(device: torch.device, fallback: torch.dtype) -> torch.dtype:
    if device.type in ("cuda", "cpu") and torch.is_autocast_enabled(device.type):
        return torch.get_autocast_dtype(device.type)
    return fallback


class _OffsetNet(nn.Module):
    """Lightweight CNN predicting per-patch raw (dx, dy, ds_x, ds_y) on the GxG grid.

    Uses a stride-P stem followed by two 3x3 spatial context convs (5x5 patch receptive
    field >= 2 * max_shift = 3.0 patches) with GroupNorm + GELU and an exact
    zero-initialized 1x1 output head so Step 0 is an exact identity rigid grid.

    References:
        - Chen et al. (2021), DPT (arXiv:2107.14467), Sec. 3.2: adapted from DPT's
          feature-map offset predictor (Stages 2–4) to raw RGB inputs at Stage 1 by
          using a 3-layer convolutional context stem.
        - Dai et al. (2017), DCN (arXiv:1703.06211): zero-initialized offset head.
        - Wu & He (2018), GroupNorm (arXiv:1803.08494): batch-size-invariant norm.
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


def _factorize_patch_stride(patch_dim: int) -> tuple[int, int] | None:
    """Factorize an even patch stride >= 4 into a 2-stage sub-patch pyramid (2, P // 2)."""
    patch_dim = int(patch_dim)
    if patch_dim >= 4 and patch_dim % 2 == 0:
        return (2, patch_dim // 2)
    return None


class _GridSelfAttention2d(nn.Module):
    """Lightweight Pre-LN multi-head self-attention over the GxG patch grid."""

    def __init__(self, hidden_dim: int, num_heads: int = 2) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads) if hidden_dim % int(num_heads) == 0 else 1
        self.head_dim = self.hidden_dim // self.num_heads
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.qkv = nn.Linear(self.hidden_dim, 3 * self.hidden_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        # Small non-zero init lets qkv receive non-zero gradients right on Step 2;
        # Step-0 identity is guaranteed by the zero-initialized _OffsetNetV2.head.
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, gh, gw = x.shape
        n = gh * gw
        tokens = x.flatten(2).transpose(1, 2)  # [B, N, C]
        h = self.norm(tokens)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        out = tokens + self.out_proj(attn)
        return out.transpose(1, 2).reshape(b, c, gh, gw)


class _OffsetNetV2(nn.Module):
    """DePatch v2 offset predictor with 2-stage sub-patch stem, CoordConv, and grid MHSA.

    Preserves sub-patch coordinates of small agents (2-stage factorized stem), injects
    canonical grid coordinates (CoordConv), and enables global spatial communication
    across all GxG cells via a 1-layer 2-head MHSA block before a zero-initialized head.
    """

    def __init__(
        self,
        in_chans: int,
        hidden_dim: int,
        patch_size: tuple[int, int],
        grid_size: tuple[int, int],
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        num_groups = 8 if hidden_dim % 8 == 0 else (4 if hidden_dim % 4 == 0 else 1)
        patch_h, patch_w = patch_size
        gh, gw = grid_size

        fac_h = _factorize_patch_stride(patch_h)
        fac_w = _factorize_patch_stride(patch_w)
        if fac_h is not None and fac_w is not None:
            s1_h, s2_h = fac_h
            s1_w, s2_w = fac_w
            mid_dim = max(16, hidden_dim // 2)
            mid_groups = 8 if mid_dim % 8 == 0 else (4 if mid_dim % 4 == 0 else 1)
            self.stem = nn.Sequential(
                nn.Conv2d(in_chans, mid_dim, kernel_size=(4, 4), stride=(s1_h, s1_w), padding=(1, 1)),
                nn.GroupNorm(mid_groups, mid_dim),
                nn.GELU(),
                nn.Conv2d(mid_dim, hidden_dim, kernel_size=(s2_h, s2_w), stride=(s2_h, s2_w)),
                nn.GroupNorm(num_groups, hidden_dim),
                nn.GELU(),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(in_chans, hidden_dim, kernel_size=patch_size, stride=patch_size),
                nn.GroupNorm(num_groups, hidden_dim),
                nn.GELU(),
            )

        cy_1d = torch.linspace(-1.0 + 1.0 / gh, 1.0 - 1.0 / gh, gh, dtype=torch.float32)
        cx_1d = torch.linspace(-1.0 + 1.0 / gw, 1.0 - 1.0 / gw, gw, dtype=torch.float32)
        grid_cy, grid_cx = torch.meshgrid(cy_1d, cx_1d, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([grid_cx, grid_cy], dim=0).unsqueeze(0))

        self.coord_fuse = nn.Sequential(
            nn.Conv2d(hidden_dim + 2, hidden_dim, kernel_size=1),
            nn.GroupNorm(num_groups, hidden_dim),
            nn.GELU(),
        )
        self.local_ctx = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, hidden_dim),
            nn.GELU(),
        )
        self.global_ctx = _GridSelfAttention2d(hidden_dim=hidden_dim, num_heads=2)
        self.head = nn.Conv2d(hidden_dim, 4, kernel_size=1)
        # CRITICAL: Exact zero init so Step 0 is an exact identity rigid grid.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        coords = self.coord_grid.to(device=h.device, dtype=h.dtype).expand(h.size(0), -1, -1, -1)
        h = self.coord_fuse(torch.cat([h, coords], dim=1))
        h = h + self.local_ctx(h)
        h = self.global_ctx(h)
        return self.head(h)


class DeformablePatchEmbed(nn.Module):
    """Fixed-token-count, fully differentiable Deformable Patch Embedding.

    Drop-in replacement for HuggingFace ``ViTPatchEmbeddings``:
    accepts ``pixel_values`` of shape ``[B, C, H, W]`` and returns
    patch tokens of shape ``[B, Gh * Gw, embed_dim]``.

    Key theoretical adaptations vs. DPT (Chen et al., 2021):
        1. Applied at Stage 1 on raw RGB images (DPT uses rigid Conv2d at Stage 1
           and DePatch at Stages 2–4 on feature maps).
        2. Uses symmetric log-scale parameterization ``exp(ln(s_max) * tanh(.))``
           instead of DPT's ``relu(tanh(.))`` ``pointwhCoder`` to support both
           foveal zoom-in (``s < 1``) and peripheral zoom-out (``s > 1``).
        3. Uses portable ``float32`` ``F.grid_sample`` with differentiable trilinear
           mipmap anti-aliasing (Williams, 1983) when zoom-out stride exceeds 2 px,
           replacing DPT's custom ``MSDeformAttn`` CUDA op.
        4. Adds zero-initialized residual geometry conditioning ``geom_pos_mlp``
           so tokens retain explicit awareness of their shifted/scaled patch boxes.

    References:
        - Chen et al. (2021), DPT, ACM MM 2021 (arXiv:2107.14467), Sec. 3.2–3.3.
        - Jaderberg et al. (2015), STN, NeurIPS 2015 (arXiv:1506.02025), Sec. 3.3.
        - Williams (1983), Pyramidal Parametrics, SIGGRAPH 1983 (mipmap blending).
        - Dosovitskiy et al. (2021), ViT, ICLR 2021 (arXiv:2010.11929) (init parity).
        - Peebles & Xie (2023), DiT (arXiv:2212.09748) (zero-init residual MLP).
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
        initializer_range: float = 0.02,
        anti_alias: bool = True,
        checkpoint_grid_sample: bool = True,
        offset_arch: str = "v1",
        anti_alias_mode: str = "log2",
        normalize_geom_feat: bool = False,
        scale_balance_weight: float = 0.0,
        fixed_scale: float | None = None,
    ) -> None:
        super().__init__()
        img_h, img_w = _to_2tuple(image_size)
        patch_h, patch_w = _to_2tuple(patch_size)
        if img_h % patch_h != 0 or img_w % patch_w != 0:
            raise ValueError(
                f"image_size={(img_h, img_w)} must be divisible by patch_size={(patch_h, patch_w)}"
            )

        offset_arch = str(offset_arch).lower()
        if offset_arch not in ("v1", "v2"):
            raise ValueError(f"offset_arch must be 'v1' or 'v2', got {offset_arch!r}")
        anti_alias_mode = str(anti_alias_mode).lower()
        if anti_alias_mode not in ("log2", "smoothstep"):
            raise ValueError(
                f"anti_alias_mode must be 'log2' or 'smoothstep', got {anti_alias_mode!r}"
            )

        gh, gw = img_h // patch_h, img_w // patch_w
        if sample_k is None:
            if min(patch_h, patch_w) <= 4:
                sample_k = 4
            elif offset_arch == "v2":
                sample_k = 8
            else:
                sample_k = 7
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
        self.checkpoint_grid_sample = bool(checkpoint_grid_sample)
        self.initializer_range = float(initializer_range)
        self.anti_alias = bool(anti_alias)
        self.offset_arch = offset_arch
        self.anti_alias_mode = anti_alias_mode
        self.normalize_geom_feat = bool(normalize_geom_feat)
        self.scale_balance_weight = float(scale_balance_weight)
        if fixed_scale is not None:
            fixed_scale = float(fixed_scale)
            if fixed_scale <= 0.0:
                raise ValueError(f"fixed_scale must be > 0, got {fixed_scale}")
        self.fixed_scale: float | None = fixed_scale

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

        if offset_arch == "v2":
            self.offset_net = _OffsetNetV2(
                in_chans=self.num_channels,
                hidden_dim=int(offset_hidden_dim),
                patch_size=self.patch_size,
                grid_size=self.grid_size,
            )
        else:
            self.offset_net = _OffsetNet(
                in_chans=self.num_channels,
                hidden_dim=int(offset_hidden_dim),
                patch_size=self.patch_size,
            )

        if self.fixed_scale is not None:
            for p in self.offset_net.parameters():
                p.requires_grad_(False)

        # Named `projection` to match HuggingFace ViTPatchEmbeddings.projection
        # (ViTModel.forward checks embeddings.patch_embeddings.projection.weight.dtype).
        # Variance-matched to HF ViT Conv2d(patch_h, patch_w) initialized with
        # normal_(std=initializer_range) and zero bias: scaling std by sqrt(P_h*P_w)/K
        # preserves Step-0 token output variance on smooth images when K < P.
        self.projection = nn.Linear(self.num_channels * sample_k * sample_k, self.embed_dim)
        proj_std = self.initializer_range * math.sqrt(
            (patch_h * patch_w) / float(sample_k * sample_k)
        )
        nn.init.normal_(self.projection.weight, mean=0.0, std=proj_std)
        nn.init.zeros_(self.projection.bias)

        self.norm = nn.LayerNorm(self.embed_dim) if use_norm else nn.Identity()

        # Dynamic geometry conditioning with zero-initialized output layer
        self.geom_pos_mlp = nn.Sequential(
            nn.Linear(4, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        nn.init.normal_(self.geom_pos_mlp[0].weight, mean=0.0, std=self.initializer_range)
        nn.init.zeros_(self.geom_pos_mlp[0].bias)
        nn.init.zeros_(self.geom_pos_mlp[-1].weight)
        nn.init.zeros_(self.geom_pos_mlp[-1].bias)

        # Inspection & regularization hooks
        self.last_patch_boxes: torch.Tensor | None = None
        self.last_metrics: dict[str, torch.Tensor] = {}
        self._last_reg_loss: torch.Tensor | None = None
        self._last_scale_balance_loss: torch.Tensor | None = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["last_patch_boxes"] = None
        state["last_metrics"] = {}
        state["_last_reg_loss"] = None
        state["_last_scale_balance_loss"] = None
        return state

    def pop_reg_loss(self) -> torch.Tensor | None:
        """Return and clear the differentiable deformation regularization scalar."""
        loss = self._last_reg_loss
        self._last_reg_loss = None
        return loss

    def pop_scale_balance_loss(self) -> torch.Tensor | None:
        """Return and clear the differentiable per-frame zero-mean log-scale budget loss."""
        loss = getattr(self, "_last_scale_balance_loss", None)
        self._last_scale_balance_loss = None
        return loss

    def _sample_patches(
        self,
        pixel_values: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        sx: torch.Tensor,
        sy: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build KxK sub-grid, run float32 grid_sample (+ optional mipmap blend), and cast."""
        b, c, h, w = pixel_values.shape
        patch_h, patch_w = self.patch_size
        with _disable_autocast(pixel_values.device):
            hw = self.hw_0 * sx
            hh = self.hh_0 * sy
            sub_u = self.sub_u.float()
            sub_v = self.sub_v.float()
            grid_x = cx.unsqueeze(-1) + hw.unsqueeze(-1) * sub_u  # [B, N, K*K]
            grid_y = cy.unsqueeze(-1) + hh.unsqueeze(-1) * sub_v  # [B, N, K*K]
            grid = torch.stack([grid_x, grid_y], dim=-1)  # [B, N, K*K, 2]

            x_fp32 = pixel_values.float()
            sampled = _grid_sample_border(x_fp32, grid)  # [B, C, N, K*K]

            # Differentiable trilinear mipmap anti-aliasing (Williams, SIGGRAPH 1983):
            # A 2x2 bilinear kernel aliases whenever sampling stride exceeds 2 pixels
            # (e.g., zoom-out s > 1 on P=14, K=7 gives up to 4 px stride). Under
            # align_corners=False, [-1, 1] maps identically across 2x avg-pooled mipmaps.
            # Static upper-bound check + branchless torch.where avoids GPU->CPU stream
            # synchronization on every forward/checkpointed backward pass.
            max_possible_stride = (
                max(patch_w, patch_h) / float(self.sample_k)
            ) * self.max_scale
            if (
                self.anti_alias
                and max_possible_stride > 2.0
                and h >= 2
                and w >= 2
                and h % 2 == 0
                and w % 2 == 0
            ):
                stride_x = (patch_w / float(self.sample_k)) * sx
                stride_y = (patch_h / float(self.sample_k)) * sy
                eff_stride = torch.maximum(stride_x, stride_y)  # [B, N]
                x_mip1 = F.avg_pool2d(x_fp32, kernel_size=2, stride=2)
                sampled_mip1 = _grid_sample_border(x_mip1, grid)
                aa_mode = getattr(self, "anti_alias_mode", "log2")
                if aa_mode == "smoothstep":
                    # C^1 smoothstep blend across eff_stride in [2.0, 4.0]: zero value and
                    # zero slope at eff_stride <= 2.0 eliminates the Step-0 mipmap kink.
                    t = ((eff_stride - 2.0) * 0.5).clamp(0.0, 1.0)
                    alpha = t * t * (3.0 - 2.0 * t)
                else:
                    alpha = torch.where(
                        eff_stride > 2.0,
                        torch.log2(eff_stride.clamp_min(2.0) * 0.5).clamp(0.0, 1.0),
                        eff_stride.new_zeros(()),
                    )
                alpha = alpha.unsqueeze(1).unsqueeze(-1)  # [B, 1, N, 1]
                sampled = (1.0 - alpha) * sampled + alpha * sampled_mip1

            # Cast before contiguous permute+reshape to halve activation VRAM under 16-bit AMP.
            if sampled.dtype != out_dtype:
                sampled = sampled.to(dtype=out_dtype)
            return sampled.permute(0, 2, 1, 3).reshape(
                b, self.num_patches, c * self.sample_k * self.sample_k
            )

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
        out_dtype = _autocast_dtype(device, self.projection.weight.dtype)
        fixed_scale = getattr(self, "fixed_scale", None)

        gh, gw = self.grid_size
        max_shift_x = self.max_shift_patches * (2.0 / gw)
        max_shift_y = self.max_shift_patches * (2.0 / gh)
        log_max_scale = math.log(self.max_scale)

        if fixed_scale is None:
            x_off = pixel_values
            if not autocast_active:
                stem_dtype = self.offset_net.stem[0].weight.dtype
                if x_off.dtype != stem_dtype:
                    x_off = x_off.to(dtype=stem_dtype)
            raw_offsets = self.offset_net(x_off)
        else:
            raw_offsets = None

        # CRITICAL (bf16/fp16 safety): build box coordinates in float32.
        with _disable_autocast(device):
            base_cx = self.base_cx.float()
            base_cy = self.base_cy.float()
            bsz = pixel_values.shape[0]
            if fixed_scale is not None:
                cx = base_cx.expand(bsz, -1)
                cy = base_cy.expand(bsz, -1)
                eff_dx = torch.zeros_like(cx)
                eff_dy = torch.zeros_like(cy)
                log_s = math.log(float(fixed_scale))
                log_sx = torch.full_like(cx, log_s)
                log_sy = torch.full_like(cy, log_s)
                sx = torch.full_like(cx, float(fixed_scale))
                sy = torch.full_like(cy, float(fixed_scale))
            else:
                raw = raw_offsets.float().flatten(2)  # [B, 4, N]
                dx = max_shift_x * torch.tanh(raw[:, 0, :])
                dy = max_shift_y * torch.tanh(raw[:, 1, :])
                log_sx = log_max_scale * torch.tanh(raw[:, 2, :])
                log_sy = log_max_scale * torch.tanh(raw[:, 3, :])
                sx = torch.exp(log_sx)
                sy = torch.exp(log_sy)

                cx = (base_cx + dx).clamp(-1.0, 1.0)
                cy = (base_cy + dy).clamp(-1.0, 1.0)
                eff_dx = cx - base_cx
                eff_dy = cy - base_cy

            if getattr(self, "normalize_geom_feat", False):
                geom_feat = torch.stack(
                    [
                        eff_dx / max(max_shift_x, 1e-6),
                        eff_dy / max(max_shift_y, 1e-6),
                        log_sx / max(log_max_scale, 1e-6),
                        log_sy / max(log_max_scale, 1e-6),
                    ],
                    dim=-1,
                )  # [B, N, 4], bound-normalized in [-1, 1]
            else:
                geom_feat = torch.stack([eff_dx, eff_dy, log_sx, log_sy], dim=-1)  # [B, N, 4]

            with torch.no_grad():
                self.last_patch_boxes = torch.stack([cx, cy, hw := (self.hw_0 * sx), hh := (self.hh_0 * sy)], dim=-1).detach()
                shift_patches = torch.hypot(eff_dx * (gw * 0.5), eff_dy * (gh * 0.5))
                scale_geo = torch.sqrt(sx * sy)
                self.last_metrics = {
                    "mean_abs_shift": shift_patches.mean().detach(),
                    "mean_scale": scale_geo.mean().detach(),
                    "min_scale": scale_geo.min().detach(),
                    "max_scale": scale_geo.max().detach(),
                    "zoom_in_frac": (scale_geo < 0.99).float().mean().detach(),
                    "zoom_out_frac": (scale_geo > 1.01).float().mean().detach(),
                }

            if fixed_scale is None and self.reg_weight > 0.0:
                # Dimensionless bound-normalized penalty in [0, 1] per axis:
                # grid-size invariant and balanced between shifts and log-scales.
                norm_dx = dx / max(max_shift_x, 1e-6)
                norm_dy = dy / max(max_shift_y, 1e-6)
                norm_lsx = log_sx / max(log_max_scale, 1e-6)
                norm_lsy = log_sy / max(log_max_scale, 1e-6)
                self._last_reg_loss = (
                    norm_dx.square()
                    + norm_dy.square()
                    + norm_lsx.square()
                    + norm_lsy.square()
                ).mean()
            else:
                self._last_reg_loss = None

            if fixed_scale is None and getattr(self, "scale_balance_weight", 0.0) > 0.0:
                self._last_scale_balance_loss = (
                    log_sx.mean(dim=1).square() + log_sy.mean(dim=1).square()
                ).mean()
            else:
                self._last_scale_balance_loss = None

        use_ckpt = (
            self.checkpoint_grid_sample
            and self.training
            and torch.is_grad_enabled()
            and (cx.requires_grad or sx.requires_grad or pixel_values.requires_grad)
        )
        if use_ckpt:
            sampled = grad_checkpoint(
                self._sample_patches,
                pixel_values,
                cx,
                cy,
                sx,
                sy,
                out_dtype,
                use_reentrant=False,
            )
        else:
            sampled = self._sample_patches(pixel_values, cx, cy, sx, sy, out_dtype)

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
