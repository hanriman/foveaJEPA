"""HuggingFace Vision Transformer (ViT) factory with optional DePatch stem.

References:
    - Dosovitskiy et al. (2021), "An Image is Worth 16x16 Words: Transformers
      for Image Recognition at Scale", ICLR 2021 (arXiv:2010.11929).
    - Touvron et al. (2021), "Training data-efficient image transformers &
      distillation through attention" (DeiT-Ti/S/B configs), ICML 2021
      (arXiv:2012.12877).
    - Chen et al. (2021), "DPT: Deformable Patch-based Transformer for Visual
      Recognition", ACM MM 2021 (arXiv:2107.14467).
"""

from torch import nn
from transformers import ViTConfig, ViTModel


VIT_SIZE_CONFIGS = {
    "tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3},
    "small": {"hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6},
    "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12},
    "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16},
    "huge": {"hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16},
}


def create_hf_vit(
    size: str = "tiny",
    patch_size: int = 16,
    image_size: int = 224,
    use_mask_token: bool = True,
    patch_type: str = "conv",
    depatch_sample_k: int | None = None,
    depatch_max_shift_patches: float = 1.5,
    depatch_max_scale: float = 2.0,
    depatch_offset_hidden_dim: int = 64,
    depatch_use_norm: bool = False,
    depatch_reg_weight: float = 0.0,
    depatch_offset_lr_mult: float = 0.25,
    depatch_anti_alias: bool = True,
    depatch_checkpoint_grid_sample: bool = True,
    **kwargs,
) -> nn.Module:
    """Build a HuggingFace ViT backbone with rigid Conv2d or DePatch patch stem.

    References:
        - Dosovitskiy et al. (2021), ViT (arXiv:2010.11929).
        - Chen et al. (2021), DPT (arXiv:2107.14467) when ``patch_type='depatch'``.
    """
    del depatch_offset_lr_mult  # Consumed by optimizer factory in main_hjepa.py
    if size not in VIT_SIZE_CONFIGS:
        raise ValueError(
            f"Invalid size '{size}'. Choose from {list(VIT_SIZE_CONFIGS.keys())}"
        )

    patch_type = str(patch_type).lower()
    if patch_type not in ("conv", "depatch"):
        raise ValueError(
            f"Invalid patch_type '{patch_type}'. Choose from ('conv', 'depatch')"
        )

    config_params = dict(VIT_SIZE_CONFIGS[size])
    config_params["intermediate_size"] = config_params["hidden_size"] * 4
    config_params["image_size"] = image_size
    config_params["patch_size"] = patch_size
    config_params.update(kwargs)

    config = ViTConfig(**config_params)
    model = ViTModel(
        config,
        add_pooling_layer=False,
        use_mask_token=use_mask_token,
    )

    if patch_type == "depatch":
        from ..depatch import DeformablePatchEmbed

        model.embeddings.patch_embeddings = DeformablePatchEmbed(
            image_size=config.image_size,
            patch_size=config.patch_size,
            in_chans=config.num_channels,
            embed_dim=config.hidden_size,
            sample_k=depatch_sample_k,
            max_shift_patches=depatch_max_shift_patches,
            max_scale=depatch_max_scale,
            offset_hidden_dim=depatch_offset_hidden_dim,
            use_norm=depatch_use_norm,
            reg_weight=depatch_reg_weight,
            initializer_range=config.initializer_range,
            anti_alias=depatch_anti_alias,
            checkpoint_grid_sample=depatch_checkpoint_grid_sample,
        )

    model.config.interpolate_pos_encoding = True
    return model
