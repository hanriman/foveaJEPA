"""Loss functions and regularizers for LeWM / H-JEPA / FoveaJEPA.

References:
    - Balestriero & LeCun (2025), "LeJEPA: Provable and Scalable Self-Supervised
      Learning Without the Heuristics", arXiv:2511.08544 (SIGReg).
    - Epps & Pulley (1983), "A Test for Normality Based on the Empirical
      Characteristic Function", Biometrika 70(3), 723–726.
    - Maes et al. (2026), "LeWorldModel: Stable End-to-End Joint-Embedding
      Predictive Architecture from Pixels", arXiv:2603.19312.
    - Zhang et al. (2026), "H-JEPA: End-to-End Learning of Hierarchical World
      Models for Visual Planning", arXiv:2610.06805.
    - Pathak et al. (2017), "Curiosity-driven Exploration by Self-supervised
      Prediction", ICML 2017 (arXiv:1705.05363) (1-step Inverse Dynamics Model).
    - Lamb et al. (2023), "Guaranteed Discovery of Control-Endogenous Latent
      States with Multi-Step Inverse Models", TMLR 2023 (arXiv:2207.08229).
"""

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F


def _disable_autocast(device: torch.device):
    """Disable AMP autocast portably across CUDA, CPU, and MPS."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def init_module_weights(m, std=0.02):
    """Truncated-normal linear weight initialization with zero bias.

    References:
        - Dosovitskiy et al. (2021), ViT, ICLR 2021 (arXiv:2010.11929).
        - Touvron et al. (2021), DeiT, ICML 2021 (arXiv:2012.12877).
    """
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=std)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class SIGReg(torch.nn.Module):
    """Sketched Isotropic Gaussian Regularizer (ECF means averaged across DDP ranks).

    Computes the Epps-Pulley empirical characteristic function test statistic for
    1D standard normality along ``num_proj`` random unit-sphere projections:

        T_n = n * integral_{-3}^{3} |phi_hat_n(t) - exp(-t^2 / 2)|^2 exp(-t^2 / 2) dt

    approximated by even-symmetry trapezoidal quadrature over ``knots`` points
    on ``[0, 3]``. Executes in ``float32`` (disabling AMP autocast locally) for
    FP16/BF16 numerical safety and broadcasts the random projection matrix ``A``
    from rank 0 under DDP so every rank averages ECFs along identical directions.

    Note on batch-size scaling:
        Multiplying by ``n = batch_size * world_size`` preserves the asymptotic
        O(1) null distribution of Epps & Pulley (1983), which means off-null
        gradient norms scale linearly with global batch size ``n``. Keep global
        batch size matched across compared runs (or rescale ``sigreg.weight``).

    References:
        - Balestriero & LeCun (2025), LeJEPA, arXiv:2511.08544, Sec. 3–4.
        - Epps & Pulley (1983), Biometrika 70(3), 723–726, Eq. (2.1).
        - Maes et al. (2026), LeWorldModel, arXiv:2603.19312, Sec. 3.
    """

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        """Evaluate SIGReg on embeddings ``proj`` of shape ``(T, B, D)``."""
        with _disable_autocast(proj.device):
            proj_f = proj.float()
            A = torch.randn(
                proj_f.size(-1),
                self.num_proj,
                device=proj_f.device,
                dtype=torch.float32,
            )
            A = A.div_(A.norm(p=2, dim=0).clamp_min(1e-12))
            is_dist = (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
            )
            if is_dist:
                # Guarantee identical random projection directions across all DDP ranks
                # before averaging empirical characteristic functions.
                torch.distributed.broadcast(A, src=0)
            x_t = (proj_f @ A).unsqueeze(-1) * self.t.float()
            cos, sin = x_t.cos().mean(-3), x_t.sin().mean(-3)
            n = proj_f.size(-2)
            if is_dist:
                # Coalesced no-grad all_reduce + straight-through estimator:
                # forward uses the global ECF mean while backward flows cleanly
                # through the local ECF (DDP's 1/W grad average yields the exact
                # global gradient) without triggering PyTorch's c10d::allreduce_
                # autograd fallback warning.
                world_size = torch.distributed.get_world_size()
                with torch.no_grad():
                    stacked = torch.stack([cos.detach(), sin.detach()], dim=0)
                    torch.distributed.all_reduce(stacked)
                    stacked.div_(world_size)
                cos = cos + (stacked[0] - cos.detach())
                sin = sin + (stacked[1] - sin.detach())
                n = n * world_size
            err = (cos - self.phi.float()).square() + sin.square()
            statistic = (err @ self.weights.float()) * n
            return statistic.mean()


class InverseDynamicsModel(nn.Module):
    """3-layer ReLU MLP predicting action ``a_t`` from ``(z_t, z_{t+1})``.

    Supports ``input_mode="concat"`` (``[z_t, z_{t+1}]``) and ``"delta"``
    (``z_{t+1} - z_t``).

    Theoretical scope:
        A 1-step inverse dynamics head filters action-uncorrelated exogenous
        distractors (Pathak et al., 2017), while slow or non-contact
        control-endogenous state (e.g., distant walls/objects) requires either
        multi-step IDM (Lamb et al., 2023) or a forward dynamics objective
        (``pred_loss`` in LeWM/H-JEPA).

    References:
        - Pathak et al. (2017), ICM, ICML 2017 (arXiv:1705.05363), Sec. 2.1.
        - Lamb et al. (2023), AC-State, TMLR 2023 (arXiv:2207.08229), Sec. 2.
        - Zhang et al. (2026), H-JEPA, arXiv:2610.06805, Sec. 4–5.
    """

    def __init__(self, state_dim, hidden_dim, action_dim, input_mode: str = "concat"):
        super().__init__()
        input_mode = str(input_mode).lower()
        if input_mode not in ("concat", "delta"):
            raise ValueError(
                f"Invalid IDM input_mode '{input_mode}'. Choose from ('concat', 'delta')"
            )
        self.input_mode = input_mode
        in_dim = state_dim * 2 if input_mode == "concat" else state_dim
        self.model = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.apply(init_module_weights)

    def forward(self, state_t, state_t_plus_1):
        if self.input_mode == "delta":
            inp = state_t_plus_1 - state_t
        else:
            inp = torch.cat([state_t, state_t_plus_1], dim=1)
        return self.model(inp)


class InverseDynamicsLoss(nn.Module):
    """MSE between the IDM action predicted from ``(z_t, z_{t+1})`` and detached ``a_t``.

    Detaches only the action target ``a_t`` so gradients flow through ``z_t, z_{t+1}``
    into the encoder (including ``DeformablePatchEmbed.offset_net``).

    References:
        - Pathak et al. (2017), ICM, ICML 2017 (arXiv:1705.05363), Eq. (2).
        - Zhang et al. (2026), H-JEPA, arXiv:2610.06805, Sec. 4–5.
    """

    def __init__(self, idm):
        super().__init__()
        self.idm = idm

    def forward(self, emb, action):
        """
        emb: (B, T, D), action: (B, T, A) or (B, T-1, A)
        """
        pred = self.idm(emb[:, :-1].flatten(0, 1), emb[:, 1:].flatten(0, 1))  # [B*(T-1), A]
        target = action[:, : emb.size(1) - 1].flatten(0, 1)  # [B*(T-1), A]
        return F.mse_loss(pred, target.detach())
