import os

os.environ['MUJOCO_GL'] = 'egl'

from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from loguru import logger as logging
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from hjepa_utils import (
    build_hjepa_param_groups,
    clip_grad_norm_per_level,
    create_world_model,
    hjepa_forward,
)
from utils import (
    ModelObjectCallBack,
    DebugArtifactCleanupCallback,
    PlanningEvalCallback,
    ResumeCheckpoint,
)
from final_probing_decoding_eval import FinalProbingDecodingEvalCallback
from data import (
    Compose,
    build_normalizer_artifact,
    build_hdf5_dataset,
    get_column_normalizer,
    save_normalizer_artifact,
)

# uuid
import uuid
from datetime import datetime, timedelta


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GradClipModule(spt.Module):
    """Training module with optional per-level gradient norm clipping.

    When ``grad_clip_per_level=True``, parameter groups belonging to the same
    hierarchy level (e.g., ``level1`` and ``level1_depatch_offset``) are clipped
    jointly under a single level norm budget so splitting DePatch offset
    parameters into a separate LR group never inflates Level-1's clip budget.

    References:
        - Pascanu et al. (2013), "On the difficulty of training Recurrent Neural
          Networks", ICML 2013 (arXiv:1211.5063) (global/group gradient clipping).
        - Zhang et al. (2026), H-JEPA, arXiv:2610.06805 (per-level clipping).
    """

    def clip_gradients(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        if not self._train_cfg.get("grad_clip_per_level", False):
            return super().clip_gradients(optimizer, gradient_clip_val, gradient_clip_algorithm)
        if gradient_clip_val is None or float(gradient_clip_val) <= 0:
            return
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            try:
                trainer = getattr(self, "trainer", None)
            except RuntimeError:
                trainer = None
        scaler = getattr(trainer, "scaler", None)
        if scaler is None:
            scaler = getattr(getattr(trainer, "precision_plugin", None), "scaler", None)
        if scaler is not None:
            try:
                scaler.unscale_(optimizer)
            except RuntimeError as exc:
                if "already been called" not in str(exc):
                    raise
        clip_grad_norm_per_level(optimizer, float(gradient_clip_val))


class ResumableManager(spt.Manager):
    """spt.Manager that resumes from the run dir's `ResumeCheckpoint` file.

    With `resume_file` set, any start (new job id or SLURM requeue) loads it with full state
    when it exists and otherwise starts fresh (from `ckpt_path` if given). spt's own requeue
    index is never used then: it is keyed by SLURM job id, so a second run inside the same job
    would restore the first run's state. With `resume_file=None`, spt decides, except that a
    requeue preempted before spt's first epoch-end checkpoint starts fresh instead of raising.
    """

    def __init__(self, *args, resume_file: Path | None, **kwargs):
        super().__init__(*args, **kwargs)
        self.resume_file = None if resume_file is None else Path(resume_file)

    def _resolve_load_path(self, run_dir):
        if self.resume_file is not None:
            if self.resume_file.is_file():
                logging.info(f"Resuming full training state from {self.resume_file}")
                return str(self.resume_file), False
            logging.info(f"No resume file at {self.resume_file}; starting from ckpt_path={self.ckpt_path}")
            return (str(self.ckpt_path), self.weights_only) if self.ckpt_path else (None, None)
        try:
            return super()._resolve_load_path(run_dir)
        except RuntimeError as e:
            if "no last.ckpt" not in str(e):
                raise
            logging.warning(f"Requeue with nothing to resume from; starting fresh ({e})")
            return None, None


def _find_level1_depatch(model):
    from models.depatch import DeformablePatchEmbed

    for module in model.get_level(1).modules():
        if isinstance(module, DeformablePatchEmbed):
            return module
    return None


class DePatchGradNormCallback(pl.Callback):
    """Log L2 gradient norm of DePatch offset_net parameters before optimizer step."""

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        depatch = _find_level1_depatch(pl_module.model)
        if depatch is None:
            return
        grads = [
            p.grad.detach().float()
            for p in depatch.offset_net.parameters()
            if p.grad is not None
        ]
        if not grads:
            return
        total_sq = sum((g * g).sum() for g in grads)
        grad_norm = torch.sqrt(total_sq)
        if not torch.isfinite(grad_norm):
            return
        # DDP has already all-reduced p.grad across ranks before optimizer.step(),
        # so grad_norm is identical across ranks; skip redundant NCCL sync_dist.
        pl_module.log(
            "train/depatch/offset_grad_norm",
            grad_norm,
            on_step=True,
            sync_dist=False,
        )


def _build_hjepa_optimizer_factory(model, cfg):
    optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    optimizer_cfg.pop("warmup_ratio", None)

    def optimizer_factory(params):
        param_groups = build_hjepa_param_groups(model, cfg)
        rows = [
            (group["name"], group["lr"], len(group["params"]))
            for group in param_groups
        ]
        logging.info(f"HJEPA optimizer parameter groups: {rows}")
        return spt.optim.create_optimizer(param_groups, optimizer_cfg)

    return optimizer_factory


def _configure_runtime_performance():
    torch.set_float32_matmul_precision("high")

    if not torch.cuda.is_available():
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _normalize_uint8_images_on_device(batch):
    for key, value in list(batch.items()):
        if not key.startswith("pixels"):
            continue
        if not torch.is_tensor(value) or value.dtype != torch.uint8:
            continue
        if value.ndim < 4 or value.size(-3) != 3:
            raise ValueError(
                f"Expected uint8 pixel tensor '{key}' to have channel-first RGB "
                f"shape (..., 3, H, W), got {tuple(value.shape)}"
            )

        view_shape = [1] * value.ndim
        view_shape[-3] = 3
        mean = value.new_tensor(IMAGENET_MEAN, dtype=torch.float32).view(*view_shape)
        std = value.new_tensor(IMAGENET_STD, dtype=torch.float32).view(*view_shape)
        batch[key] = value.float().div(255.0).sub(mean).div(std)


def _hjepa_training_forward(self, batch, stage, cfg):
    return hjepa_forward(
        self,
        batch,
        stage,
        cfg,
        normalize_batch=_normalize_uint8_images_on_device,
    )


@hydra.main(version_base=None, config_path="config/train", config_name=None)
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    _configure_runtime_performance()

    cache_dir = os.environ.get("HJEPA_HOME", None)

    dataset_cfg = {k: v for k, v in cfg.data.dataset.items() if k != "val_name"}
    val_total_transitions = dataset_cfg.pop("val_total_transitions", None)
    val_name = cfg.data.dataset.get("val_name", None)
    train_dataset = build_hdf5_dataset(dataset_cfg, cache_dir=cache_dir)

    val_dataset_cfg = {
        k: v for k, v in dataset_cfg.items()
        if k not in ("total_transitions", "data_path")
    }
    val_dataset_cfg["name"] = val_name
    if val_total_transitions is not None:
        val_dataset_cfg["total_transitions"] = int(val_total_transitions)
    val_dataset = build_hdf5_dataset(val_dataset_cfg, cache_dir=cache_dir)

    # Stored images already match img_size; uint8 pixels are normalized on device.
    extra_transforms = [
        get_column_normalizer(train_dataset, col, col)
        for col in cfg.data.dataset.keys_to_load
        if not col.startswith("pixels")
    ]
    transform = Compose(*extra_transforms)
    train_dataset.transform = transform
    val_dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train = DataLoader(
        train_dataset,
        **cfg.loader,
        generator=rnd_gen,
    )
    val_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
    val_cfg["shuffle"] = True
    val_cfg["drop_last"] = False
    # Never keep validation DataLoader workers alive during training: persistent
    # val workers pin ~1+ GB of prefetched batches in /dev/shm and ~1 GB of h5py
    # chunk caches in RAM after sanity validation for the entire run.
    val_cfg["persistent_workers"] = False
    if int(val_cfg.get("num_workers", 0)) > 0 and val_cfg.get("prefetch_factor") is not None:
        val_cfg["prefetch_factor"] = min(2, int(val_cfg["prefetch_factor"]))
    val_gen = torch.Generator().manual_seed(cfg.seed)
    val = DataLoader(val_dataset, **val_cfg, generator=val_gen)

    ##############################
    ##       model / optim      ##
    ##############################

    normalizer_artifact = build_normalizer_artifact(cfg, train_dataset)
    world_model, losses = create_world_model(cfg)
    world_model.normalizer_artifact = normalizer_artifact
    models = {
        "model": world_model,
    }

    optimizers = {}
    hjepa_optimizer = _build_hjepa_optimizer_factory(world_model, cfg)
    scheduler = {"type": "LinearWarmupCosineAnnealingLR"}
    warmup_ratio = cfg.optimizer.get("warmup_ratio", None)
    if warmup_ratio is not None:
        def scheduler(optimizer, module):
            total_steps = int(module.trainer.estimated_stepping_batches)
            return spt.optim.create_scheduler(
                optimizer,
                {
                    "type": "LinearWarmupCosineAnnealingLR",
                    "warmup_steps": max(1, round(float(warmup_ratio) * total_steps)),
                    "max_steps": total_steps,
                },
                module,
            )

    # LinearWarmupCosineAnnealingLR (Loshchilov & Hutter, ICLR 2017; Goyal et al., 2017):
    # when warmup_ratio is set, warmup_steps/max_steps are in optimizer steps, so the
    # scheduler must step every optimizer step rather than once per epoch.
    scheduler_interval = "step" if warmup_ratio is not None else "epoch"
    for model_name in models.keys():
        optimizers[f"{model_name}_opt"] = {
            "modules": str(model_name),
            "optimizer": hjepa_optimizer,
            "scheduler": scheduler,
            "interval": scheduler_interval,
        }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = GradClipModule(
        **models,
        **losses,
        forward=partial(_hjepa_training_forward, cfg=cfg),
        optim=optimizers,
    )
    world_model._train_cfg = cfg
    world_model._output_model_name = cfg.output_model_name

    ##########################
    ##       training       ##
    ##########################

    # run_id = cfg.get("subdir") or ""

    # use rand_str to ensure unique run_dir for each run if subdir is not specified in cfg.
    rand_str = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    run_id = cfg.get("subdir") or rand_str

    ckpt_root = Path(os.getenv("HJEPA_HOME", str(swm.data.utils.get_cache_dir()))) / "ckpts"
    run_dir = ckpt_root / run_id
    spt.set(cache_dir=str(run_dir / "spt"))
    logging.info(f"🫆🫆🫆 Run ID: {run_id} 🫆🫆🫆")

    logger = None
    if cfg.wandb.enabled and not cfg.get("quick_debug", False):
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))
    else:
        # Without an explicit logger, Lightning defaults the CSVLogger to the cwd,
        # so concurrent jobs sharing one snapshot dir all write the same
        # lightning_logs/version_0/metrics.csv and corrupt each other's header
        # rewrites. Root it at the per-run run_dir instead.
        from lightning.pytorch.loggers import CSVLogger
        logger = CSVLogger(save_dir=str(run_dir), name="lightning_logs")

    run_dir.mkdir(parents=True, exist_ok=True)
    is_rank_zero = (
        int(os.environ.get("RANK", "0")) == 0
        and int(os.environ.get("LOCAL_RANK", "0")) == 0
    )
    if is_rank_zero:
        cfg_tmp = run_dir / f".config.{os.getpid()}.tmp"
        with open(cfg_tmp, "w") as f:
            OmegaConf.save(cfg, f)
        os.replace(cfg_tmp, run_dir / "config.yaml")
        normalizer_path = save_normalizer_artifact(normalizer_artifact, run_dir)
        logging.info(f"Saved training normalizer artifact to {normalizer_path}")

    lr_callback = pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step")
    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir,
        filename=cfg.output_model_name,
        epoch_interval=int(cfg.save_every_n_epochs),
    )
    debug_cleanup_callback = DebugArtifactCleanupCallback(
        enabled=bool(cfg.get("quick_debug", False)),
        run_dir=run_dir,
    )
    _pe = cfg.planning_eval
    planning_eval_callback = PlanningEvalCallback(
        enabled=bool(_pe.enabled),
        eval_cfg=_pe,
        run_dir=run_dir,
        seed=cfg.seed,
        output_subdir=_pe.output_subdir,
        run_on_train_end=bool(_pe.run_on_train_end),
        every_n_epochs=int(_pe.every_n_epochs),
    )
    final_probing_decoding_eval_cfg = cfg.final_probing_decoding_eval
    final_probing_decoding_eval_callback = FinalProbingDecodingEvalCallback(
        eval_cfg=final_probing_decoding_eval_cfg,
        run_dir=run_dir,
        output_subdir=final_probing_decoding_eval_cfg.get(
            "output_subdir",
            "final_probing_decoding_eval",
        ),
    )

    resume_file = run_dir / "lightning_resume" / "last.ckpt"
    resume_every = cfg.get("resume_every_n_steps", 2000)
    resume_callbacks = [ResumeCheckpoint(resume_file, resume_every)] if resume_every else []
    # Only enable spt's SLURM requeue last.ckpt when actually on SLURM; outside SLURM
    # with resume_every=0 it would otherwise write a redundant ~266 MiB last.ckpt every epoch.
    spt.set(requeue_checkpoint=bool(os.environ.get("SLURM_JOB_ID")) and not resume_every)

    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    ddp_timeout_sec = cfg.get("ddp_timeout_sec", None)
    if ddp_timeout_sec is not None and isinstance(trainer_kwargs.get("strategy"), str):
        strat_name = trainer_kwargs["strategy"]
        if strat_name in ("ddp", "ddp_find_unused_parameters_true"):
            trainer_kwargs["strategy"] = pl.pytorch.strategies.DDPStrategy(
                find_unused_parameters=(strat_name == "ddp_find_unused_parameters_true"),
                timeout=timedelta(seconds=int(ddp_timeout_sec)),
            )

    depatch_grad_norm_callback = DePatchGradNormCallback()
    trainer = pl.Trainer(
        **trainer_kwargs,
        callbacks=[
        *resume_callbacks,
        debug_cleanup_callback,
        object_dump_callback,
        planning_eval_callback,
        final_probing_decoding_eval_callback,
        depatch_grad_norm_callback,
        lr_callback,
        ],
        logger=logger,
        enable_checkpointing=False,
    )

    manager_ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    if cfg.get("quick_debug", False) or not manager_ckpt_path.exists():
        manager_ckpt_path = None

    manager = ResumableManager(
        resume_file=resume_file if resume_every else None,
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=manager_ckpt_path,
    )

    manager()
    return


if __name__ == "__main__":
    run()
