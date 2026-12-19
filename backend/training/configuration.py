"""Training configuration, profiles and device detection."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import torch

from backend import config as cfg
from backend.models.factory import MODEL_NAMES, display_name


@dataclass
class TrainConfig:
    model_name: str
    profile: str
    display_name: str
    epochs: int
    batch_size: int
    lr: float
    lr_backbone: float | None
    weight_decay: float
    patience: int
    image_size: int
    num_workers: int
    seed: int
    device: str
    resume: bool
    dropout: float
    head_warmup_epochs: int = 0
    unfreeze_blocks: int = 0
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    selection_metric: str = "val_macro_f1"
    pretrained: bool = True

    @property
    def uses_phases(self) -> bool:
        return self.model_name == "mobilenetv3" and 0 < self.head_warmup_epochs < self.epochs

    def to_dict(self) -> dict:
        return asdict(self)


def detect_device(preferred: str = "auto") -> torch.device:
    """Select CUDA GPU when available, otherwise Apple MPS, otherwise CPU."""
    pref = (preferred or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if pref in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref == "cuda":
        return torch.device("cpu")
    return torch.device("cpu")


def hardware_info() -> dict:
    device = detect_device(cfg.CONFIG["training"].get("device", "auto"))
    info = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        import psutil  # type: ignore

        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        info["ram_available_gb"] = round(psutil.virtual_memory().available / 1e9, 1)
        info["cpu_cores_logical"] = psutil.cpu_count(logical=True)
        info["cpu_cores_physical"] = psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001
        pass
    return info


def build_train_config(model_name: str, profile: str = "quick", epochs: int | None = None,
                       batch_size: int | None = None, lr: float | None = None,
                       resume: bool = False, device: str | None = None,
                       seed: int | None = None) -> TrainConfig:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{model_name}'. Available: {MODEL_NAMES}")
    if profile not in cfg.CONFIG["profiles"]:
        raise ValueError(f"Unknown profile '{profile}'. Available: {list(cfg.CONFIG['profiles'])}")
    tcfg = cfg.CONFIG["training"]
    mcfg = tcfg["models"][model_name]
    prof = cfg.CONFIG["profiles"][profile]

    if model_name == "mobilenetv3":
        default_epochs = int(mcfg.get("head_warmup_epochs", 0)) + int(mcfg.get("finetune_epochs", mcfg["epochs"]))
        base_lr = float(mcfg["lr_head"])
        lr_backbone = float(mcfg.get("lr_finetune", base_lr))
    else:
        default_epochs = int(mcfg["epochs"])
        base_lr = float(mcfg["lr"])
        lr_backbone = float(mcfg["lr_backbone"]) if mcfg.get("lr_backbone") is not None else None

    total_epochs = int(epochs if epochs is not None else default_epochs)
    if prof.get("max_epochs_cap"):
        total_epochs = min(total_epochs, int(prof["max_epochs_cap"]))
    lr_used = float(lr if lr is not None else base_lr)

    warmup = 0
    if model_name == "mobilenetv3":
        warmup = int(mcfg.get("head_warmup_epochs", 0))
        capped = total_epochs < default_epochs
        if epochs is not None or capped:
            # Keep both phases when the epoch budget is reduced (CLI override or profile cap).
            warmup = min(warmup, max(1, total_epochs // 2)) if total_epochs >= 2 else 0

    return TrainConfig(
        model_name=model_name,
        profile=profile,
        display_name=display_name(model_name),
        epochs=total_epochs,
        batch_size=int(batch_size or prof.get("batch_size") or mcfg.get("batch_size", 32)),
        lr=lr_used,
        lr_backbone=lr_backbone,
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
        patience=int(prof.get("early_stopping_patience", tcfg.get("early_stopping_patience", 3))),
        image_size=int(cfg.CONFIG["preprocessing"]["image_size"]),
        num_workers=int(tcfg.get("num_workers", 0)),
        seed=int(tcfg.get("seed", 42) if seed is None else seed),
        device=str(detect_device(device or tcfg.get("device", "auto"))),
        resume=bool(resume),
        dropout=float(mcfg.get("dropout", 0.2)),
        head_warmup_epochs=warmup,
        unfreeze_blocks=int(mcfg.get("unfreeze_blocks", 0)) if model_name == "mobilenetv3" else 0,
        optimizer=str(tcfg.get("optimizer", "adamw")),
        scheduler=str(tcfg.get("scheduler", "cosine")),
        selection_metric=str(tcfg.get("selection_metric", "val_macro_f1")),
        pretrained=True,
    )
