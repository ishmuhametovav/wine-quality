"""Pydantic validation for the neural model."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.lab2.config import ROOT

CONFIG = ROOT / "configs/lab3.json"


class Lab3Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    variant: Literal[26]
    quality_threshold: Literal[7]
    seed: int = Field(ge=0, le=2**32 - 1)
    hidden_layers: list[int] = Field(min_length=1, max_length=4)
    batch_size: int = Field(ge=16, le=1024)
    chunk_size: int = Field(ge=16, le=10000)
    max_epochs: int = Field(ge=2, le=100)
    patience: int = Field(ge=1, le=30)
    min_delta: float = Field(ge=0, le=0.1)
    learning_rate: float = Field(gt=0, le=0.1)
    weight_decay: float = Field(ge=0, le=0.1)
    probability_thresholds: list[float] = Field(min_length=1, max_length=20)
    bootstrap_repeats: int = Field(ge=100, le=10000)
    metric_tolerance: float = Field(gt=0, le=0.005)
    device_tolerance: float = Field(gt=0, le=1e-5)
    memory_tolerance_mib: float = Field(gt=0, le=32)
    memory_multipliers: list[int]
    modes: list[Literal["full", "chunk"]]
    repeat_mode: Literal["deterministic"]
    training_device: Literal["cpu"]
    split_dir: str
    report_dir: str
    tracking_dir: str

    def path(self, field):
        path = (ROOT / getattr(self, field)).resolve()
        if not path.is_relative_to(ROOT) or path == ROOT:
            raise ValueError(f"{field}: path must be inside repository")
        return path

    @model_validator(mode="after")
    def validate_settings(self):
        if any(not 1 <= width <= 512 for width in self.hidden_layers):
            raise ValueError("hidden_layers must contain widths in [1, 512]")
        if self.chunk_size < self.batch_size or self.chunk_size % self.batch_size:
            raise ValueError("chunk_size must be a positive multiple of batch_size")
        if self.patience >= self.max_epochs:
            raise ValueError("patience must be smaller than max_epochs")
        if any(not 0 < t < 1 for t in self.probability_thresholds):
            raise ValueError("probability thresholds must be in (0, 1)")
        if self.modes != ["full", "chunk"]:
            raise ValueError("both modes are required")
        if self.memory_multipliers != [1, 4, 16]:
            raise ValueError("memory multipliers must be 1, 4, 16")
        for key in ("split_dir", "report_dir", "tracking_dir"):
            self.path(key)
        return self


def load_config(path=CONFIG):
    return Lab3Config.model_validate_json(path.read_text(encoding="utf-8"))


def negative_config_tests(cfg):
    log = []
    for field, value in (("batch_size", 0), ("hidden_layers", [0, 32]), ("patience", cfg.max_epochs)):
        payload = cfg.model_dump()
        payload[field] = value
        try:
            Lab3Config.model_validate(payload)
        except ValidationError as exc:
            log.append(f"{field}: BLOCKED; {exc.errors()[0]['msg']}")
        else:
            raise AssertionError(f"Invalid {field} accepted")
    return "\n".join(log) + "\n"


if __name__ == "__main__":
    cfg = load_config()
    print(cfg.model_dump_json(indent=2))
    print(negative_config_tests(cfg), end="")
