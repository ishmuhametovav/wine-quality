"""Configuration validation for Lab 2."""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/lab2.json"


class Lab2Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    variant: Literal[26]
    quality_threshold: Literal[7]
    seed: int = Field(ge=0, le=2**32 - 1)
    raw_dir: str
    split_dir: str
    report_dir: str
    tracking_dir: str
    chunk_size: int = Field(ge=16, le=10000)
    split_ratios: list[float]
    epochs: int = Field(ge=1, le=100)
    alpha_grid: list[float] = Field(min_length=1, max_length=10)
    probability_thresholds: list[float] = Field(min_length=1, max_length=20)
    learning_rate: float = Field(gt=0, le=0.1)
    bootstrap_repeats: int = Field(ge=100, le=10000)
    metric_tolerance: float = Field(gt=0, le=0.01)
    memory_tolerance_mib: float = Field(gt=0, le=32)
    memory_multipliers: list[int]
    preprocessing: list[Literal["standard_scaler", "mean_imputation_in_scaled_space"]]
    model: Literal["balanced_sgd_logistic"]

    @model_validator(mode="after")
    def validate_settings(self):
        if len(self.split_ratios) != 3 or any(x <= 0 for x in self.split_ratios):
            raise ValueError("split_ratios must contain three positive values")
        if abs(sum(self.split_ratios) - 1) > 1e-9:
            raise ValueError("split_ratios must sum to 1")
        if any(not 0 < x <= 1 for x in self.alpha_grid):
            raise ValueError("alpha_grid values must be in (0, 1]")
        if any(not 0 < x < 1 for x in self.probability_thresholds):
            raise ValueError("probability_thresholds must be in (0, 1)")
        if self.preprocessing != ["standard_scaler", "mean_imputation_in_scaled_space"]:
            raise ValueError("preprocessing must contain scaler followed by imputation")
        if self.memory_multipliers != sorted(set(self.memory_multipliers)) or self.memory_multipliers[0:1] != [1] or self.memory_multipliers[-1:] != [16]:
            raise ValueError("memory_multipliers must increase from 1 to 16")
        for key in ("raw_dir", "split_dir", "report_dir", "tracking_dir"):
            self.path(key)
        return self

    def path(self, field):
        path = (ROOT / getattr(self, field)).resolve()
        if not path.is_relative_to(ROOT) or path == ROOT:
            raise ValueError(f"{field}: path must be inside repository")
        return path


def load_config(path=CONFIG):
    return Lab2Config.model_validate_json(Path(path).read_text(encoding="utf-8"))


def negative_config_tests(cfg):
    lines = []
    for key, value in (("chunk_size", 0), ("split_ratios", [0.8, 0.2, 0.2]), ("probability_thresholds", [1.5])):
        payload = cfg.model_dump()
        payload[key] = value
        try:
            Lab2Config.model_validate(payload)
        except ValidationError as exc:
            lines.append(f"{key}: BLOCKED; {exc.errors()[0]['msg']}")
        else:
            raise AssertionError(f"Invalid {key} accepted")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    config = load_config()
    print(json.dumps(config.model_dump(), ensure_ascii=False, indent=2))
    print(negative_config_tests(config), end="")
