"""Lab 4 configuration: fixed features, calibration and acceptance criteria."""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.lab1 import FEATURES

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/lab4.json"


class Lab4Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    variant: Literal[26]
    seed: int = Field(ge=0, le=2**32 - 1)
    features: list[str]
    distance: Literal["classwise_mahalanobis"]
    ridge: float = Field(gt=0, le=1)
    distance_quantile: float = Field(gt=0.5, lt=1)
    confidence_quantile: float = Field(gt=0, lt=0.5)
    min_ood_recall: float = Field(gt=0, le=1)
    max_false_refusal: float = Field(gt=0, lt=0.5)
    shift_sigma: float = Field(gt=0, le=20)
    outlier_sigma: float = Field(gt=0, le=30)
    chunk_size: int = Field(ge=16, le=10000)
    statistics_tolerance: float = Field(gt=0, le=1e-5)
    metric_tolerance: float = Field(gt=0, le=0.01)
    memory_tolerance_mib: float = Field(gt=0, le=32)
    memory_multipliers: list[int]
    split_dir: str
    report_dir: str
    tracking_dir: str

    @model_validator(mode="after")
    def check(self):
        if self.features != FEATURES:
            raise ValueError("features must be the 11 Wine Quality features in canonical order")
        if self.memory_multipliers != sorted(set(self.memory_multipliers)) or self.memory_multipliers[0:1] != [1] or self.memory_multipliers[-1:] != [64]:
            raise ValueError("memory_multipliers must increase from 1 to 64")
        if 1 - self.distance_quantile + self.confidence_quantile > self.max_false_refusal:
            raise ValueError("calibration refusal budget exceeds max_false_refusal")
        for name in ("split_dir", "report_dir", "tracking_dir"):
            self.path(name)
        return self

    def path(self, name):
        path = (ROOT / getattr(self, name)).resolve()
        if path == ROOT or not path.is_relative_to(ROOT):
            raise ValueError(f"{name} must be inside repository")
        return path


def load_config():
    return Lab4Config.model_validate_json(CONFIG.read_text())


def negative_config_tests(cfg):
    results = []
    for key, value in (("chunk_size", 0), ("distance_quantile", 1.5), ("features", ["quality"])):
        try:
            Lab4Config.model_validate({**cfg.model_dump(), key: value})
        except ValidationError as exc:
            results.append(f"{key}: BLOCKED; {exc.errors()[0]['msg']}")
        else:
            raise AssertionError(f"Invalid configuration accepted: {key}")
    return results


if __name__ == "__main__":
    cfg = load_config()
    print(json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2))
    print("\n".join(negative_config_tests(cfg)))
