"""Batch processing and tabular drift settings."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.lab1 import FEATURES
from src.lab6.config import PredictRequest, PredictResponse, Version

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/lab7.json"


class Lab7Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    variant: Literal[26]
    seed: int = Field(ge=0, le=2**32 - 10)
    max_workers: int = Field(ge=1, le=64)
    worker_chunk_size: int = Field(ge=1, le=128)
    benchmark_rows: int = Field(ge=64, le=1024)
    warmup: int = Field(ge=1, le=10)
    repeats: int = Field(ge=3, le=20)
    reference_rows: int = Field(ge=1000, le=20000)
    stream_rows: int = Field(ge=1500, le=20000)
    drift_onset: int = Field(ge=500)
    window_size: int = Field(ge=100)
    window_step: int = Field(ge=50)
    psi_threshold: float = Field(gt=0, le=1)
    ks_threshold: float = Field(gt=0, le=1)
    csi_threshold: float = Field(gt=0, le=1)
    detection_deadline_rows: int = Field(ge=100)
    max_clean_alerts: int = Field(ge=0, le=1)
    shift_std: dict[str, float]
    drift_positive_share: float = Field(gt=0.5, lt=1)

    @model_validator(mode="after")
    def consistency(self):
        if (self.window_step > self.window_size or self.drift_onset < self.window_size
                or self.drift_onset + self.detection_deadline_rows > self.stream_rows
                or self.detection_deadline_rows < self.window_size
                or self.drift_onset % self.window_step or self.stream_rows % self.window_step):
            raise ValueError("Invalid window, drift onset or deadline")
        if not self.shift_std or any(k not in FEATURES or not 0 < abs(v) <= 10 for k, v in self.shift_std.items()):
            raise ValueError("Invalid mean shift")
        return self


def load_config(path=CONFIG):
    return Lab7Config.model_validate_json(Path(path).read_text(encoding="utf-8"))


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    requests: list[PredictRequest] = Field(min_length=1, max_length=1024)
    workers: int = Field(ge=1, le=64)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({r.request_id for r in self.requests}) != len(self.requests):
            raise ValueError("Batch request IDs must be unique")
        return self


class BatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Version
    workers: int
    worker_pids: list[int]
    fallback: bool
    fallback_reason: str | None
    results: list[PredictResponse]


if __name__ == "__main__":
    print(load_config().model_dump_json(indent=2))
