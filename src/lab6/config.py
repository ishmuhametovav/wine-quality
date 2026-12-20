"""Lab 6 settings, pinned model hashes, and request contracts."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.lab1 import FEATURES

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/lab6.json"
Version = Literal["ml-v1", "dl-v1"]


class ServiceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    variant: Literal[26]
    seed: int = Field(ge=0, le=2**32 - 1)
    host: Literal["127.0.0.1"]
    service_port: int = Field(ge=1024, le=65535)
    monitor_port: int = Field(ge=1024, le=65535)
    baseline: Literal["ml-v1"]
    candidate: Literal["dl-v1"]
    ml_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dl_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    validator_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sklearn_version: Literal["1.5.2"]
    requests_per_endpoint: int = Field(ge=100, le=10000)
    concurrency: int = Field(ge=2, le=32)
    requests_per_worker: int = Field(ge=40, le=10000)
    min_success_rate: float = Field(ge=0.999, le=1)
    monitor_interval_seconds: float = Field(ge=0.05, le=5)

    @model_validator(mode="after")
    def ports(self):
        if self.service_port == self.monitor_port:
            raise ValueError("Service and monitoring ports must differ")
        return self


def load_config(path=CONFIG):
    return ServiceConfig.model_validate_json(Path(path).read_text(encoding="utf-8"))


# Bounds are the observed train feature ranges from pinned LAB4 parameters.
BOUNDS = [(3.8, 15.6), (0.08, 1.58), (0.0, 1.0), (0.6, 65.8),
          (0.012, 0.611), (2.0, 289.0), (6.0, 440.0), (0.98722, 1.03898),
          (2.72, 3.9), (0.22, 2.0), (8.0, 14.2)]


class FeatureRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    fixed_acidity: float = Field(alias="fixed acidity", ge=3.8, le=15.6)
    volatile_acidity: float = Field(alias="volatile acidity", ge=0.08, le=1.58)
    citric_acid: float = Field(alias="citric acid", ge=0, le=1)
    residual_sugar: float = Field(alias="residual sugar", ge=0.6, le=65.8)
    chlorides: float = Field(ge=0.012, le=0.611)
    free_sulfur_dioxide: float = Field(alias="free sulfur dioxide", ge=2, le=289)
    total_sulfur_dioxide: float = Field(alias="total sulfur dioxide", ge=6, le=440)
    density: float = Field(ge=0.98722, le=1.03898)
    ph: float = Field(alias="pH", ge=2.72, le=3.9)
    sulphates: float = Field(ge=0.22, le=2)
    alcohol: float = Field(ge=8, le=14.2)

    def vector(self):
        row = self.model_dump(by_alias=True)
        return [row[c] for c in FEATURES]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    request_id: str = Field(min_length=1, max_length=100)
    features: FeatureRow


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    request_id: str
    version: Version
    model_sha256: str
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(gt=0, lt=1)
    prediction: Literal[0, 1] | None
    accepted: bool
    reasons: list[str]
    distance: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)


class PromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Version


class SwitchResponse(BaseModel):
    active: Version
    changed: bool
    sequence: int


if __name__ == "__main__":
    print(load_config().model_dump_json(indent=2))
