"""Configuration and drift controls for the tabular Wine Quality generator."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.lab1 import FEATURES

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/lab5.json"
COLUMNS = FEATURES + ["target"]


class GeneratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    variant: Literal[26]
    mode: Literal["similar", "random"]
    n_rows: int = Field(ge=1, le=1_000_000)
    seed: int = Field(ge=0, le=2**32 - 1)
    jitter_std: float = Field(ge=0, le=0.1)
    mean_shift_std: dict[str, float]
    positive_class_share: float | None = Field(ge=0, le=1)
    label_flip_fraction: float = Field(ge=0, le=1)
    # Wine Quality has no time field; nonzero seasonality would invent chronology.
    seasonality_amplitude: float = Field(ge=0, le=0)
    output_columns: list[str]

    @model_validator(mode="after")
    def validate_profile(self):
        if self.output_columns != COLUMNS:
            raise ValueError("Expected 11 Wine Quality features followed by target")
        if any(key not in FEATURES or not -10 <= value <= 10
               for key, value in self.mean_shift_std.items()):
            raise ValueError("Use real feature names and mean shifts in [-10, 10] train std")
        return self

    def changed(self, **changes):
        """Validate overrides, rather than bypassing Pydantic via model_copy."""
        return GeneratorConfig.model_validate({**self.model_dump(), **changes})


def load_config(path=CONFIG):
    return GeneratorConfig.model_validate_json(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    print(load_config().model_dump_json(indent=2))
