"""Generator contract, drift controls and reproducibility."""
import io
import os

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.lab5.config import COLUMNS, FEATURES, load_config
from src.lab5.generator import Generator, csv_bytes, load_reference
from src.lab5.metrics import compare, psi


@pytest.fixture(scope="module")
def reference():
    return load_reference()


@pytest.fixture(scope="module")
def generator(reference):
    return Generator(reference)


@pytest.fixture
def cfg():
    return load_config().changed(n_rows=2000)


@pytest.mark.parametrize("mode", ["similar", "random"])
def test_schema_ranges(generator, cfg, mode):
    frame = generator.generate(cfg.changed(mode=mode))
    assert list(frame.columns) == COLUMNS
    assert len(frame) == cfg.n_rows
    assert set(frame.target) == {0, 1}
    values = frame[FEATURES].to_numpy()
    assert np.isfinite(values).all()
    assert (values >= generator.minimum).all()
    assert (values <= generator.maximum).all()
    assert all(pd.api.types.is_numeric_dtype(frame[c]) for c in COLUMNS)
    parsed = pd.read_csv(io.BytesIO(csv_bytes(frame)))
    assert list(parsed.columns) == COLUMNS and len(parsed) == cfg.n_rows


def test_seed_reproduces(generator, cfg):
    # Only the negative-control invocation changes the repeat seed.
    second_seed = cfg.seed + int(os.environ.get("LAB5_BREAK_SEED") == "1")
    first = csv_bytes(generator.generate(cfg))
    second = csv_bytes(generator.generate(cfg.changed(seed=second_seed)))
    assert first == second, "Repeat with the same seed must produce identical CSV bytes"


def test_different_seed(generator, cfg):
    assert csv_bytes(generator.generate(cfg)) != csv_bytes(generator.generate(cfg.changed(seed=cfg.seed + 1)))


@pytest.mark.parametrize("mode", ["similar", "random"])
def test_mean_shift(generator, cfg, mode):
    cfg = cfg.changed(mode=mode)
    base = generator.generate(cfg)
    shifted = generator.generate(cfg.changed(mean_shift_std={"alcohol": 1.0, "pH": -1.0}))
    assert shifted.alcohol.mean() > base.alcohol.mean() + 0.4 * generator.std[FEATURES.index("alcohol")]
    assert shifted.pH.mean() < base.pH.mean() - 0.4 * generator.std[FEATURES.index("pH")]
    pd.testing.assert_series_equal(base.target, shifted.target)
    pd.testing.assert_series_equal(base.density, shifted.density)


@pytest.mark.parametrize("mode", ["similar", "random"])
@pytest.mark.parametrize("share", [0.0, 0.65, 1.0])
def test_class_share(generator, cfg, mode, share):
    frame = generator.generate(cfg.changed(mode=mode, positive_class_share=share))
    assert int(frame.target.sum()) == round(cfg.n_rows * share)


@pytest.mark.parametrize("mode", ["similar", "random"])
@pytest.mark.parametrize("fraction", [0.25, 1.0])
def test_label_flip(generator, cfg, mode, fraction):
    cfg = cfg.changed(mode=mode)
    base = generator.generate(cfg)
    changed = generator.generate(cfg.changed(label_flip_fraction=fraction))
    assert int((base.target != changed.target).sum()) == round(cfg.n_rows * fraction)
    pd.testing.assert_frame_equal(base[FEATURES], changed[FEATURES])


def test_modes_distinguishable(generator, reference, cfg):
    similar = generator.generate(cfg.changed(n_rows=5000))
    random = generator.generate(cfg.changed(n_rows=5000, mode="random"))
    assert csv_bytes(similar) != csv_bytes(random)
    similar_rows = compare(reference, similar, "similar")
    random_rows = compare(reference, random, "random")
    assert sum(r["criterion_met"] for r in similar_rows) / len(FEATURES) >= 0.8
    assert sum(r["criterion_met"] for r in random_rows) / len(FEATURES) >= 0.5
    assert psi(reference.alcohol, reference.alcohol) == 0


@pytest.mark.parametrize("overrides", [
    {"mode": "unknown"}, {"n_rows": 0}, {"seed": -1}, {"positive_class_share": 1.1},
    {"label_flip_fraction": -0.1}, {"mean_shift_std": {"quality": 1.0}},
    {"mean_shift_std": {"alcohol": 11.0}}, {"seasonality_amplitude": 0.1},
    {"output_columns": ["target"]}, {"jitter_std": float("nan")},
])
def test_invalid_config(cfg, overrides):
    with pytest.raises(ValidationError):
        cfg.changed(**overrides)


def test_invalid_reference(reference):
    with pytest.raises(ValueError, match="columns"):
        Generator(reference[FEATURES])
    bad = reference.copy()
    bad.loc[bad.index[0], FEATURES[0]] = np.nan
    with pytest.raises(ValueError, match="finite"):
        Generator(bad)


def test_cli(tmp_path, monkeypatch, capsys):
    import sys
    from src.lab5.generator import main

    path = tmp_path / "sub" / "sample.csv"
    monkeypatch.setattr(sys, "argv", ["generate", "--rows", "20", "--seed", "7",
                                      "--mode", "random", "--output", str(path)])
    main()
    assert len(pd.read_csv(path)) == 20
    assert "SHA-256=" in capsys.readouterr().out
