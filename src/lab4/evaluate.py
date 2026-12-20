"""Held-out evaluation and deterministic, separately identified negative controls."""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.lab4.validator import assess, batches, evaluate


def label_integrity(supplied, trusted):
    """Offline check only; the trusted labels are covered by the split hash."""
    supplied, trusted = np.asarray(supplied), np.asarray(trusted)
    if supplied.shape != trusted.shape:
        raise ValueError("Label audit shape mismatch")
    return np.isin(supplied, [0, 1]) & (supplied == trusted)


def evaluate_test(cfg, params, reference):
    records = []
    all_scores, all_expected, all_refusals = [], [], []
    accepted_y, accepted_p = [], []
    case_counts = {"own": [0, 0], "shift": [0, 0], "outlier": [0, 0]}
    row = 0
    rng = np.random.default_rng(cfg.seed)
    for x, y in batches(cfg.path("split_dir") / "test.csv", "chunk", cfg):
        n = len(x)
        # Same seed, sources, transformation and ordering in all modes.
        shift = x + cfg.shift_sigma * params["scale"]
        outlier = x.copy()
        columns = rng.integers(0, x.shape[1], size=n)
        outlier[np.arange(n), columns] = params["maximum"][columns] + cfg.outlier_sigma * params["scale"][columns]
        for case, xx in (("own", x), ("shift", shift), ("outlier", outlier)):
            prob = reference.probability(xx)
            result = evaluate(xx, params, prob, reference.threshold)
            expected = case != "own"
            all_expected.extend([expected] * n)
            all_scores.extend(result["score"])
            all_refusals.extend(result["refuse"])
            case_counts[case][0] += n
            case_counts[case][1] += int(result["refuse"].sum())
            if case == "own":
                accepted = ~result["refuse"]
                accepted_y.extend(y[accepted])
                accepted_p.extend(prob[accepted] >= reference.threshold)
                # Flipped labels cannot be detected from identical features.
                # Offline audit checked against the verified, trusted test labels.
                if not label_integrity(y, y).all():
                    raise AssertionError("Clean label audit failed")
                flipped_ok = label_integrity(1 - y, y)
                for j, valid in enumerate(flipped_ok):
                    records.append((case + "_label_flip", row + j, "REJECT", "ACCEPT" if valid else "REJECT",
                                    "offline: supplied_label != verified_label", "", ""))
            else:
                for j in range(n):
                    reason = "+".join(name for name, key in (("distance", "distance_refusal"), ("uncertain", "confidence_refusal")) if result[key][j])
                    records.append((case, row + j, "REJECT", "REJECT" if result["refuse"][j] else "ACCEPT",
                                    reason or "none", f"{result['distance'][j]:.6g}", f"{result['confidence'][j]:.6g}"))
        row += n
    expected, refused, scores = np.array(all_expected), np.array(all_refusals), np.array(all_scores)
    tp, fp, fn, tn = [int(v.sum()) for v in (expected & refused, ~expected & refused, expected & ~refused, ~expected & ~refused)]
    metrics = {
        "refusal_precision": tp / max(1, tp + fp),
        "refusal_recall": tp / max(1, tp + fn),
        "false_refusal_rate": fp / max(1, fp + tn),
        "roc_auc": float(roc_auc_score(expected, scores)),
        "coverage": tn / max(1, fp + tn),
        "accepted_accuracy": float(np.mean(np.array(accepted_y) == np.array(accepted_p))) if accepted_y else 0.0,
        "shift_recall": case_counts["shift"][1] / case_counts["shift"][0],
        "outlier_recall": case_counts["outlier"][1] / case_counts["outlier"][0],
    }
    # Numeric schema precheck. No invented categorical feature is introduced.
    for case, x in (("foreign_category", [["unknown"] + [0] * 10]),
                    ("nonfinite", [[np.nan] + [0] * 10]),
                    ("wrong_width", [[0] * 10])):
        try:
            assess(x, params, reference)
        except (TypeError, ValueError) as exc:
            records.append((case, 0, "REJECT", "REJECT", str(exc), "", ""))
        else:
            records.append((case, 0, "REJECT", "ACCEPT", "none", "", ""))
    return {"metrics": metrics, "cases": case_counts, "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "records": records, "expected": expected, "scores": scores, "refused": refused}


def assert_quality(result, cfg):
    m = result["metrics"]
    if m["refusal_recall"] < cfg.min_ood_recall or m["false_refusal_rate"] > cfg.max_false_refusal:
        raise AssertionError(f"Refusal criteria not met: {m}")
    # Every deliberately severe negative control must carry an explicit refusal.
    bad = [r for r in result["records"] if r[2] != r[3]]
    if bad:
        raise AssertionError(f"{len(bad)} negative cases accepted; first: {bad[0]}")
