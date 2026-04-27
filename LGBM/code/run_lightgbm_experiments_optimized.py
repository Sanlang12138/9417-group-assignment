from __future__ import annotations

import json
import math
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score


SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ROLE4_DIR = PROJECT_ROOT / "role4_lightgbm"
RESULTS_DIR = ROLE4_DIR / "results_optimized"
TRIAL_LOG_DIR = RESULTS_DIR / "trial_logs"
BEST_PARAMS_DIR = RESULTS_DIR / "best_params"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

DATASET_ORDER = [
    "bank_marketing",
    "customer_churn",
    "house_prices",
    "hr_attrition",
    "medical_insurance",
]

N_TRIALS = {
    "bank_marketing": 70,
    "customer_churn": 80,
    "house_prices": 85,
    "hr_attrition": 120,
    "medical_insurance": 70,
}

CLASSIFICATION_PARAM_SPACE = {
    "n_estimators": [300, 500, 800, 1200, 1600],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
    "num_leaves": [15, 31, 63, 127],
    "max_depth": [-1, 6, 8, 12],
    "min_child_samples": [5, 10, 20, 40, 80, 120],
    "subsample": [0.65, 0.8, 1.0],
    "subsample_freq": [0, 1, 5],
    "colsample_bytree": [0.65, 0.8, 1.0],
    "reg_alpha": [0.0, 0.05, 0.1, 0.5, 1.0, 2.0],
    "reg_lambda": [0.0, 0.05, 0.1, 0.5, 1.0, 2.0],
    "min_split_gain": [0.0, 0.01, 0.05, 0.1],
}

REGRESSION_PARAM_SPACE = {
    "n_estimators": [300, 500, 800, 1200, 1600],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
    "num_leaves": [15, 31, 63, 127],
    "max_depth": [-1, 6, 8, 12],
    "min_child_samples": [5, 10, 20, 40, 80, 120],
    "subsample": [0.65, 0.8, 1.0],
    "subsample_freq": [0, 1, 5],
    "colsample_bytree": [0.65, 0.8, 1.0],
    "reg_alpha": [0.0, 0.05, 0.1, 0.5, 1.0, 2.0],
    "reg_lambda": [0.0, 0.05, 0.1, 0.5, 1.0, 2.0],
    "min_split_gain": [0.0, 0.01, 0.05, 0.1],
}

CLASSIFICATION_THRESHOLDS = [round(x, 2) for x in np.linspace(0.2, 0.8, 61)]


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TRIAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    BEST_PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)


def load_target(path: Path) -> pd.Series:
    return pd.read_csv(path).iloc[:, 0]


def coerce_binary_target(y: pd.Series) -> pd.Series:
    if y.dtype.kind in {"i", "u", "f"}:
        return y.astype(int)
    mapping = {"no": 0, "yes": 1, "No": 0, "Yes": 1}
    mapped = y.map(mapping)
    if mapped.isna().any():
        raise ValueError(f"Unknown class labels: {sorted(y.dropna().unique().tolist())}")
    return mapped.astype(int)


def load_dataset(dataset_name: str) -> dict[str, Any]:
    dataset_dir = OUTPUTS_DIR / dataset_name
    meta = json.loads((dataset_dir / "preprocessing_metadata.json").read_text(encoding="utf-8"))

    x_train = pd.read_csv(dataset_dir / "X_train_processed.csv")
    x_val = pd.read_csv(dataset_dir / "X_val_processed.csv")
    x_test = pd.read_csv(dataset_dir / "X_test_processed.csv")

    y_train = load_target(dataset_dir / "y_train.csv")
    y_val = load_target(dataset_dir / "y_val.csv")
    y_test = load_target(dataset_dir / "y_test.csv")

    task = meta["task_type"]
    if task == "classification":
        y_train = coerce_binary_target(y_train)
        y_val = coerce_binary_target(y_val)
        y_test = coerce_binary_target(y_test)
        pos_rate = float((y_train == 1).mean())
        neg_pos_ratio = (1.0 - pos_rate) / max(pos_rate, 1e-9)
    else:
        y_train = y_train.astype(float)
        y_val = y_val.astype(float)
        y_test = y_test.astype(float)
        neg_pos_ratio = None

    return {
        "dataset_name": dataset_name,
        "task_type": task,
        "target_column": meta["target_column"],
        "x_train": x_train,
        "x_val": x_val,
        "x_test": x_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "neg_pos_ratio": neg_pos_ratio,
    }


def choose(space: dict[str, list[Any]], rng: random.Random) -> dict[str, Any]:
    return {k: rng.choice(v) for k, v in space.items()}


def maybe_add_imbalance_params(params: dict[str, Any], neg_pos_ratio: float, rng: random.Random) -> dict[str, Any]:
    out = dict(params)
    mode = rng.choice(["none", "is_unbalance", "scale_pos_weight"])
    if mode == "is_unbalance":
        out["is_unbalance"] = True
    elif mode == "scale_pos_weight":
        cands = [1.0, math.sqrt(max(neg_pos_ratio, 1.0)), neg_pos_ratio, min(neg_pos_ratio * 1.25, 20.0)]
        out["scale_pos_weight"] = float(rng.choice(cands))
    return out


def model_for(task_type: str, params: dict[str, Any]) -> lgb.LGBMModel:
    base = {"random_state": SEED, "n_jobs": -1, "verbosity": -1, "deterministic": True}
    kwargs = {**base, **params}
    if task_type == "classification":
        return lgb.LGBMClassifier(objective="binary", **kwargs)
    return lgb.LGBMRegressor(objective="regression", **kwargs)


def best_threshold_by_val(y_true: pd.Series, y_prob: np.ndarray) -> tuple[float, float]:
    best_t = 0.5
    best_acc = -1.0
    for t in CLASSIFICATION_THRESHOLDS:
        y_pred = (y_prob >= t).astype(int)
        acc = accuracy_score(y_true, y_pred)
        if acc > best_acc:
            best_acc = float(acc)
            best_t = float(t)
    return best_t, best_acc


def run_search(bundle: dict[str, Any], trials: int) -> tuple[dict[str, Any], pd.DataFrame, dict[str, float]]:
    task = bundle["task_type"]
    rng = random.Random(SEED)
    tested: set[str] = set()
    trial_rows: list[dict[str, Any]] = []

    best_score = -float("inf")
    best_config: dict[str, Any] | None = None
    best_val_stats: dict[str, float] = {}

    space = CLASSIFICATION_PARAM_SPACE if task == "classification" else REGRESSION_PARAM_SPACE

    k = 0
    while k < trials:
        params = choose(space, rng)
        if task == "classification":
            params = maybe_add_imbalance_params(params, bundle["neg_pos_ratio"], rng)
        sig = json.dumps(params, sort_keys=True)
        if sig in tested:
            continue
        tested.add(sig)
        k += 1

        model = model_for(task, params)
        eval_metric = "auc" if task == "classification" else "rmse"

        fit_start = time.perf_counter()
        model.fit(
            bundle["x_train"],
            bundle["y_train"],
            eval_set=[(bundle["x_val"], bundle["y_val"])],
            eval_metric=eval_metric,
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        fit_time = time.perf_counter() - fit_start
        best_iter = int(getattr(model, "best_iteration_", 0) or 0)

        if task == "classification":
            val_prob = model.predict_proba(bundle["x_val"])[:, 1]
            val_auc = float(roc_auc_score(bundle["y_val"], val_prob))
            t_opt, val_acc = best_threshold_by_val(bundle["y_val"], val_prob)
            score = val_auc + 0.02 * val_acc
            row = {
                "trial_id": k,
                "fit_time_sec": fit_time,
                "best_iteration": best_iter,
                "val_auc_roc": val_auc,
                "val_accuracy_opt_threshold": val_acc,
                "val_opt_threshold": t_opt,
                "score_for_selection": score,
                "params_json": sig,
            }
        else:
            val_pred = model.predict(bundle["x_val"])
            val_rmse = math.sqrt(mean_squared_error(bundle["y_val"], val_pred))
            score = -val_rmse
            row = {
                "trial_id": k,
                "fit_time_sec": fit_time,
                "best_iteration": best_iter,
                "val_rmse": float(val_rmse),
                "score_for_selection": score,
                "params_json": sig,
            }

        trial_rows.append(row)
        if score > best_score:
            best_score = score
            best_config = {
                "params": params,
                "best_iteration": best_iter,
                "selection_score": score,
                "task_type": task,
            }
            if task == "classification":
                best_val_stats = {
                    "val_auc_roc": row["val_auc_roc"],
                    "val_accuracy_opt_threshold": row["val_accuracy_opt_threshold"],
                    "val_opt_threshold": row["val_opt_threshold"],
                }
            else:
                best_val_stats = {"val_rmse": row["val_rmse"]}

    if best_config is None:
        raise RuntimeError("No trials completed")

    trial_df = pd.DataFrame(trial_rows).sort_values("score_for_selection", ascending=False).reset_index(drop=True)
    return best_config, trial_df, best_val_stats


def fit_final_and_test(bundle: dict[str, Any], best_config: dict[str, Any], best_val_stats: dict[str, float]) -> tuple[dict[str, Any], pd.DataFrame]:
    task = bundle["task_type"]
    x_fit = pd.concat([bundle["x_train"], bundle["x_val"]], axis=0, ignore_index=True)
    y_fit = pd.concat([bundle["y_train"], bundle["y_val"]], axis=0, ignore_index=True)

    params = dict(best_config["params"])
    best_iteration = int(best_config["best_iteration"])
    if best_iteration > 0:
        params["n_estimators"] = best_iteration

    model = model_for(task, params)

    train_start = time.perf_counter()
    model.fit(x_fit, y_fit)
    train_time = time.perf_counter() - train_start

    infer_start = time.perf_counter()
    if task == "classification":
        y_prob = model.predict_proba(bundle["x_test"])[:, 1]
        threshold = float(best_val_stats["val_opt_threshold"])
        y_pred = (y_prob >= threshold).astype(int)
    else:
        y_prob = None
        y_pred = model.predict(bundle["x_test"])
    infer_total = time.perf_counter() - infer_start
    infer_ms = infer_total / len(bundle["x_test"]) * 1000.0

    if task == "classification":
        acc = float(accuracy_score(bundle["y_test"], y_pred))
        auc = float(roc_auc_score(bundle["y_test"], y_prob))
        result = {
            "model": "LightGBM_optimized",
            "dataset": bundle["dataset_name"],
            "task": task,
            "metric_rmse": float("nan"),
            "metric_accuracy": acc,
            "metric_auc_roc": auc,
            "classification_threshold": threshold,
        }
        pred_df = pd.DataFrame({"y_true": bundle["y_test"], "y_pred": y_pred, "y_score": y_prob})
    else:
        rmse = float(math.sqrt(mean_squared_error(bundle["y_test"], y_pred)))
        result = {
            "model": "LightGBM_optimized",
            "dataset": bundle["dataset_name"],
            "task": task,
            "metric_rmse": rmse,
            "metric_accuracy": float("nan"),
            "metric_auc_roc": float("nan"),
            "classification_threshold": float("nan"),
        }
        pred_df = pd.DataFrame({"y_true": bundle["y_test"], "y_pred": y_pred})

    result.update(
        {
            "train_time_sec": train_time,
            "infer_time_per_sample_ms": infer_ms,
            "n_train": int(len(bundle["x_train"])),
            "n_val": int(len(bundle["x_val"])),
            "n_test": int(len(bundle["x_test"])),
            "n_features": int(bundle["x_train"].shape[1]),
            "best_iteration_from_val": int(best_config["best_iteration"]),
            "best_params_json": json.dumps(best_config["params"], sort_keys=True),
            "seed": SEED,
            "notes": "Hyperparameters selected on val; threshold tuned on val for classification; final fit on train+val.",
        }
    )
    return result, pred_df


def main() -> None:
    ensure_dirs()
    np.random.seed(SEED)
    random.seed(SEED)

    rows: list[dict[str, Any]] = []
    for ds in DATASET_ORDER:
        print(f"\n=== Optimizing {ds} ===")
        bundle = load_dataset(ds)
        best_config, trial_df, best_val_stats = run_search(bundle, N_TRIALS[ds])

        trial_df.to_csv(TRIAL_LOG_DIR / f"{ds}_trial_log.csv", index=False)
        (BEST_PARAMS_DIR / f"best_params_{ds}.json").write_text(
            json.dumps(
                {
                    "dataset": ds,
                    "task_type": bundle["task_type"],
                    "target_column": bundle["target_column"],
                    "seed": SEED,
                    "n_trials": N_TRIALS[ds],
                    "best_config": best_config,
                    "best_validation_metrics": best_val_stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        result, pred_df = fit_final_and_test(bundle, best_config, best_val_stats)
        pred_df.to_csv(PREDICTIONS_DIR / f"pred_{ds}.csv", index=False)
        rows.append(result)
        print(f"Done {ds}: {result}")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / "lightgbm_results_optimized.csv", index=False)

    base_results_path = ROLE4_DIR / "results" / "lightgbm_results.csv"
    if base_results_path.exists():
        base = pd.read_csv(base_results_path)
        merged = base.merge(results_df, on=["dataset", "task"], suffixes=("_baseline", "_optimized"))

        comp_rows = []
        for _, r in merged.iterrows():
            comp_rows.append(
                {
                    "dataset": r["dataset"],
                    "task": r["task"],
                    "rmse_baseline": r["metric_rmse_baseline"],
                    "rmse_optimized": r["metric_rmse_optimized"],
                    "rmse_delta_optimized_minus_baseline": r["metric_rmse_optimized"] - r["metric_rmse_baseline"]
                    if pd.notna(r["metric_rmse_baseline"]) and pd.notna(r["metric_rmse_optimized"])
                    else np.nan,
                    "acc_baseline": r["metric_accuracy_baseline"],
                    "acc_optimized": r["metric_accuracy_optimized"],
                    "acc_delta_optimized_minus_baseline": r["metric_accuracy_optimized"] - r["metric_accuracy_baseline"]
                    if pd.notna(r["metric_accuracy_baseline"]) and pd.notna(r["metric_accuracy_optimized"])
                    else np.nan,
                    "auc_baseline": r["metric_auc_roc_baseline"],
                    "auc_optimized": r["metric_auc_roc_optimized"],
                    "auc_delta_optimized_minus_baseline": r["metric_auc_roc_optimized"] - r["metric_auc_roc_baseline"]
                    if pd.notna(r["metric_auc_roc_baseline"]) and pd.notna(r["metric_auc_roc_optimized"])
                    else np.nan,
                }
            )
        pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "comparison_vs_baseline.csv", index=False)

    run_meta = {
        "seed": SEED,
        "python_version": platform.python_version(),
        "lightgbm_version": lgb.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "os": platform.platform(),
        "cpu": platform.processor() or "Unknown",
        "logical_cpus": os.cpu_count(),
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print("\nOptimized run complete.")


if __name__ == "__main__":
    main()
