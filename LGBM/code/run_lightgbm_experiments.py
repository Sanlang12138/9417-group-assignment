from __future__ import annotations

import json
import math
import os
import platform
import random
import time
from dataclasses import dataclass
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
RESULTS_DIR = ROLE4_DIR / "results"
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
    "bank_marketing": 24,
    "customer_churn": 28,
    "house_prices": 28,
    "hr_attrition": 28,
    "medical_insurance": 22,
}

CLASSIFICATION_PARAM_SPACE = {
    "n_estimators": [200, 400, 700, 1000],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "num_leaves": [31, 63, 127, 255],
    "max_depth": [-1, 8, 12],
    "min_child_samples": [10, 20, 40, 80],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    "reg_lambda": [0.0, 0.1, 0.5, 1.0],
}

REGRESSION_PARAM_SPACE = {
    "n_estimators": [200, 400, 700, 1000, 1300],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "num_leaves": [31, 63, 127, 255],
    "max_depth": [-1, 8, 12],
    "min_child_samples": [10, 20, 40, 80],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    "reg_lambda": [0.0, 0.1, 0.5, 1.0],
}


@dataclass
class DatasetBundle:
    name: str
    task_type: str
    target_column: str
    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TRIAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    BEST_PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)


def load_target(path: Path) -> pd.Series:
    y = pd.read_csv(path).iloc[:, 0]
    return y


def coerce_binary_target(y: pd.Series) -> pd.Series:
    if y.dtype.kind in {"i", "u", "f"}:
        return y.astype(int)

    mapping = {"no": 0, "yes": 1, "No": 0, "Yes": 1}
    coerced = y.map(mapping)
    if coerced.isna().any():
        unique_values = sorted(y.dropna().unique().tolist())
        raise ValueError(f"Cannot coerce binary target values: {unique_values}")
    return coerced.astype(int)


def load_dataset_bundle(dataset_name: str) -> DatasetBundle:
    dataset_dir = OUTPUTS_DIR / dataset_name
    metadata_path = dataset_dir / "preprocessing_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    x_train = pd.read_csv(dataset_dir / "X_train_processed.csv")
    x_val = pd.read_csv(dataset_dir / "X_val_processed.csv")
    x_test = pd.read_csv(dataset_dir / "X_test_processed.csv")

    y_train = load_target(dataset_dir / "y_train.csv")
    y_val = load_target(dataset_dir / "y_val.csv")
    y_test = load_target(dataset_dir / "y_test.csv")

    task_type = metadata["task_type"]
    if task_type == "classification":
        y_train = coerce_binary_target(y_train)
        y_val = coerce_binary_target(y_val)
        y_test = coerce_binary_target(y_test)
    else:
        y_train = y_train.astype(float)
        y_val = y_val.astype(float)
        y_test = y_test.astype(float)

    return DatasetBundle(
        name=dataset_name,
        task_type=task_type,
        target_column=metadata["target_column"],
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )


def sample_param_dict(space: dict[str, list[Any]], rng: random.Random) -> dict[str, Any]:
    return {k: rng.choice(v) for k, v in space.items()}


def param_signature(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True)


def build_model(task_type: str, params: dict[str, Any]) -> lgb.LGBMModel:
    common = {
        "random_state": SEED,
        "n_jobs": -1,
        "verbosity": -1,
        "deterministic": True,
    }
    all_params = {**common, **params}
    if task_type == "classification":
        return lgb.LGBMClassifier(objective="binary", **all_params)
    return lgb.LGBMRegressor(objective="regression", **all_params)


def evaluate_on_validation(
    model: lgb.LGBMModel,
    bundle: DatasetBundle,
) -> tuple[float, dict[str, float]]:
    if bundle.task_type == "classification":
        y_val_proba = model.predict_proba(bundle.x_val)[:, 1]
        y_val_pred = (y_val_proba >= 0.5).astype(int)
        val_acc = accuracy_score(bundle.y_val, y_val_pred)
        try:
            val_auc = roc_auc_score(bundle.y_val, y_val_proba)
        except ValueError:
            val_auc = float("nan")
        score = val_auc if not math.isnan(val_auc) else val_acc
        return score, {"val_accuracy": float(val_acc), "val_auc_roc": float(val_auc)}

    y_val_pred = model.predict(bundle.x_val)
    val_rmse = math.sqrt(mean_squared_error(bundle.y_val, y_val_pred))
    return -val_rmse, {"val_rmse": float(val_rmse)}


def run_search(bundle: DatasetBundle, trials: int) -> tuple[dict[str, Any], pd.DataFrame, dict[str, float], int]:
    space = CLASSIFICATION_PARAM_SPACE if bundle.task_type == "classification" else REGRESSION_PARAM_SPACE
    rng = random.Random(SEED)
    tested: set[str] = set()
    trial_rows: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_params: dict[str, Any] | None = None
    best_val_metrics: dict[str, float] = {}
    best_iteration = 0

    early_stopping_rounds = 50

    trial_id = 0
    while trial_id < trials:
        params = sample_param_dict(space, rng)
        signature = param_signature(params)
        if signature in tested:
            continue
        tested.add(signature)
        trial_id += 1

        model = build_model(bundle.task_type, params)
        eval_metric = "auc" if bundle.task_type == "classification" else "rmse"

        fit_start = time.perf_counter()
        model.fit(
            bundle.x_train,
            bundle.y_train,
            eval_set=[(bundle.x_val, bundle.y_val)],
            eval_metric=eval_metric,
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
        )
        fit_time = time.perf_counter() - fit_start

        score, val_metrics = evaluate_on_validation(model, bundle)
        this_best_iteration = int(getattr(model, "best_iteration_", 0) or 0)

        row = {
            "dataset": bundle.name,
            "task_type": bundle.task_type,
            "trial_id": trial_id,
            "fit_time_sec": fit_time,
            "best_iteration": this_best_iteration,
            "score_for_selection": score,
            **val_metrics,
            "params_json": signature,
        }
        trial_rows.append(row)

        if score > best_score:
            best_score = score
            best_params = params
            best_val_metrics = val_metrics
            best_iteration = this_best_iteration

    if best_params is None:
        raise RuntimeError(f"No parameter trials ran for dataset {bundle.name}")

    trial_df = pd.DataFrame(trial_rows).sort_values("score_for_selection", ascending=False).reset_index(drop=True)
    return best_params, trial_df, best_val_metrics, best_iteration


def fit_and_evaluate_final(
    bundle: DatasetBundle,
    best_params: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    model = build_model(bundle.task_type, best_params)
    eval_metric = "auc" if bundle.task_type == "classification" else "rmse"

    train_start = time.perf_counter()
    model.fit(
        bundle.x_train,
        bundle.y_train,
        eval_set=[(bundle.x_val, bundle.y_val)],
        eval_metric=eval_metric,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    train_time_sec = time.perf_counter() - train_start
    best_iteration = int(getattr(model, "best_iteration_", 0) or 0)

    infer_start = time.perf_counter()
    if bundle.task_type == "classification":
        y_score = model.predict_proba(bundle.x_test)[:, 1]
        y_pred = (y_score >= 0.5).astype(int)
    else:
        y_score = None
        y_pred = model.predict(bundle.x_test)
    infer_total_sec = time.perf_counter() - infer_start
    infer_per_sample_ms = infer_total_sec / len(bundle.x_test) * 1000.0

    if bundle.task_type == "classification":
        test_accuracy = accuracy_score(bundle.y_test, y_pred)
        try:
            test_auc = roc_auc_score(bundle.y_test, y_score)
        except ValueError:
            test_auc = float("nan")
        metrics = {
            "metric_accuracy": float(test_accuracy),
            "metric_auc_roc": float(test_auc),
            "metric_rmse": float("nan"),
        }
        pred_df = pd.DataFrame(
            {
                "y_true": bundle.y_test.values,
                "y_pred": y_pred,
                "y_score": y_score,
            }
        )
    else:
        test_rmse = math.sqrt(mean_squared_error(bundle.y_test, y_pred))
        metrics = {
            "metric_accuracy": float("nan"),
            "metric_auc_roc": float("nan"),
            "metric_rmse": float(test_rmse),
        }
        pred_df = pd.DataFrame(
            {
                "y_true": bundle.y_test.values,
                "y_pred": y_pred,
            }
        )

    result = {
        "model": "LightGBM",
        "dataset": bundle.name,
        "task": bundle.task_type,
        **metrics,
        "train_time_sec": float(train_time_sec),
        "infer_time_per_sample_ms": float(infer_per_sample_ms),
        "n_train": int(len(bundle.x_train)),
        "n_val": int(len(bundle.x_val)),
        "n_test": int(len(bundle.x_test)),
        "n_features": int(bundle.x_train.shape[1]),
        "best_iteration": best_iteration,
        "best_params_json": json.dumps(best_params, sort_keys=True),
        "seed": SEED,
        "notes": "Fit on train only; early stopping monitored on val; test used once for final evaluation.",
    }

    return result, pred_df


def write_report_section(results_df: pd.DataFrame) -> None:
    lines: list[str] = []
    lines.append("# LightGBM Baseline Section (Role 4)")
    lines.append("")
    lines.append("## Experimental Setup")
    lines.append("- Model: `LGBMClassifier` for classification and `LGBMRegressor` for regression.")
    lines.append("- Input: fixed preprocessed splits from `outputs/<dataset>/X_*_processed.csv` and `y_*.csv`.")
    lines.append("- Selection protocol: hyperparameters selected on validation only, then single final test evaluation.")
    lines.append("- Metrics: RMSE (regression), Accuracy + AUC-ROC (classification), plus training/inference time.")
    lines.append("- Reproducibility: random seed = 42.")
    lines.append("")
    lines.append("## Test Results")
    lines.append("| Dataset | Task | RMSE | Accuracy | AUC-ROC | Train Time (s) | Infer Time / Sample (ms) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")

    for _, row in results_df.iterrows():
        rmse = "-" if pd.isna(row["metric_rmse"]) else f"{row['metric_rmse']:.4f}"
        acc = "-" if pd.isna(row["metric_accuracy"]) else f"{row['metric_accuracy']:.4f}"
        auc = "-" if pd.isna(row["metric_auc_roc"]) else f"{row['metric_auc_roc']:.4f}"
        lines.append(
            f"| {row['dataset']} | {row['task']} | {rmse} | {acc} | {auc} | "
            f"{row['train_time_sec']:.4f} | {row['infer_time_per_sample_ms']:.6f} |"
        )

    lines.append("")
    lines.append("## Notes for Team Comparison")
    lines.append("- Keep metric definitions aligned with xRFM / XGBoost / Random Forest before final table merge.")
    lines.append("- Classification threshold was fixed at 0.5.")
    lines.append("- Timing is measured in this runtime environment and should be reported with hardware context.")
    lines.append("")
    lines.append("## Hardware and Runtime")
    lines.append(f"- OS: {platform.platform()}")
    lines.append(f"- CPU: {platform.processor() or 'Unknown'}")
    lines.append(f"- Logical CPUs: {os.cpu_count()}")

    report_path = RESULTS_DIR / "lightgbm_report_section.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    np.random.seed(SEED)
    random.seed(SEED)

    all_results: list[dict[str, Any]] = []

    for dataset_name in DATASET_ORDER:
        print(f"\n=== Processing {dataset_name} ===")
        bundle = load_dataset_bundle(dataset_name)
        trials = N_TRIALS[dataset_name]

        best_params, trial_df, best_val_metrics, best_val_iteration = run_search(bundle, trials=trials)
        trial_log_path = TRIAL_LOG_DIR / f"{dataset_name}_trial_log.csv"
        trial_df.to_csv(trial_log_path, index=False)

        best_payload = {
            "dataset": dataset_name,
            "task_type": bundle.task_type,
            "target_column": bundle.target_column,
            "seed": SEED,
            "n_trials": trials,
            "best_params": best_params,
            "best_validation_metrics": best_val_metrics,
            "best_validation_iteration": best_val_iteration,
        }
        best_path = BEST_PARAMS_DIR / f"best_params_{dataset_name}.json"
        best_path.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")

        final_result, pred_df = fit_and_evaluate_final(bundle, best_params)
        pred_path = PREDICTIONS_DIR / f"pred_{dataset_name}.csv"
        pred_df.to_csv(pred_path, index=False)
        all_results.append(final_result)

        print(f"Finished {dataset_name}: {final_result}")

    results_df = pd.DataFrame(all_results)
    results_df = results_df[
        [
            "model",
            "dataset",
            "task",
            "metric_rmse",
            "metric_accuracy",
            "metric_auc_roc",
            "train_time_sec",
            "infer_time_per_sample_ms",
            "n_train",
            "n_val",
            "n_test",
            "n_features",
            "best_iteration",
            "best_params_json",
            "seed",
            "notes",
        ]
    ]

    results_csv_path = RESULTS_DIR / "lightgbm_results.csv"
    results_df.to_csv(results_csv_path, index=False)

    write_report_section(results_df)

    run_metadata = {
        "seed": SEED,
        "python_version": platform.python_version(),
        "lightgbm_version": lgb.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "sklearn_metrics_source": "scikit-learn",
        "os": platform.platform(),
        "cpu": platform.processor() or "Unknown",
        "logical_cpus": os.cpu_count(),
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    print("\nAll datasets completed.")
    print(f"Results saved to: {results_csv_path}")


if __name__ == "__main__":
    main()
