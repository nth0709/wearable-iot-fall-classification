"""Run the 10-class elderly fall detection experiment.

The script expects the Kaggle dataset CSV file to be available under data/.
It performs sequence-level train/validation/test splitting when sequence_id is
available, tunes models on validation Macro F1, and evaluates final models on
the held-out test set.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
DROP_COLUMNS = ["label", "sequence_id", "timestep"]
CLASS_LABELS = [
    "fall_backward",
    "fall_forward",
    "fall_side_left",
    "fall_side_right",
    "fall_slump",
    "bend",
    "lie_down",
    "sit",
    "stand",
    "walk",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="Directory containing dataset CSV files.")
    parser.add_argument("--results-dir", default="results", help="Directory for result CSVs and figures.")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def find_dataset_csv(data_dir: Path) -> Path:
    csv_files = sorted(data_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "No CSV files were found under data/. Download the dataset with:\n"
            "kaggle datasets download -d ziya07/elderly-fall-detection-iot-dataset --unzip -p data/"
        )

    return max(csv_files, key=lambda path: path.stat().st_size)


def evaluate_model(model: Pipeline, x_data: pd.DataFrame, y_true: pd.Series) -> dict[str, float]:
    y_pred = model.predict(x_data)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def split_data(
    df: pd.DataFrame, x: pd.DataFrame, y: pd.Series, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    if "sequence_id" in df.columns:
        seq_df = df.groupby("sequence_id")["label"].first().reset_index()
        seq_train_val, seq_test = train_test_split(
            seq_df,
            test_size=0.2,
            random_state=random_state,
            stratify=seq_df["label"],
        )
        seq_train, seq_val = train_test_split(
            seq_train_val,
            test_size=0.25,
            random_state=random_state,
            stratify=seq_train_val["label"],
        )

        train_mask = df["sequence_id"].isin(seq_train["sequence_id"])
        val_mask = df["sequence_id"].isin(seq_val["sequence_id"])
        test_mask = df["sequence_id"].isin(seq_test["sequence_id"])

        return (
            x.loc[train_mask].reset_index(drop=True),
            x.loc[val_mask].reset_index(drop=True),
            x.loc[test_mask].reset_index(drop=True),
            y.loc[train_mask].reset_index(drop=True),
            y.loc[val_mask].reset_index(drop=True),
            y.loc[test_mask].reset_index(drop=True),
        )

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=0.25,
        random_state=random_state,
        stratify=y_train_val,
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def build_model_configs(preprocess: ColumnTransformer, random_state: int) -> dict[str, dict]:
    return {
        "Dummy Classifier": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", preprocess),
                    ("clf", DummyClassifier(strategy="most_frequent")),
                ]
            ),
            "params": {},
        },
        "Logistic Regression": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", preprocess),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "params": {
                "clf__C": [0.1, 1],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", preprocess),
                    ("clf", DecisionTreeClassifier(random_state=random_state)),
                ]
            ),
            "params": {
                "clf__max_depth": [5, 10, None],
                "clf__min_samples_leaf": [1, 5],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", preprocess),
                    (
                        "clf",
                        RandomForestClassifier(random_state=random_state, n_jobs=-1),
                    ),
                ]
            ),
            "params": {
                "clf__n_estimators": [100],
                "clf__max_depth": [10, None],
                "clf__min_samples_leaf": [1, 5],
            },
        },
        "HistGradientBoosting": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", preprocess),
                    ("clf", HistGradientBoostingClassifier(random_state=random_state)),
                ]
            ),
            "params": {
                "clf__max_iter": [100],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_leaf_nodes": [15, 31],
            },
        },
    }


def tune_models(model_configs: dict[str, dict], x_train, y_train, x_val, y_val):
    validation_records = []
    best_models = {}

    for model_name, config in model_configs.items():
        print(f"\nTraining: {model_name}")
        param_list = list(ParameterGrid(config["params"])) if config["params"] else [{}]
        best_score = -1.0
        best_model = None
        best_params = None
        best_result = None

        for i, params in enumerate(param_list, start=1):
            start_time = time.time()
            model = clone(config["pipeline"])
            model.set_params(**params)
            model.fit(x_train, y_train)
            val_result = evaluate_model(model, x_val, y_val)
            elapsed = time.time() - start_time
            print(f"  {i}/{len(param_list)} macro_f1={val_result['macro_f1']:.4f} time={elapsed:.2f}s")

            if val_result["macro_f1"] > best_score:
                best_score = val_result["macro_f1"]
                best_model = model
                best_params = params
                best_result = val_result

        best_models[model_name] = {
            "model": best_model,
            "params": best_params,
            "val_result": best_result,
        }
        validation_records.append(
            {
                "model": model_name,
                "best_params": json.dumps(best_params),
                **best_result,
            }
        )

    validation_results = pd.DataFrame(validation_records).sort_values("macro_f1", ascending=False)
    return validation_results, best_models


def evaluate_final_models(model_configs, best_models, x_train_final, y_train_final, x_test, y_test):
    test_records = []
    final_models = {}

    for model_name, info in best_models.items():
        print(f"\nFinal test evaluation: {model_name}")
        model = clone(model_configs[model_name]["pipeline"])
        model.set_params(**info["params"])
        model.fit(x_train_final, y_train_final)
        test_result = evaluate_model(model, x_test, y_test)
        final_models[model_name] = model
        test_records.append(
            {
                "model": model_name,
                "best_params": json.dumps(info["params"]),
                **test_result,
            }
        )

    test_results = pd.DataFrame(test_records).sort_values("macro_f1", ascending=False)
    return test_results, final_models


def save_figures(test_results, final_models, x_test, y_test, numeric_cols, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    x_pos = np.arange(len(test_results))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x_pos - 0.25, test_results["accuracy"], width=0.25, label="Accuracy")
    ax.bar(x_pos, test_results["macro_f1"], width=0.25, label="Macro F1")
    ax.bar(x_pos + 0.25, test_results["weighted_f1"], width=0.25, label="Weighted F1")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(test_results["model"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("10-class Model Performance Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "multiclass_model_performance.png", dpi=300)
    plt.close(fig)

    best_model_name = test_results.iloc[0]["model"]
    best_model = final_models[best_model_name]
    y_test_pred = best_model.predict(x_test)
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_test_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(9, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Greys", values_format="d", xticks_rotation=45)
    ax.set_title(f"10-class Confusion Matrix - {best_model_name}")
    fig.tight_layout()
    fig.savefig(figures_dir / "multiclass_confusion_matrix.png", dpi=300)
    plt.close(fig)

    rf_model = final_models.get("Random Forest")
    if rf_model is not None and hasattr(rf_model.named_steps["clf"], "feature_importances_"):
        importances = rf_model.named_steps["clf"].feature_importances_
        importance_df = pd.DataFrame({"feature": numeric_cols, "importance": importances})
        importance_df = importance_df.sort_values("importance", ascending=False)
        importance_df.to_csv(figures_dir.parent / "rf_feature_importance.csv", index=False)

        top_df = importance_df.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(top_df["feature"], top_df["importance"])
        ax.set_xlabel("Importance")
        ax.set_title("Feature Importance - Random Forest")
        fig.tight_layout()
        fig.savefig(figures_dir / "rf_feature_importance.png", dpi=300)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = find_dataset_csv(data_dir)
    print(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)

    if "label" not in df.columns:
        raise ValueError("Dataset must contain a label column.")

    x = df.drop(columns=DROP_COLUMNS, errors="ignore").copy()
    y = df["label"].astype(str).copy()
    numeric_cols = x.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    if not numeric_cols:
        raise ValueError("No numeric feature columns were found.")

    x_train, x_val, x_test, y_train, y_val, y_test = split_data(df, x, y, args.random_state)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_cols)],
        remainder="drop",
    )
    model_configs = build_model_configs(preprocess, args.random_state)

    validation_results, best_models = tune_models(model_configs, x_train, y_train, x_val, y_val)
    validation_results.to_csv(results_dir / "validation_results.csv", index=False)

    x_train_final = pd.concat([x_train, x_val], axis=0).reset_index(drop=True)
    y_train_final = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
    test_results, final_models = evaluate_final_models(
        model_configs, best_models, x_train_final, y_train_final, x_test, y_test
    )
    test_results.to_csv(results_dir / "test_results.csv", index=False)

    best_model_name = test_results.iloc[0]["model"]
    y_test_pred = final_models[best_model_name].predict(x_test)
    report_df = pd.DataFrame(
        classification_report(y_test, y_test_pred, zero_division=0, output_dict=True)
    ).T
    report_df.to_csv(results_dir / "classification_report.csv")

    save_figures(test_results, final_models, x_test, y_test, numeric_cols, figures_dir)

    print("\nValidation results")
    print(validation_results.round(4).to_string(index=False))
    print("\nTest results")
    print(test_results.round(4).to_string(index=False))
    print(f"\nSaved results to: {results_dir}")


if __name__ == "__main__":
    main()
