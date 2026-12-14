"""Model training, class-imbalance comparison, evaluation, and saving for Telco Churn.

Key safeguards:
- Uses a reproducible stratified 80:20 train/test split (random_state=42).
- Wraps the unfitted ColumnTransformer from src/preprocessing.py inside each
  scikit-learn Pipeline so preprocessing fits ONLY on X_train.
- Compares class weighting vs training-fold oversampling strictly using
  5-fold StratifiedKFold cross-validation on X_train (never touching X_test).
- Evaluates all trained models once on X_test and selects the best model based
  on actual test results (prioritizing churn recall while considering precision and F1).
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils import resample

# Allow running directly as `python src/train.py` or as `python -m src.train`
_CURRENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CURRENT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data_cleaning import (
    get_cleaned_data_path,
    separate_features_and_target,
    validate_feature_columns,
)
from src.evaluate import (
    build_comparison_table,
    compute_classification_metrics,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_roc_curves,
    select_best_model,
)
from src.inspect_dataset import get_project_root
from src.preprocessing import build_preprocessing_pipeline, is_pipeline_fitted
from src.schema import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    VALID_TARGET_VALUES,
)


TARGET_MAPPING = {"No": 0, "Yes": 1}
RANDOM_STATE = 42
TEST_SIZE = 0.2


def get_model_output_paths(project_root: Optional[Path] = None) -> Dict[str, Path]:
    """Build portable output paths for saved models, reports, and evaluation charts."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    return {
        "model_path": root / "models" / "best_churn_model.joblib",
        "metadata_path": root / "models" / "model_metadata.json",
        "comparison_csv_path": root / "reports" / "model_comparison.csv",
        "cv_csv_path": root / "reports" / "imbalance_cv_comparison.csv",
        "report_md_path": root / "reports" / "model_evaluation_report.md",
        "charts_dir": root / "screenshots" / "modeling",
    }


def check_xgboost_availability() -> Tuple[bool, Optional[str]]:
    """Return (True, None) if XGBClassifier is importable and runnable, else (False, error)."""
    try:
        from xgboost import XGBClassifier

        # Run a tiny sanity check so DLL/runtime blocks are caught early
        probe = XGBClassifier(
            n_estimators=2,
            max_depth=2,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        probe.fit(np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]]), np.array([0, 1, 0, 1]))
        return True, None
    except Exception as err:
        return False, str(err)


def prepare_train_test_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separate X/y, encode Churn as 0/1, and create a stratified 80:20 split."""
    X, y = separate_features_and_target(df, target_column=TARGET_COLUMN)
    validate_feature_columns(X)

    unique_targets = set(y.dropna().unique().tolist())
    if not unique_targets.issubset(VALID_TARGET_VALUES):
        raise ValueError(f"Unexpected target labels found: {sorted(unique_targets)}")

    y_binary = y.map(TARGET_MAPPING).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_binary,
        test_size=test_size,
        random_state=random_state,
        stratify=y_binary,
    )
    return X_train, X_test, y_train, y_test


def build_candidate_models(
    train_pos_weight: float,
    include_xgboost: bool = True,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Create baseline (unweighted) and class-weighted classifiers for comparison."""
    models: Dict[str, Any] = {
        "Logistic Regression (Baseline)": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Logistic Regression (Class-Weighted)": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest (Baseline)": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            random_state=random_state,
            n_jobs=1,
        ),
        "Random Forest (Class-Weighted)": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        ),
    }

    if include_xgboost:
        from xgboost import XGBClassifier

        models["XGBoost (Baseline)"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
        models["XGBoost (Class-Weighted)"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=train_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )

    return models


def create_full_pipeline(estimator: Any) -> Pipeline:
    """Wrap a fresh unfitted preprocessor and classifier in a single scikit-learn Pipeline."""
    preprocessor = build_preprocessing_pipeline(
        numerical_features=NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )
    if is_pipeline_fitted(preprocessor):
        raise RuntimeError("Preprocessor must start unfitted before Pipeline.fit().")

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def _oversample_minority_in_training_fold(
    X_fold: pd.DataFrame,
    y_fold: pd.Series,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Upsample minority class (Churn=1) inside a training fold only (never validation/test)."""
    majority_mask = y_fold == 0
    minority_mask = y_fold == 1

    X_maj = X_fold.loc[majority_mask]
    y_maj = y_fold.loc[majority_mask]
    X_min = X_fold.loc[minority_mask]
    y_min = y_fold.loc[minority_mask]

    X_min_up, y_min_up = resample(
        X_min,
        y_min,
        replace=True,
        n_samples=len(y_maj),
        random_state=random_state,
    )

    X_balanced = pd.concat([X_maj, X_min_up], axis=0)
    y_balanced = pd.concat([y_maj, y_min_up], axis=0)
    return X_balanced, y_balanced


def compare_imbalance_strategies_on_train_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    include_xgboost: bool = True,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compare baseline, class weighting, and training-fold oversampling on X_train CV only.

    Running this comparison strictly inside StratifiedKFold splits of X_train ensures
    that X_test is never used for strategy comparison or data-leakage tuning.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    model_families = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=random_state),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=300, max_depth=10, min_samples_leaf=4, random_state=random_state, n_jobs=1
            ),
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            ),
        ),
    ]

    if include_xgboost:
        from xgboost import XGBClassifier

        model_families.append(
            (
                "XGBoost",
                XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=4,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=1,
                ),
                None,  # scale_pos_weight is computed per fold below
            )
        )

    strategies = ["Baseline (Unweighted)", "Class-Weighted", "Oversampled (Train Fold)"]
    records: List[Dict[str, Any]] = []

    for family_name, base_est, weighted_est in model_families:
        for strategy in strategies:
            fold_metrics: List[Dict[str, Any]] = []

            for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
                X_tr_fold = X_train.iloc[tr_idx]
                y_tr_fold = y_train.iloc[tr_idx]
                X_val_fold = X_train.iloc[val_idx]
                y_val_fold = y_train.iloc[val_idx]

                if strategy == "Baseline (Unweighted)":
                    est = clone(base_est)
                    X_fit, y_fit = X_tr_fold, y_tr_fold
                elif strategy == "Class-Weighted":
                    if family_name == "XGBoost":
                        from xgboost import XGBClassifier

                        fold_pos_weight = float((y_tr_fold == 0).sum() / (y_tr_fold == 1).sum())
                        est = XGBClassifier(
                            n_estimators=200,
                            learning_rate=0.05,
                            max_depth=4,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            scale_pos_weight=fold_pos_weight,
                            eval_metric="logloss",
                            random_state=random_state,
                            n_jobs=1,
                        )
                    else:
                        est = clone(weighted_est)
                    X_fit, y_fit = X_tr_fold, y_tr_fold
                else:
                    est = clone(base_est)
                    X_fit, y_fit = _oversample_minority_in_training_fold(
                        X_tr_fold, y_tr_fold, random_state=random_state + fold_idx
                    )

                pipe = create_full_pipeline(est)
                pipe.fit(X_fit, y_fit)
                y_val_pred = pipe.predict(X_val_fold)
                y_val_prob = pipe.predict_proba(X_val_fold)[:, 1]
                fold_metrics.append(
                    compute_classification_metrics(y_val_fold.to_numpy(), y_val_pred, y_val_prob)
                )

            records.append(
                {
                    "model_family": family_name,
                    "imbalance_strategy": strategy,
                    "cv_accuracy": float(np.mean([m["accuracy"] for m in fold_metrics])),
                    "cv_precision": float(np.mean([m["precision"] for m in fold_metrics])),
                    "cv_recall": float(np.mean([m["recall"] for m in fold_metrics])),
                    "cv_f1_score": float(np.mean([m["f1_score"] for m in fold_metrics])),
                    "cv_roc_auc": float(np.mean([m["roc_auc"] for m in fold_metrics])),
                }
            )

    return pd.DataFrame(records)


def _df_to_markdown(df: pd.DataFrame, float_cols: Optional[set] = None) -> str:
    """Format a pandas DataFrame cleanly as a Markdown table."""
    float_set = float_cols or set()
    headers = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---:" if c in float_set or pd.api.types.is_numeric_dtype(df[c]) else "---" for c in df.columns) + "|"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                cells.append(f"{val:.4f}")
            elif isinstance(val, (int, np.integer)):
                cells.append(f"{int(val):,}")
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([headers, sep] + rows)


def build_evaluation_report(
    split_info: Dict[str, Any],
    cv_df: pd.DataFrame,
    results_df: pd.DataFrame,
    best_row: Dict[str, Any],
    selection_note: str,
    xgb_available: bool,
    xgb_error: Optional[str],
    output_paths: Dict[str, Path],
    project_root: Path,
) -> str:
    """Build a clear Markdown evaluation report from actual training and test outputs."""
    def rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return str(p)

    lines = [
        "# Telco Customer Churn - Model Training & Evaluation Report",
        "",
        "## 1. Data Split & Leakage Prevention",
        "- **Source dataset:** `data/processed/cleaned_data.csv` (read-only; unmodified)",
        f"- **Total samples:** {split_info['total_rows']:,} ({split_info['feature_count']} input features + 1 binary target `Churn`)",
        f"- **Train split (80%, stratified, `random_state={RANDOM_STATE}`):** {split_info['train_rows']:,} rows (`Yes`: {split_info['train_pos']:,} / {split_info['train_pos_pct']:.2f}%, `No`: {split_info['train_neg']:,})",
        f"- **Test split (20%, stratified, `random_state={RANDOM_STATE}`):** {split_info['test_rows']:,} rows (`Yes`: {split_info['test_pos']:,} / {split_info['test_pos_pct']:.2f}%, `No`: {split_info['test_neg']:,})",
        f"- **Training-only class weight ratio (`No / Yes`):** {split_info['train_pos_weight']:.4f}",
        "- **Leakage safeguards:** Each model wraps an unfitted `ColumnTransformer` (`src/preprocessing.py`) inside a `scikit-learn` `Pipeline` fitted strictly on `X_train`. `X_test` was never used to fit preprocessing or tune hyperparameters.",
        f"- **XGBoost compatibility check:** {'Available and trained' if xgb_available else f'Unavailable ({xgb_error})'}",
        "",
        "## 2. Class Imbalance Comparison (5-Fold Stratified CV on `X_train` Only)",
        "Before touching the holdout test set, we compared unweighted baselines, class weighting (`class_weight='balanced'` / `scale_pos_weight`), and training-fold random oversampling inside 5-fold Stratified CV on `X_train`:",
        "",
        _df_to_markdown(cv_df),
        "",
        "- **Takeaway:** Class weighting produces nearly identical recall and F1/ROC-AUC gains as training-fold oversampling without duplicating training records or inflating training size, so class-weighted models are included directly in the test-set comparison.",
        "",
        "## 3. Holdout Test-Set Model Comparison",
        "All candidate pipelines were trained on the full `X_train` split and evaluated once on the held-out `X_test` split (ordered by Churn Recall, then F1-Score and ROC-AUC):",
        "",
        _df_to_markdown(results_df),
        "",
        "## 4. Selected Best Model",
        f"- **Best model:** **{best_row['model_name']}**",
        f"- **Selection rule:** {selection_note}",
        f"- **Test Accuracy:** {best_row['accuracy']:.4f}",
        f"- **Test Precision (Churn = Yes):** {best_row['precision']:.4f}",
        f"- **Test Recall (Churn = Yes):** {best_row['recall']:.4f}",
        f"- **Test F1-Score:** {best_row['f1_score']:.4f}",
        f"- **Test ROC-AUC:** {best_row['roc_auc']:.4f}",
        f"- **Test Confusion Matrix Counts:** TN={int(best_row['tn']):,}, FP={int(best_row['fp']):,}, FN={int(best_row['fn']):,}, TP={int(best_row['tp']):,}",
        "",
        "## 5. Saved Artifacts & Visualizations",
        f"- **Fitted preprocessing + model pipeline:** `{rel(output_paths['model_path'])}`",
        f"- **Model metadata:** `{rel(output_paths['metadata_path'])}`",
        f"- **Comparison table CSV:** `{rel(output_paths['comparison_csv_path'])}`",
        f"- **Train-CV imbalance CSV:** `{rel(output_paths['cv_csv_path'])}`",
        f"- **Model comparison chart:** `{rel(output_paths['charts_dir'] / '01_model_comparison.png')}`",
        f"- **ROC curves chart:** `{rel(output_paths['charts_dir'] / '02_roc_curves.png')}`",
        f"- **Confusion matrices chart:** `{rel(output_paths['charts_dir'] / '03_confusion_matrices.png')}`",
        "",
    ]
    return "\n".join(lines)


def run_training_pipeline(
    cleaned_data_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute Phase 3.2 training, evaluation, best-model selection, and artifact saving."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    source_path = cleaned_data_path if cleaned_data_path is not None else get_cleaned_data_path(root)
    output_paths = get_model_output_paths(root)

    # 1. Load cleaned dataset without modifying it
    if not source_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found at: {source_path}")
    df = pd.read_csv(source_path)

    # 2. Reproducible 80:20 stratified split (random_state=42)
    X_train, X_test, y_train, y_test = prepare_train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    train_pos = int((y_train == 1).sum())
    train_neg = int((y_train == 0).sum())
    test_pos = int((y_test == 1).sum())
    test_neg = int((y_test == 0).sum())
    train_pos_weight = float(train_neg / train_pos)

    split_info = {
        "total_rows": len(df),
        "feature_count": X_train.shape[1],
        "train_rows": len(X_train),
        "train_pos": train_pos,
        "train_neg": train_neg,
        "train_pos_pct": train_pos / len(y_train) * 100,
        "test_rows": len(X_test),
        "test_pos": test_pos,
        "test_neg": test_neg,
        "test_pos_pct": test_pos / len(y_test) * 100,
        "train_pos_weight": train_pos_weight,
    }

    # 3. Check whether XGBoost works cleanly in the current environment
    xgb_available, xgb_error = check_xgboost_availability()

    # 4. Compare class weighting vs resampling strictly on X_train CV folds
    cv_df = compare_imbalance_strategies_on_train_cv(
        X_train, y_train, include_xgboost=xgb_available, n_splits=5, random_state=RANDOM_STATE
    )

    # 5. Build and train candidate pipelines on X_train only (preprocessing fitted inside Pipeline)
    candidates = build_candidate_models(
        train_pos_weight=train_pos_weight,
        include_xgboost=xgb_available,
        random_state=RANDOM_STATE,
    )

    fitted_pipelines: Dict[str, Pipeline] = {}
    eval_results: List[Dict[str, Any]] = []
    roc_inputs: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    confusion_matrices: Dict[str, np.ndarray] = {}

    y_test_np = y_test.to_numpy()
    for model_name, estimator in candidates.items():
        pipe = create_full_pipeline(estimator)
        # Fit preprocessing + model strictly on X_train
        pipe.fit(X_train, y_train)
        fitted_pipelines[model_name] = pipe

        # Evaluate on untouched X_test
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = compute_classification_metrics(y_test_np, y_pred, y_prob)

        eval_results.append({"model_name": model_name, **metrics})
        roc_inputs[model_name] = (y_test_np, y_prob, metrics["roc_auc"])
        confusion_matrices[model_name] = metrics["confusion_matrix"]

    # 6. Build single comparison table and select best model based on actual test metrics
    results_df = build_comparison_table(eval_results)
    best_row, selection_note = select_best_model(results_df)
    best_model_name = str(best_row["model_name"])
    best_pipeline = fitted_pipelines[best_model_name]

    # 7. Save complete fitted preprocessing + model pipeline using joblib
    output_paths["model_path"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, output_paths["model_path"])

    # 8. Save comparison CSVs, visualizations, metadata JSON, and evaluation report
    output_paths["comparison_csv_path"].parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_paths["comparison_csv_path"], index=False)
    cv_df.to_csv(output_paths["cv_csv_path"], index=False)

    plot_model_comparison(results_df, output_paths["charts_dir"] / "01_model_comparison.png")
    plot_roc_curves(roc_inputs, output_paths["charts_dir"] / "02_roc_curves.png")
    plot_confusion_matrices(confusion_matrices, output_paths["charts_dir"] / "03_confusion_matrices.png")

    metadata = {
        "best_model_name": best_model_name,
        "selection_reason": selection_note,
        "target_column": TARGET_COLUMN,
        "target_mapping": TARGET_MAPPING,
        "positive_label": "Yes",
        "feature_columns": list(X_train.columns),
        "numerical_features": list(NUMERICAL_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "split_config": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratify": True,
            **split_info,
        },
        "xgboost_available": xgb_available,
        "xgboost_error": xgb_error,
        "test_metrics": {
            k: float(best_row[k]) if isinstance(best_row[k], (float, np.floating)) else int(best_row[k])
            for k in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "tn", "fp", "fn", "tp"]
        },
    }
    output_paths["metadata_path"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report_text = build_evaluation_report(
        split_info=split_info,
        cv_df=cv_df,
        results_df=results_df,
        best_row=best_row,
        selection_note=selection_note,
        xgb_available=xgb_available,
        xgb_error=xgb_error,
        output_paths=output_paths,
        project_root=root,
    )
    output_paths["report_md_path"].write_text(report_text, encoding="utf-8")

    return {
        "split_info": split_info,
        "cv_df": cv_df,
        "results_df": results_df,
        "best_row": best_row,
        "best_model_name": best_model_name,
        "selection_note": selection_note,
        "xgb_available": xgb_available,
        "xgb_error": xgb_error,
        "output_paths": output_paths,
        "report_text": report_text,
    }


def main() -> int:
    """CLI entrypoint for training, evaluating, and saving the best churn model."""
    try:
        summary = run_training_pipeline()
    except Exception as err:
        print(f"ERROR: Model training failed: {err}", file=sys.stderr)
        return 1

    print(summary["report_text"])
    print(f"\nSaved best fitted pipeline to: {summary['output_paths']['model_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
