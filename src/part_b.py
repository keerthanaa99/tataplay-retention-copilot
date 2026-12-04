"""Part B: Churn Prediction You Can Trust.

Builds the leak-free modelling table, performs 60/20/20 stratified splitting,
runs the leakage proof experiment, builds the preprocessing pipeline, evaluates
baselines and decision-tree depth sweep, tunes Logistic Regression and Random
Forest via 5-fold StratifiedKFold GridSearchCV, optimizes alert thresholds by
business cost on the validation set, evaluates once on the test set, persists
outputs/churn_model.joblib, and writes outputs/test_scores.csv.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import (
    CATEGORICAL_FEATURES,
    LEAKAGE_CATEGORICAL_FEATURES,
    LEAKAGE_NUMERIC_FEATURES,
    NUMERIC_FEATURES,
    build_modelling_table,
)

OUTPUT_DIR = Path("outputs")
FN_COST_INR = 1200
FP_COST_INR = 300


def make_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
) -> ColumnTransformer:
    """Create the leak-free ColumnTransformer for numeric and categorical features."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ]
    )


def make_pipeline(
    estimator,
    num_cols: list[str] = NUMERIC_FEATURES,
    cat_cols: list[str] = CATEGORICAL_FEATURES,
) -> Pipeline:
    """Wrap preprocessor + classifier in one sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("prep", make_preprocessor(num_cols, cat_cols)),
            ("clf", estimator),
        ]
    )


def eval_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Compute confusion matrix counts, classification metrics, and cost."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost = int(FN_COST_INR * fn + FP_COST_INR * fp)
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cost": cost,
    }


def find_cheapest_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> tuple[float, int, list[dict]]:
    """Sweep thresholds 0.10..0.90 (step 0.05) on validation probabilities."""
    rows = []
    for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
        preds = (val_probs >= t).astype(int)
        m = eval_binary_metrics(y_val, preds)
        rows.append({"threshold": float(t), **m})
    best_row = min(rows, key=lambda r: r["cost"])
    return float(best_row["threshold"]), int(best_row["cost"]), rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_modelling_table()

    # Task 1 & 2(a): class balance and recency missing check
    total_n = len(df)
    churn_n = int(df["churned"].sum())
    recency_missing = int(df["recency_days"].isna().sum())
    print("=== TASK 1 & 2(a): Modelling Table ===")
    print(f"Rows={total_n}, Churned={churn_n} ({churn_n / total_n * 100:.2f}%)")
    print(f"recency_days missing count={recency_missing}")
    print(f"Numeric features ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
    print(f"Categorical features ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")

    # Task 2(b): Three-way split (60% train / 20% val / 20% test)
    y = df["churned"].to_numpy()
    idx_all = df.index.to_numpy()
    idx_trainval, idx_test, y_trainval, y_test = train_test_split(
        idx_all, y, test_size=0.2, stratify=y, random_state=42
    )
    idx_train, idx_val, y_train, y_val = train_test_split(
        idx_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=42
    )

    train_df = df.loc[idx_train].reset_index(drop=True)
    val_df = df.loc[idx_val].reset_index(drop=True)
    test_df = df.loc[idx_test].reset_index(drop=True)

    print("\n=== TASK 2(b): Split Sizes ===")
    print(
        f"Train={len(train_df)} (churn={int(y_train.sum())}), "
        f"Val={len(val_df)} (churn={int(y_val.sum())}), "
        f"Test={len(test_df)} (churn={int(y_test.sum())})"
    )

    # Task 2(c): Leakage experiment (RF n_estimators=100, random_state=42)
    leaky_num = NUMERIC_FEATURES + LEAKAGE_NUMERIC_FEATURES
    leaky_cat = CATEGORICAL_FEATURES + LEAKAGE_CATEGORICAL_FEATURES
    rf_leaky = make_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42),
        num_cols=leaky_num,
        cat_cols=leaky_cat,
    )
    rf_leaky.fit(train_df[leaky_num + leaky_cat], y_train)
    leaky_val_pred = rf_leaky.predict(val_df[leaky_num + leaky_cat])
    leaky_m = eval_binary_metrics(y_val, leaky_val_pred)

    clean_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    rf_clean = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42))
    rf_clean.fit(train_df[clean_cols], y_train)
    clean_val_pred = rf_clean.predict(val_df[clean_cols])
    clean_m = eval_binary_metrics(y_val, clean_val_pred)

    print("\n=== TASK 2(c): Leakage Experiment (Validation) ===")
    print(f"With leakage:    accuracy={leaky_m['accuracy']:.3f}, f1={leaky_m['f1']:.3f}")
    print(f"Without leakage: accuracy={clean_m['accuracy']:.3f}, f1={clean_m['f1']:.3f}")

    # Task 3: Preprocess without leakage (fit on training rows only)
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_tr = prep.fit_transform(train_df[clean_cols])
    X_val_tr = prep.transform(val_df[clean_cols])
    X_test_tr = prep.transform(test_df[clean_cols])

    for name, mat in [("train", X_train_tr), ("val", X_val_tr), ("test", X_test_tr)]:
        arr = mat.toarray() if hasattr(mat, "toarray") else mat
        if np.isnan(arr).any():
            raise AssertionError(f"Missing values remained after transform in {name}!")

    num_pipe = prep.named_transformers_["num"]
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_median_age = float(num_pipe.named_steps["imputer"].statistics_[age_idx])
    scaler_mean_tenure = float(num_pipe.named_steps["scaler"].mean_[tenure_idx])
    full_mean_tenure = float(df["tenure_months"].mean())
    n_out_cols = int(X_train_tr.shape[1])

    print("\n=== TASK 3: Preprocessing Checks ===")
    print(f"Output columns={n_out_cols}")
    print(f"Learned median age (train only)={learned_median_age:.1f}")
    print(f"Scaler mean tenure (train only)={scaler_mean_tenure:.2f} vs full-data mean={full_mean_tenure:.2f}")
    print("Confirmed zero NaN values remain in transformed train/val/test matrices.")

    # Task 4: Baseline, simple models, and overfitting sweep
    maj_pred = np.zeros_like(y_val)
    maj_m = eval_binary_metrics(y_val, maj_pred)

    lr_base = make_pipeline(LogisticRegression(max_iter=1000))
    lr_base.fit(train_df[clean_cols], y_train)
    lr_val_m = eval_binary_metrics(y_val, lr_base.predict(val_df[clean_cols]))

    dt_unrest = make_pipeline(DecisionTreeClassifier(random_state=42))
    dt_unrest.fit(train_df[clean_cols], y_train)
    dt_train_acc = float(accuracy_score(y_train, dt_unrest.predict(train_df[clean_cols])))
    dt_val_f1 = float(f1_score(y_val, dt_unrest.predict(val_df[clean_cols]), zero_division=0))

    rf_train_acc = float(accuracy_score(y_train, rf_clean.predict(train_df[clean_cols])))

    print("\n=== TASK 4: Baseline & Simple Models (Validation) ===")
    print(f"Majority baseline: accuracy={maj_m['accuracy']:.3f}, f1={maj_m['f1']:.3f}")
    print(
        f"LogisticRegression: accuracy={lr_val_m['accuracy']:.3f}, "
        f"precision={lr_val_m['precision']:.3f}, recall={lr_val_m['recall']:.3f}, f1={lr_val_m['f1']:.3f}"
    )
    print(f"Unrestricted DecisionTree: train_acc={dt_train_acc:.3f}, val_f1={dt_val_f1:.3f}")
    print(f"Default RandomForest:      train_acc={rf_train_acc:.3f}, val_f1={clean_m['f1']:.3f}")

    print("\nDecisionTree max_depth sweep (1..10):")
    for depth in range(1, 11):
        dt_d = make_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42))
        dt_d.fit(train_df[clean_cols], y_train)
        tr_acc = float(accuracy_score(y_train, dt_d.predict(train_df[clean_cols])))
        va_f1 = float(f1_score(y_val, dt_d.predict(val_df[clean_cols]), zero_division=0))
        print(f"  depth={depth:2d}: train_acc={tr_acc:.3f}, val_f1={va_f1:.3f}")

    # Task 5: Cross-validation GridSearchCV on training rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=1000)),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(train_df[clean_cols], y_train)
    lr_cv_mean = float(lr_grid.cv_results_["mean_test_score"][lr_grid.best_index_])
    lr_cv_std = float(lr_grid.cv_results_["std_test_score"][lr_grid.best_index_])

    rf_param_grid = {
        "clf__n_estimators": [50, 100, 150],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__max_features": [3, 4, 5],
    }
    rf_grid = GridSearchCV(
        make_pipeline(RandomForestClassifier(random_state=42)),
        param_grid=rf_param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(train_df[clean_cols], y_train)
    rf_cv_mean = float(rf_grid.cv_results_["mean_test_score"][rf_grid.best_index_])
    rf_cv_std = float(rf_grid.cv_results_["std_test_score"][rf_grid.best_index_])

    n_rf_combos = len(rf_grid.cv_results_["params"])
    n_rf_fits = n_rf_combos * cv.get_n_splits()
    print("\n=== TASK 5: Cross-Validated GridSearchCV (Train only) ===")
    print(f"LR best_params={lr_grid.best_params_}, cv_f1={lr_cv_mean:.3f} (std={lr_cv_std:.3f})")
    print(
        f"RF combos={n_rf_combos}, total_fits={n_rf_fits}, "
        f"best_params={rf_grid.best_params_}, cv_f1={rf_cv_mean:.3f} (std={rf_cv_std:.3f})"
    )

    # Task 6: Cost-optimal threshold on validation set, then evaluate once on test set
    best_lr = lr_grid.best_estimator_
    best_rf = rf_grid.best_estimator_

    lr_val_probs = best_lr.predict_proba(val_df[clean_cols])[:, 1]
    rf_val_probs = best_rf.predict_proba(val_df[clean_cols])[:, 1]

    lr_thresh, lr_val_cost, _ = find_cheapest_threshold(y_val, lr_val_probs)
    rf_thresh, rf_val_cost, _ = find_cheapest_threshold(y_val, rf_val_probs)

    print("\n=== TASK 6: Threshold Selection (Validation) & Single Test Evaluation ===")
    print(f"Val cheapest threshold - RF: {rf_thresh:.2f} (val cost INR {rf_val_cost:,})")
    print(f"Val cheapest threshold - LR: {lr_thresh:.2f} (val cost INR {lr_val_cost:,})")

    # Evaluate once on test set
    rf_test_probs = best_rf.predict_proba(test_df[clean_cols])[:, 1]
    lr_test_probs = best_lr.predict_proba(test_df[clean_cols])[:, 1]

    rf_test_m = eval_binary_metrics(y_test, (rf_test_probs >= rf_thresh).astype(int))
    lr_test_m = eval_binary_metrics(y_test, (lr_test_probs >= lr_thresh).astype(int))

    no_action_cost = int(FN_COST_INR * y_test.sum())
    offer_all_cost = int(FP_COST_INR * (len(y_test) - y_test.sum()))
    print(f"Test baseline costs - No action: INR {no_action_cost:,}, Offer everybody: INR {offer_all_cost:,}")
    print(
        f"Test RF (t={rf_thresh:.2f}): TN={rf_test_m['tn']} FP={rf_test_m['fp']} FN={rf_test_m['fn']} TP={rf_test_m['tp']}, "
        f"prec={rf_test_m['precision']:.3f}, rec={rf_test_m['recall']:.3f}, f1={rf_test_m['f1']:.3f}, cost=INR {rf_test_m['cost']:,}"
    )
    print(
        f"Test LR (t={lr_thresh:.2f}): TN={lr_test_m['tn']} FP={lr_test_m['fp']} FN={lr_test_m['fn']} TP={lr_test_m['tp']}, "
        f"prec={lr_test_m['precision']:.3f}, rec={lr_test_m['recall']:.3f}, f1={lr_test_m['f1']:.3f}, cost=INR {lr_test_m['cost']:,}"
    )

    # Select model strictly by validation cost
    if rf_val_cost <= lr_val_cost:
        selected_name = "RandomForest"
        selected_model = best_rf
        selected_thresh = rf_thresh
        selected_test_probs = rf_test_probs
        selected_test_m = rf_test_m
    else:
        selected_name = "LogisticRegression"
        selected_model = best_lr
        selected_thresh = lr_thresh
        selected_test_probs = lr_test_probs
        selected_test_m = lr_test_m

    print(
        f"Selected by validation cost: {selected_name} (threshold={selected_thresh:.2f}, "
        f"test cost={selected_test_m['cost']:,} = {selected_test_m['cost'] / no_action_cost * 100:.1f}% of no-action)"
    )

    # Check Task 6 acceptance bars
    assert selected_test_m["cost"] <= 0.60 * no_action_cost, "Failed cost <= 60% bar"
    assert selected_test_m["recall"] >= 0.55, "Failed recall >= 0.55 bar"
    assert selected_test_m["f1"] >= 0.50, "Failed F1 >= 0.50 bar"

    # Task 7(a): Explanations (top 5 RF importances & LR coefficients)
    rf_feat_names = best_rf.named_steps["prep"].get_feature_names_out()
    rf_imps = pd.Series(best_rf.named_steps["clf"].feature_importances_, index=rf_feat_names).sort_values(ascending=False)
    lr_feat_names = best_lr.named_steps["prep"].get_feature_names_out()
    lr_coefs = pd.Series(best_lr.named_steps["clf"].coef_[0], index=lr_feat_names)

    print("\n=== TASK 7: Explanations, Persistence & Test Scores ===")
    print("Top 5 Random Forest features:")
    for fname, val in rf_imps.head(5).items():
        print(f"  {fname}: {val:.4f}")

    print("Selected Logistic Regression coefficients:")
    for fname in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__hours_watched_per_week", "cat__auto_renew_No"]:
        if fname in lr_coefs.index:
            print(f"  {fname}: {lr_coefs[fname]:+.4f}")

    # Task 7(b): Persist and verify exact reload reproduction
    model_path = OUTPUT_DIR / "churn_model.joblib"
    joblib.dump(selected_model, model_path)
    reloaded_model = joblib.load(model_path)
    reloaded_probs = reloaded_model.predict_proba(test_df[clean_cols])[:, 1]
    assert np.array_equal(selected_test_probs, reloaded_probs), "Reloaded model probabilities differ!"
    print(f"Saved {model_path}; reloaded predictions match original test probabilities exactly (max diff = {np.max(np.abs(selected_test_probs - reloaded_probs)):.1e}).")

    # Task 7(c): Write outputs/test_scores.csv
    scores_df = pd.DataFrame(
        {
            "subscriber_id": test_df["subscriber_id"],
            "churn_probability": np.round(selected_test_probs, 6),
            "churned": y_test.astype(int),
        }
    )
    scores_path = OUTPUT_DIR / "test_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"Wrote {scores_path} ({len(scores_df)} rows, columns={list(scores_df.columns)}).")


if __name__ == "__main__":
    main()
