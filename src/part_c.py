"""Part C: Segments, Spend Model and Revenue at Risk.

Clusters clean subscribers with K-means (K=2..8 sweep, final K=4), profiles
segments, verifies manual new-subscriber centroid assignment, writes
outputs/segments.csv, analyzes collinearity, fits LinearRegression/Ridge/Lasso
spend models on non-churners, runs coefficient stability checks, and writes
outputs/retention_priority.csv for the top 15 test subscribers by revenue at risk.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SUBS_PATH = Path("data/clean/subscribers.csv")
TEST_SCORES_PATH = Path("outputs/test_scores.csv")
OUTPUT_DIR = Path("outputs")

CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
COLLINEAR_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]


def assign_segment_names(profile_df: pd.DataFrame) -> dict[int, str]:
    """Assign business names deterministically from cluster profiles."""
    names: dict[int, str] = {}
    premium_cid = int(profile_df["mean_monthly_recharge"].idxmax())
    at_risk_cid = int(profile_df["churn_rate"].idxmax())
    names[premium_cid] = "Premium"
    if at_risk_cid == premium_cid:
        raise ValueError("Unexpected overlap between Premium and At-Risk clusters.")
    names[at_risk_cid] = "At-Risk"

    remaining = [int(cid) for cid in profile_df.index if cid not in names]
    # Distinguish remaining clusters by mean tenure (budget low-usage vs loyal mid-tier)
    remaining_sorted = sorted(remaining, key=lambda cid: float(profile_df.loc[cid, "mean_tenure"]))
    if len(remaining_sorted) == 2:
        names[remaining_sorted[0]] = "Budget Low-Usage"
        names[remaining_sorted[1]] = "Loyal Mid-Tier"
    else:
        for idx, cid in enumerate(remaining_sorted, start=1):
            names[cid] = f"Core Segment {idx}"
    return names


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    subs = pd.read_csv(SUBS_PATH)

    # Task 1: K-means sweep K=2..8
    scaler_km = StandardScaler()
    X_km = scaler_km.fit_transform(subs[CLUSTER_FEATURES])

    print("=== TASK 1: K-Means Sweep (K=2..8) ===")
    models_km: dict[int, KMeans] = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_km)
        sil = float(silhouette_score(X_km, labels))
        models_km[k] = km
        print(f"  K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")

    # Task 2: Final K=4 profile, business naming, hand assignment, segments.csv
    chosen_k = 4
    km_final = models_km[chosen_k]
    subs["segment_id"] = km_final.labels_

    profile = (
        subs.groupby("segment_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_monthly_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .sort_index()
    )
    seg_name_map = assign_segment_names(profile)
    profile["segment_name"] = [seg_name_map[cid] for cid in profile.index]
    subs["segment_name"] = subs["segment_id"].map(seg_name_map)

    print(f"\n=== TASK 2: Segment Profiles (K={chosen_k}) ===")
    print(profile.to_string())

    # Hand assignment for new subscriber: tenure=4, hours=15, monthly_recharge=520
    new_sub = np.array([[4.0, 15.0, 520.0]])
    z_hand = (new_sub[0] - scaler_km.mean_) / scaler_km.scale_
    dists = {
        int(cid): float(np.linalg.norm(z_hand - km_final.cluster_centers_[cid]))
        for cid in range(chosen_k)
    }
    sorted_dists = sorted(dists.items(), key=lambda kv: kv[1])
    hand_cid = sorted_dists[0][0]
    pred_cid = int(km_final.predict(scaler_km.transform(pd.DataFrame(new_sub, columns=CLUSTER_FEATURES)))[0])
    assert hand_cid == pred_cid, f"Hand assignment ({hand_cid}) != kmeans.predict ({pred_cid})"

    print("\nNew subscriber hand assignment (tenure=4, hours=15, monthly_recharge=520):")
    print(f"  Scaled vector z: {np.round(z_hand, 4).tolist()}")
    for cid, d in sorted_dists:
        print(f"  Cluster {cid} ({seg_name_map[cid]}): distance={d:.4f}")
    print(f"  Nearest={hand_cid} ({seg_name_map[hand_cid]}), kmeans.predict={pred_cid} (MATCH)")

    segments_out = subs[["subscriber_id", "segment_id", "segment_name"]]
    segments_out.to_csv(OUTPUT_DIR / "segments.csv", index=False)
    print(f"Wrote outputs/segments.csv ({len(segments_out)} rows).")

    # Task 3(a): Collinearity
    corr = subs[COLLINEAR_FEATURES].corr()
    print("\n=== TASK 3(a): Viewing Feature Correlation Matrix ===")
    print(corr.round(3).to_string())
    print("Pairs with |r| > 0.9:")
    for i in range(len(COLLINEAR_FEATURES)):
        for j in range(i + 1, len(COLLINEAR_FEATURES)):
            r = float(corr.iloc[i, j])
            if abs(r) > 0.9:
                print(f"  {COLLINEAR_FEATURES[i]} -- {COLLINEAR_FEATURES[j]}: {r:.3f}")

    # Task 3(b): Spend model on non-churners
    non_churn = subs.loc[subs["churned"] == 0].copy()
    X_sp = non_churn[SPEND_FEATURES]
    y_sp = non_churn["next_cycle_recharge_inr"].astype(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X_sp, y_sp, test_size=0.2, random_state=42)
    print(f"\n=== TASK 3(b): Spend Model (Non-churners) ===")
    print(f"Split: train={len(X_tr)}, test={len(X_te)}")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lr_cv_r2 = float(cross_val_score(lr_pipe, X_tr, y_tr, cv=5, scoring="r2").mean())
    lr_pipe.fit(X_tr, y_tr)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        param_grid={"model__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_tr, y_tr)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
        param_grid={"model__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_tr, y_tr)

    for name, est, best_a, cv_r2 in [
        ("LinearRegression", lr_pipe, None, lr_cv_r2),
        ("Ridge", ridge_grid.best_estimator_, ridge_grid.best_params_["model__alpha"], float(ridge_grid.best_score_)),
        ("Lasso", lasso_grid.best_estimator_, lasso_grid.best_params_["model__alpha"], float(lasso_grid.best_score_)),
    ]:
        preds = est.predict(X_te)
        te_r2 = float(r2_score(y_te, preds))
        te_mae = float(mean_absolute_error(y_te, preds))
        te_rmse = float(root_mean_squared_error(y_te, preds))
        print(
            f"  {name:16s}: best_alpha={str(best_a):5s}, cv_r2={cv_r2:.4f}, "
            f"test_r2={te_r2:.4f}, test_mae={te_mae:.2f}, test_rmse={te_rmse:.2f}"
        )

    # Task 3(c): Lasso coefficients
    lasso_coefs = pd.Series(lasso_grid.best_estimator_.named_steps["model"].coef_, index=SPEND_FEATURES)
    zero_feats = list(lasso_coefs.loc[lasso_coefs == 0].index)
    print("\n=== TASK 3(c): Lasso Coefficients ===")
    print(lasso_coefs.round(4).to_string())
    print(f"Exactly zero coefficients: {zero_feats}")

    # Task 3(d): Coefficient stability experiment
    hours_idx = SPEND_FEATURES.index("hours_watched_per_week")
    lr_hours_coefs = []
    ridge30_hours_coefs = []
    for k in range(5):
        X_sub = X_tr.sample(frac=0.8, random_state=k)
        y_sub = y_tr.loc[X_sub.index]
        p_lr = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_sub, y_sub)
        p_rd = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(X_sub, y_sub)
        lr_hours_coefs.append(float(p_lr.named_steps["model"].coef_[hours_idx]))
        ridge30_hours_coefs.append(float(p_rd.named_steps["model"].coef_[hours_idx]))

    lr_std_pop = float(np.std(lr_hours_coefs, ddof=0))
    rd_std_pop = float(np.std(ridge30_hours_coefs, ddof=0))
    lr_std_samp = float(np.std(lr_hours_coefs, ddof=1))
    rd_std_samp = float(np.std(ridge30_hours_coefs, ddof=1))
    print("\n=== TASK 3(d): Stability of hours_watched_per_week Coefficient (5 x 80% subsamples) ===")
    print(f"  LinearRegression coefs: {[round(c, 3) for c in lr_hours_coefs]} -> std(ddof=0)={lr_std_pop:.3f}, std(ddof=1)={lr_std_samp:.3f}")
    print(f"  Ridge(alpha=30)  coefs: {[round(c, 3) for c in ridge30_hours_coefs]} -> std(ddof=0)={rd_std_pop:.3f}, std(ddof=1)={rd_std_samp:.3f}")
    assert rd_std_pop < lr_std_pop

    # Task 4: Revenue at risk on the 480 test subscribers
    test_scores = pd.read_csv(TEST_SCORES_PATH)
    test_merged = test_scores.merge(subs, on=["subscriber_id", "churned"], how="left")
    best_ridge = ridge_grid.best_estimator_
    test_merged["predicted_next_recharge_inr"] = np.round(best_ridge.predict(test_merged[SPEND_FEATURES]), 2)
    test_merged["revenue_at_risk_inr"] = np.round(
        test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"], 2
    )

    priority_15 = (
        test_merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[
            [
                "subscriber_id",
                "churn_probability",
                "predicted_next_recharge_inr",
                "revenue_at_risk_inr",
                "segment_name",
                "churned",
            ]
        ]
        .reset_index(drop=True)
    )
    priority_15.to_csv(OUTPUT_DIR / "retention_priority.csv", index=False)

    total_rar_15 = float(priority_15["revenue_at_risk_inr"].sum())
    churned_in_15 = int(priority_15["churned"].sum())
    print("\n=== TASK 4: Top 15 Revenue at Risk ===")
    print(priority_15.to_string(index=False))
    print(f"Sum of revenue_at_risk_inr (top 15) = INR {total_rar_15:,.2f}")
    print(f"Actual churners in top 15 = {churned_in_15} / 15")
    assert churned_in_15 >= 9, "Top 15 priority list failed >= 9 churners bar"


if __name__ == "__main__":
    main()
