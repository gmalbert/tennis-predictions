"""
train.py
--------
Full model training pipeline.

Reads:   data_files/features_2020_present.parquet
Writes:  data_files/tennis_predictor.pkl

Usage:
    python train.py            # train all models, save best
    python train.py --no-nn    # skip slow Neural Network
    python train.py --test-year 2024   # change test cutoff
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from features import FEATURE_COLS, UNSIGNED_FEATURE_COLS, prepare_training_data
from tennis_analytics.modeling import IsotonicCalibratedModel, SurfaceSpecificEnsemble
from tennis_analytics.validation import expanding_tournament_splits, player_leakage_audit, probability_metrics

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = "data_files"
PARQUET    = os.path.join(DATA_DIR, "features_2020_present.parquet")
MODEL_PATH = os.path.join(DATA_DIR, "tennis_predictor.pkl")


# ── Section 1 — ELO-only baseline ─────────────────────────────────────────────

def elo_baseline(X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Predict the player with the higher overall ELO wins (elo_diff > 0)."""
    elo_col = FEATURE_COLS.index("elo_diff")
    proba   = (X_test[:, elo_col] > 0).astype(float)   # 1.0 or 0.0
    preds   = proba.astype(int)
    acc     = float(np.mean(preds == y_test))
    auc     = float(roc_auc_score(y_test, proba))
    brier   = float(brier_score_loss(y_test, proba))
    ll      = float(log_loss(y_test, np.clip(proba, 1e-7, 1 - 1e-7)))
    print(f"ELO-only baseline : acc={acc:.2%}  auc={auc:.3f}  brier={brier:.4f}  logloss={ll:.4f}")
    return {"accuracy": acc, "auc": auc, "brier": brier, "log_loss": ll}


def surface_elo_baseline(X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Probabilistic surface-adjusted Elo baseline for the release audit."""
    index = FEATURE_COLS.index("surface_elo_diff")
    difference = X_test[:, index]
    probability = 1.0 / (1.0 + 10.0 ** (-difference / 400.0))
    prediction = (probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, prediction)),
        "auc": float(roc_auc_score(y_test, probability)),
        "brier": float(brier_score_loss(y_test, probability)),
        "log_loss": float(log_loss(y_test, probability)),
    }


# ── Section 2 — Scikit-learn + XGBoost models ─────────────────────────────────

def _score_model(model, X_test, y_test) -> dict:
    """Compute all evaluation metrics for a fitted model."""
    preds = model.predict(X_test)
    acc   = float(accuracy_score(y_test, preds))
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
    else:
        proba = preds.astype(float)
    auc    = float(roc_auc_score(y_test, proba))
    brier  = float(brier_score_loss(y_test, proba))
    ll     = float(log_loss(y_test, proba))
    return {"accuracy": acc, "auc": auc, "brier": brier, "log_loss": ll, "_proba": proba}


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    feature_names: list[str] = FEATURE_COLS,
    train_nn: bool = True,
) -> dict:
    """
    Train Decision Tree, Random Forest, XGBoost, and (optionally) Neural Network.
    Returns a dict: {model_name: {"model": ..., "accuracy": float}}
    """
    results: dict = {}

    # ---- Decision Tree ----
    dt = DecisionTreeClassifier(max_depth=10, min_samples_split=5, random_state=42)
    dt.fit(X_train, y_train)
    dt_scores = _score_model(dt, X_test, y_test)
    results["Decision Tree"] = {"model": dt, **dt_scores}
    print(f"Decision Tree     : acc={dt_scores['accuracy']:.2%}  auc={dt_scores['auc']:.3f}  brier={dt_scores['brier']:.4f}")

    # ---- Random Forest ----
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_scores = _score_model(rf, X_test, y_test)
    results["Random Forest"] = {"model": rf, **rf_scores}
    print(f"Random Forest     : acc={rf_scores['accuracy']:.2%}  auc={rf_scores['auc']:.3f}  brier={rf_scores['brier']:.4f}")

    print("\n  Feature importances (RF):")
    for feat, imp in sorted(
        zip(feature_names, rf.feature_importances_), key=lambda x: -x[1]
    ):
        print(f"    {feat:22s}: {imp:.4f}")

    # ---- XGBoost ----
    try:
        import xgboost as xgb  # noqa: PLC0415

        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
        )
        xgb_model.fit(X_train, y_train)
        xgb_scores = _score_model(xgb_model, X_test, y_test)
        results["XGBoost"] = {"model": xgb_model, **xgb_scores}
        print(f"\nXGBoost           : acc={xgb_scores['accuracy']:.2%}  auc={xgb_scores['auc']:.3f}  brier={xgb_scores['brier']:.4f}")
    except ImportError:
        print("XGBoost not installed — pip install xgboost")

    # ---- Neural Network (optional — slow) ----
    if "surface_enc" in feature_names:
        surface_model = SurfaceSpecificEnsemble(feature_names.index("surface_enc"))
        surface_model.fit(X_train, y_train)
        surface_scores = _score_model(surface_model, X_test, y_test)
        results["Surface Ensemble"] = {"model": surface_model, **surface_scores}
        print(
            f"Surface Ensemble   : acc={surface_scores['accuracy']:.2%}  "
            f"auc={surface_scores['auc']:.3f}  brier={surface_scores['brier']:.4f}"
        )

    if train_nn:
        nn = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            random_state=42,
            early_stopping=True,
            verbose=False,
        )
        nn.fit(X_train, y_train)
        nn_scores = _score_model(nn, X_test, y_test)
        results["Neural Network"] = {"model": nn, **nn_scores}
        print(f"Neural Network    : acc={nn_scores['accuracy']:.2%}  auc={nn_scores['auc']:.3f}  brier={nn_scores['brier']:.4f}")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print(f"{'MODEL':<20} {'ACC':>7} {'AUC':>7} {'BRIER':>8} {'LOGLOSS':>9}")
    print("-" * 60)
    best_loss = min(v["log_loss"] for v in results.values())
    for name, data in results.items():
        marker = " <--" if data["log_loss"] == best_loss else ""
        print(
            f"  {name:<20} {data['accuracy']:>6.2%} {data['auc']:>7.3f}"
            f" {data['brier']:>8.4f} {data['log_loss']:>9.4f}{marker}"
        )
    print()
    return results


# ── Section 3 — Model serialization ───────────────────────────────────────────

def save_best_model(
    results: dict,
    feature_names: list[str],
    y_test: np.ndarray | None = None,
    meta: dict | None = None,
    output_path: str = MODEL_PATH,
) -> str:
    """Persist the best model (by accuracy) + full evaluation data to a pickle file."""
    best_name = min(results, key=lambda k: results[k]["log_loss"])
    best      = results[best_name]
    best_model = best["model"]

    # ---- Feature importances (for RF / XGBoost / tree-based) ----
    feat_imp = None
    if hasattr(best_model, "feature_importances_"):
        feat_imp = [
            {"feature": f, "importance": float(i)}
            for f, i in sorted(
                zip(feature_names, best_model.feature_importances_),
                key=lambda x: -x[1],
            )
        ]

    # ---- Calibration curve (best model) ----
    cal_data = None
    if y_test is not None and best.get("_proba") is not None:
        frac_pos, mean_pred = calibration_curve(y_test, best["_proba"], n_bins=10)
        cal_data = {
            "fraction_of_positives": frac_pos.tolist(),
            "mean_predicted_value":  mean_pred.tolist(),
        }

    # ---- ROC curve (best model) ----
    roc_data = None
    if y_test is not None and best.get("_proba") is not None:
        fpr, tpr, _ = roc_curve(y_test, best["_proba"])
        # downsample to ≤200 points so pkl stays small
        step = max(1, len(fpr) // 200)
        roc_data = {
            "fpr": fpr[::step].tolist(),
            "tpr": tpr[::step].tolist(),
            "auc": best["auc"],
        }

    # ---- All metrics (strip internal _proba from results) ----
    all_metrics = {
        k: {m: v for m, v in d.items() if not m.startswith("_") and m != "model"}
        for k, d in results.items()
    }

    save_data = {
        "model":          best_model,
        "model_name":     best_name,
        "model_version":  f"{best_name.lower().replace(' ', '-')}-v2",
        "feature_names":  feature_names,
        "accuracy":       best["accuracy"],
        "auc":            best["auc"],
        "brier":          best["brier"],
        "log_loss":       best["log_loss"],
        "all_metrics":    all_metrics,
        "feature_importances": feat_imp,
        "calibration_data":    cal_data,
        "roc_data":            roc_data,
        **(meta or {}),
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(save_data, f)

    print(f"Saved: {output_path}")
    print(f"  Best model : {best_name}  acc={best['accuracy']:.2%}  auc={best['auc']:.3f}  brier={best['brier']:.4f}")
    return output_path


def load_model(path: str = MODEL_PATH) -> dict:
    """Load the pickled model dict.  Keys: model, model_name, feature_names, accuracy."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(test_year: int = 2025, train_nn: bool = True) -> dict:
    print(f"Loading features from {PARQUET} …")
    df = pd.read_parquet(PARQUET)
    print(f"  Shape: {df.shape}")

    # Prepare balanced train / test arrays
    X_train, y_train, X_test, y_test, tr_df, te_df = prepare_training_data(
        df, FEATURE_COLS, test_year=test_year
    )

    print(f"\nRunning ELO-only baseline on {len(y_test):,} test rows ...")
    elo_metrics = elo_baseline(X_test, y_test)
    surface_elo_metrics = surface_elo_baseline(X_test, y_test)

    print(f"\nTraining models (train <= {test_year-1}, test >= {test_year}) ...")
    # Later calibration tournaments are separated from fitting by a complete
    # tournament gap, preventing same-event leakage across the boundary.
    tournament_key = tr_df["tourney_id"].astype(str)
    tournament_order = (
        tr_df.assign(_tournament=tournament_key)
        .groupby("_tournament")["tourney_date"]
        .min().sort_values().index.tolist()
    )
    target_calibration_rows = max(200, int(len(tr_df) * 0.12))
    calibration_tournaments: list[str] = []
    calibration_rows = 0
    cursor = len(tournament_order) - 1
    while cursor >= 2 and calibration_rows < target_calibration_rows:
        tournament = tournament_order[cursor]
        calibration_tournaments.append(tournament)
        calibration_rows += int((tournament_key == tournament).sum())
        cursor -= 1
    gap_tournaments = [tournament_order[cursor]] if cursor >= 0 else []
    calibration_mask = tournament_key.isin(calibration_tournaments).to_numpy()
    gap_mask = tournament_key.isin(gap_tournaments).to_numpy()
    fit_mask = ~(calibration_mask | gap_mask)
    X_fit, y_fit = X_train[fit_mask], y_train[fit_mask]
    X_cal, y_cal = X_train[calibration_mask], y_train[calibration_mask]
    results = train_all_models(X_fit, y_fit, X_test, y_test, FEATURE_COLS, train_nn)
    calibrated_results = {}
    for name, data in results.items():
        estimator = data["model"]
        if not hasattr(estimator, "predict_proba"):
            calibrated_results[name] = data
            continue
        calibrated = IsotonicCalibratedModel(estimator).fit_calibration(X_cal, y_cal)
        scores = _score_model(calibrated, X_test, y_test)
        calibrated_results[name] = {"model": calibrated, **scores}
        print(
            f"Calibrated {name:<18}: acc={scores['accuracy']:.2%} "
            f"brier={scores['brier']:.4f} logloss={scores['log_loss']:.4f}"
        )
    results = calibrated_results

    # Recent expanding-window folds audit tournament gaps and player cold
    # starts. A compact RF keeps this validation practical in the nightly job.
    valid_frame = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    expanding_folds = expanding_tournament_splits(
        valid_frame,
        min_train_tournaments=20,
        gap_tournaments=1,
        calibration_tournaments=3,
    )
    direction = np.array([1.0 if name in UNSIGNED_FEATURE_COLS else -1.0 for name in FEATURE_COLS])

    def oriented(indices: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rows = valid_frame.loc[indices, FEATURE_COLS].to_numpy(dtype=float)
        rng = np.random.default_rng(seed)
        keep = rng.random(len(rows)) < 0.5
        values = rows.copy()
        values[~keep] *= direction
        return values, keep.astype(int)

    expanding_metrics = []
    for fold_number, fold in enumerate(expanding_folds[-3:]):
        fold_train_x, fold_train_y = oriented(fold.train_index, 100 + fold_number)
        fold_cal_x, fold_cal_y = oriented(fold.calibration_index, 200 + fold_number)
        fold_test_x, fold_test_y = oriented(fold.test_index, 300 + fold_number)
        if min(len(fold_train_y), len(fold_cal_y), len(fold_test_y)) == 0:
            continue
        fold_model = RandomForestClassifier(
            n_estimators=80, max_depth=12, min_samples_split=6,
            random_state=500 + fold_number, n_jobs=-1,
        ).fit(fold_train_x, fold_train_y)
        calibrated_fold = IsotonicCalibratedModel(fold_model).fit_calibration(fold_cal_x, fold_cal_y)
        fold_probability = calibrated_fold.predict_proba(fold_test_x)[:, 1]
        expanding_metrics.append({
            "test_tournament": fold.test_tournament,
            "train_rows": len(fold_train_y),
            "calibration_rows": len(fold_cal_y),
            "test_rows": len(fold_test_y),
            **probability_metrics(fold_test_y, fold_probability),
            "player_cold_start": player_leakage_audit(
                valid_frame, fold.train_index, fold.test_index,
                player_cols=("winner_id", "loser_id"),
            ),
        })

    best_name = min(results, key=lambda key: results[key]["log_loss"])
    best_probability = results[best_name]["_proba"]
    audit = te_df.reset_index(drop=True).copy()
    audit["target"] = y_test
    audit["model_probability"] = best_probability
    market_w = pd.to_numeric(audit.get("mkt_prob_w"), errors="coerce")
    audit["market_probability"] = np.where(y_test == 1, market_w, 1.0 - market_w)
    audit["favorite_status"] = np.where(audit["market_probability"] >= 0.5, "favorite", "underdog")
    audit["ranking_gap"] = pd.cut(
        pd.to_numeric(audit.get("rank_diff"), errors="coerce").abs(),
        bins=[-np.inf, 10, 50, 100, np.inf], labels=["0-10", "11-50", "51-100", "100+"],
    )
    audit["odds_bucket"] = pd.cut(
        audit["market_probability"], bins=[0, .25, .4, .6, .75, 1],
        labels=["<25%", "25-40%", "40-60%", "60-75%", ">75%"], include_lowest=True,
    )
    segment_rows = []
    audit["format"] = audit.get("best_of", 3).astype(str).map({"3": "best-of-3", "5": "best-of-5"}).fillna("other")
    qualifier_w = pd.to_numeric(audit.get("qualifier_w", 0), errors="coerce").fillna(0)
    qualifier_l = pd.to_numeric(audit.get("qualifier_l", 0), errors="coerce").fillna(0)
    audit["qualifier_status"] = np.where((qualifier_w + qualifier_l) > 0, "qualifier_involved", "tour_players")
    for segment in ("tour", "surface", "round", "tourney_level", "format", "qualifier_status", "favorite_status", "ranking_gap", "odds_bucket"):
        if segment not in audit:
            continue
        for value, group in audit.groupby(segment, observed=False, dropna=False):
            if len(group) < 2:
                continue
            prob = np.clip(group["model_probability"].to_numpy(float), 1e-7, 1 - 1e-7)
            target = group["target"].to_numpy(int)
            segment_rows.append({
                "segment": segment, "value": str(value), "forecasts": len(group),
                "accuracy": float(np.mean((prob >= .5) == target)),
                "brier": float(brier_score_loss(target, prob)),
                "log_loss": float(log_loss(target, prob, labels=[0, 1])),
            })
    market_valid = audit.dropna(subset=["market_probability"])
    market_comparison = None
    if len(market_valid):
        market_p = np.clip(market_valid["market_probability"].to_numpy(float), 1e-7, 1 - 1e-7)
        model_p = np.clip(market_valid["model_probability"].to_numpy(float), 1e-7, 1 - 1e-7)
        target = market_valid["target"].to_numpy(int)
        market_comparison = {
            "forecasts": len(market_valid),
            "model_log_loss": float(log_loss(target, model_p, labels=[0, 1])),
            "market_log_loss": float(log_loss(target, market_p, labels=[0, 1])),
            "model_brier": float(brier_score_loss(target, model_p)),
            "market_brier": float(brier_score_loss(target, market_p)),
        }

    meta = {
        "elo_baseline_acc": elo_metrics["accuracy"],
        "elo_baseline":     elo_metrics,
        "surface_elo_baseline": surface_elo_metrics,
        "test_year":        test_year,
        "train_rows":       len(y_train),
        "test_rows":        len(y_test),
        "calibration_rows": len(y_cal),
        "calibration_tournaments": calibration_tournaments,
        "gap_tournaments": gap_tournaments,
        "expanding_window_folds": len(expanding_folds),
        "expanding_window_metrics": expanding_metrics,
        "validation_strategy": "tournament-forward holdout; expanding-window audits with tournament gap, player cold-start checks, and later isotonic calibration tournaments",
        "segment_metrics": segment_rows,
        "market_comparison": market_comparison,
        "parquet_path":     PARQUET,
        "train_date":       pd.Timestamp.now().isoformat(),
    }
    save_best_model(results, FEATURE_COLS, y_test=y_test, meta=meta)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train tennis prediction models.")
    parser.add_argument("--test-year", type=int, default=2025,
                        help="First year used as test set (default: 2025)")
    parser.add_argument("--no-nn", action="store_true",
                        help="Skip the slower Neural Network model")
    args = parser.parse_args()
    main(test_year=args.test_year, train_nn=not args.no_nn)
