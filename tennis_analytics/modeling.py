"""Surface-specific ensemble and probability calibration wrappers."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


OUTRIGHT_FEATURES = [
    "surface_elo", "world_ranking", "draw_difficulty", "days_since_last_match",
    "tournament_wins_this_surface", "h2h_win_rate_likely_opponents", "age",
    "recent_form_l5_wins_pct", "fatigue", "momentum",
]


class OutrightModel:
    """Tournament-winner classifier with per-event probability normalization."""

    def __init__(self, random_state: int = 42):
        self.feature_names = list(OUTRIGHT_FEATURES)
        self.model = RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=3,
            class_weight="balanced", random_state=random_state, n_jobs=-1,
        )
        self.medians: dict[str, float] = {}

    def fit(self, frame) -> "OutrightModel":
        missing = set(self.feature_names + ["won_tournament"]) - set(frame.columns)
        if missing:
            raise ValueError(f"outright training data missing: {sorted(missing)}")
        for column in self.feature_names:
            numeric = np.asarray(frame[column], dtype=float)
            self.medians[column] = float(np.nanmedian(numeric)) if np.isfinite(numeric).any() else 0.0
        X = np.column_stack([
            np.nan_to_num(np.asarray(frame[column], dtype=float), nan=self.medians[column])
            for column in self.feature_names
        ])
        self.model.fit(X, np.asarray(frame["won_tournament"], dtype=int))
        return self

    def predict(self, entrants, tournament_col: str | None = None):
        X = np.column_stack([
            np.nan_to_num(
                np.asarray(
                    entrants[column] if column in entrants else np.full(len(entrants), self.medians.get(column, 0.0)),
                    dtype=float,
                ),
                nan=self.medians.get(column, 0.0),
            )
            for column in self.feature_names
        ])
        raw = self.model.predict_proba(X)[:, 1]
        result = entrants.copy()
        result["raw_outright_probability"] = raw
        if tournament_col and tournament_col in result:
            result["outright_probability"] = result.groupby(tournament_col)["raw_outright_probability"].transform(
                lambda values: values / values.sum() if values.sum() else 1.0 / len(values)
            )
        else:
            result["outright_probability"] = raw / raw.sum() if raw.sum() else 1.0 / len(raw)
        return result


class SurfaceSpecificEnsemble:
    """Global + hard/clay/grass/indoor specialists with a meta-classifier."""

    def __init__(self, surface_feature_index: int, random_state: int = 42):
        self.surface_feature_index = int(surface_feature_index)
        self.random_state = int(random_state)
        self.global_model = RandomForestClassifier(
            n_estimators=160, max_depth=14, min_samples_split=6,
            random_state=random_state, n_jobs=-1,
        )
        self.surface_models: dict[int, RandomForestClassifier] = {}
        self.meta_model = LogisticRegression(max_iter=500, random_state=random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SurfaceSpecificEnsemble":
        values = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=int)
        self.global_model.fit(values, labels)
        global_probability = self.global_model.predict_proba(values)[:, 1]
        specialist_probability = global_probability.copy()
        surfaces = np.rint(values[:, self.surface_feature_index]).astype(int)
        for surface in (0, 1, 2, 3):
            mask = surfaces == surface
            if mask.sum() < 50 or len(np.unique(labels[mask])) < 2:
                continue
            model = clone(self.global_model)
            model.set_params(random_state=self.random_state + surface + 1)
            model.fit(values[mask], labels[mask])
            self.surface_models[surface] = model
            specialist_probability[mask] = model.predict_proba(values[mask])[:, 1]
        meta = self._meta_features(values, global_probability, specialist_probability)
        self.meta_model.fit(meta, labels)
        return self

    def _meta_features(
        self,
        X: np.ndarray,
        global_probability: np.ndarray,
        specialist_probability: np.ndarray,
    ) -> np.ndarray:
        surfaces = np.rint(X[:, self.surface_feature_index]).astype(int)
        one_hot = np.column_stack([(surfaces == value).astype(float) for value in (0, 1, 2, 3)])
        return np.column_stack([global_probability, specialist_probability, one_hot])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        global_probability = self.global_model.predict_proba(values)[:, 1]
        specialist_probability = global_probability.copy()
        surfaces = np.rint(values[:, self.surface_feature_index]).astype(int)
        for surface, model in self.surface_models.items():
            mask = surfaces == surface
            if mask.any():
                specialist_probability[mask] = model.predict_proba(values[mask])[:, 1]
        probability = self.meta_model.predict_proba(
            self._meta_features(values, global_probability, specialist_probability)
        )[:, 1]
        return np.column_stack([1.0 - probability, probability])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.global_model.feature_importances_


class IsotonicCalibratedModel:
    """Serializable post-hoc calibrator fitted on a later time slice."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.calibrator = IsotonicRegression(out_of_bounds="clip")
        self.constant: float | None = None

    def fit_calibration(self, X: np.ndarray, y: np.ndarray) -> "IsotonicCalibratedModel":
        probability = self.estimator.predict_proba(X)[:, 1]
        if len(np.unique(probability)) < 2 or len(np.unique(y)) < 2:
            self.constant = float(np.mean(y))
        else:
            self.calibrator.fit(probability, y)
            self.constant = None
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.estimator.predict_proba(X)[:, 1]
        calibrated = np.full(len(raw), self.constant) if self.constant is not None else self.calibrator.predict(raw)
        calibrated = np.clip(calibrated, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - calibrated, calibrated])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def feature_importances_(self) -> np.ndarray:
        if hasattr(self.estimator, "feature_importances_"):
            return self.estimator.feature_importances_
        raise AttributeError("wrapped estimator has no feature importances")
