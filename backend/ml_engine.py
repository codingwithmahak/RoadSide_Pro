"""ML Engine for Road Accident Severity Prediction, SHAP Explainability, and Hotspot Detection."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_EXPLAINER_CACHE: Dict[Tuple[str, int], shap.TreeExplainer] = {}


def _get_tree_explainer(bundle: Dict[str, Any], xgb_model: XGBClassifier) -> shap.TreeExplainer:
    key = (str(bundle.get("trained_at", "")), id(xgb_model))
    explainer = _EXPLAINER_CACHE.get(key)
    if explainer is None:
        if len(_EXPLAINER_CACHE) > 4:
            _EXPLAINER_CACHE.clear()
        explainer = shap.TreeExplainer(xgb_model)
        _EXPLAINER_CACHE[key] = explainer
    return explainer

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, label_binarize
from xgboost import XGBClassifier

from backend.data_generator import REQUIRED_FEATURE_COLUMNS, SEVERITY_CLASSES, TARGET_COLUMN

NUMERIC_FEATURES = [
    "hour",
    "month",
    "latitude",
    "longitude",
    "speed_limit",
    "visibility_km",
    "vehicles_involved",
]

CATEGORICAL_FEATURES = [
    "day_of_week",
    "area_type",
    "road_type",
    "junction_type",
    "weather",
    "light_condition",
    "road_surface",
    "traffic_density",
    "driver_age_group",
    "alcohol_suspected",
]


@dataclass
class PredictionResult:
    predicted_severity: str
    probabilities: Dict[str, float]
    risk_score: float
    risk_tier: str
    shap_contributions: List[Dict[str, Any]]
    recommendations: List[str]


def compute_risk_score(probs: Dict[str, float]) -> Tuple[float, str]:
    """Convert class probabilities into a calibrated 0-100 risk score and tier."""
    score = (
        probs.get("Slight", 0.0) * 15.0
        + probs.get("Serious", 0.0) * 62.0
        + probs.get("Fatal", 0.0) * 100.0
    )
    score = float(np.clip(round(score, 1), 0.0, 100.0))
    if score >= 75.0:
        tier = "Critical"
    elif score >= 55.0:
        tier = "High"
    elif score >= 30.0:
        tier = "Moderate"
    else:
        tier = "Low"
    return score, tier


def generate_recommendations(features: Dict[str, Any], risk_score: float) -> List[str]:
    """Generate actionable traffic & safety recommendations based on risk drivers."""
    recs: List[str] = []
    speed = float(features.get("speed_limit", 45))
    vis = float(features.get("visibility_km", 10.0))
    weather = str(features.get("weather", "Clear"))
    light = str(features.get("light_condition", "Daylight"))
    surface = str(features.get("road_surface", "Dry"))
    alcohol = str(features.get("alcohol_suspected", "No"))
    junction = str(features.get("junction_type", "Midblock"))

    if speed >= 55:
        recs.append("Deploy variable speed limit (VSL) signs to reduce corridor speeds by 10-15 mph.")
    if light == "Dark - No Streetlights":
        recs.append("Prioritize adaptive LED streetlighting and reflective lane markers on unlit segments.")
    if weather in ("Heavy Rain", "Fog") or vis < 3.0:
        recs.append("Activate dynamic weather warning VMS boards and fog/hydroplaning alerts.")
    if surface in ("Wet", "Standing Water"):
        recs.append("Inspect corridor drainage and apply high-friction surface treatment (HFST).")
    if junction in ("Unsignalized Junction", "Highway Ramp"):
        recs.append("Evaluate signalization, ramp metering, or protected turn phasing at this junction.")
    if alcohol == "Yes":
        recs.append("Schedule targeted late-night/weekend DUI enforcement patrols in this zone.")
    if risk_score >= 70.0 and len(recs) < 4:
        recs.append("Pre-stage emergency medical response (EMS) units near high-severity cluster.")

    if not recs:
        recs.append("Maintain standard traffic monitoring and periodic pavement marking inspections.")
    return recs[:5]


def _build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _extract_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    names: List[str] = []
    names.extend(NUMERIC_FEATURES)
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    for col, cats in zip(CATEGORICAL_FEATURES, cat_encoder.categories_):
        for cat in cats:
            names.append(f"{col}={cat}")
    return names


def _base_feature_name(encoded_name: str) -> str:
    if "=" in encoded_name:
        return encoded_name.split("=", 1)[0]
    return encoded_name


def _evaluate_model(
    name: str,
    model: Any,
    X_test_t: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    y_pred = model.predict(X_test_t)
    y_prob = model.predict_proba(X_test_t)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
    try:
        roc_auc = float(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr"))
    except ValueError:
        roc_auc = 0.0

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names)))).tolist()
    cls_report = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    roc_curves: Dict[str, Dict[str, Any]] = {}
    for idx, cls_name in enumerate(class_names):
        if y_bin[:, idx].sum() > 0 and y_bin[:, idx].sum() < len(y_test):
            fpr, tpr, _ = roc_curve(y_bin[:, idx], y_prob[:, idx])
            # Downsample curve points to keep payload compact
            if len(fpr) > 80:
                sel = np.linspace(0, len(fpr) - 1, 80, dtype=int)
                fpr, tpr = fpr[sel], tpr[sel]
            cls_auc = float(roc_auc_score(y_bin[:, idx], y_prob[:, idx]))
            roc_curves[cls_name] = {
                "fpr": [round(float(x), 4) for x in fpr],
                "tpr": [round(float(x), 4) for x in tpr],
                "auc": round(cls_auc, 4),
            }

    return {
        "model_name": name,
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "roc_auc_ovr": round(roc_auc, 4),
        "confusion_matrix": cm,
        "per_class": {
            cls_name: {
                "precision": round(float(cls_report[cls_name]["precision"]), 4),
                "recall": round(float(cls_report[cls_name]["recall"]), 4),
                "f1": round(float(cls_report[cls_name]["f1-score"]), 4),
                "support": int(cls_report[cls_name]["support"]),
            }
            for cls_name in class_names
        },
        "roc_curves": roc_curves,
    }


def _extract_shap_array(explainer: shap.TreeExplainer, X_matrix: np.ndarray, class_idx: int) -> np.ndarray:
    """Normalize SHAP output across SHAP/XGBoost versions to (n_samples, n_features) for a target class."""
    raw = explainer.shap_values(X_matrix)
    if isinstance(raw, list):
        arr = np.asarray(raw[class_idx])
    else:
        arr = np.asarray(raw)
        if arr.ndim == 3:
            arr = arr[:, :, class_idx]
    return arr


def train_and_save_models(
    df: pd.DataFrame,
    bundle_path: Path,
    metadata_path: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train XGBoost, Random Forest, and Logistic Regression, compute SHAP & metrics, and persist bundle."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    work_df = df.copy()
    X = work_df[REQUIRED_FEATURE_COLUMNS]
    y_raw = work_df[TARGET_COLUMN].astype(str)

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(SEVERITY_CLASSES)
    y = label_encoder.transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )

    preprocessor = _build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = _extract_feature_names(preprocessor)

    xgb_model = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=len(SEVERITY_CLASSES),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_t, y_train)

    rf_model = RandomForestClassifier(
        n_estimators=180,
        max_depth=14,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    rf_model.fit(X_train_t, y_train)

    lr_model = LogisticRegression(
        max_iter=800,
        class_weight="balanced",
        random_state=seed,
    )
    lr_model.fit(X_train_t, y_train)

    metrics = {
        "XGBoost": _evaluate_model("XGBoost", xgb_model, X_test_t, y_test, SEVERITY_CLASSES),
        "Random Forest": _evaluate_model("Random Forest", rf_model, X_test_t, y_test, SEVERITY_CLASSES),
        "Logistic Regression": _evaluate_model("Logistic Regression", lr_model, X_test_t, y_test, SEVERITY_CLASSES),
    }

    # Global SHAP summary on up to 350 test samples for speed & accuracy
    explainer = shap.TreeExplainer(xgb_model)
    sample_size = min(350, X_test_t.shape[0])
    X_shap_sample = X_test_t[:sample_size]
    X_shap_raw = X_test.iloc[:sample_size].reset_index(drop=True)

    # Compute mean |SHAP| across all classes for global importance
    shap_by_class: Dict[str, np.ndarray] = {}
    for cls_idx, cls_name in enumerate(SEVERITY_CLASSES):
        shap_by_class[cls_name] = _extract_shap_array(explainer, X_shap_sample, cls_idx)

    mean_abs_encoded = np.mean(
        [np.mean(np.abs(shap_by_class[c]), axis=0) for c in SEVERITY_CLASSES], axis=0
    )

    # Aggregate encoded features back to base feature names
    base_importance: Dict[str, float] = {}
    for fname, val in zip(feature_names, mean_abs_encoded):
        base = _base_feature_name(fname)
        base_importance[base] = base_importance.get(base, 0.0) + float(val)

    global_shap_features = sorted(
        [{"feature": k, "mean_abs_shap": round(v, 5)} for k, v in base_importance.items()],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    top_encoded_shap = sorted(
        [{"feature": fname, "mean_abs_shap": round(float(val), 5)} for fname, val in zip(feature_names, mean_abs_encoded)],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )[:15]

    # Store compact beeswarm data for Fatal & Serious classes
    fatal_shap = shap_by_class["Fatal"]
    serious_shap = shap_by_class["Serious"]

    bundle = {
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "xgb_model": xgb_model,
        "rf_model": rf_model,
        "lr_model": lr_model,
        "class_names": SEVERITY_CLASSES,
        "metrics": metrics,
        "global_shap_features": global_shap_features,
        "top_encoded_shap": top_encoded_shap,
        "shap_sample": {
            "X_raw": X_shap_raw,
            "X_transformed": X_shap_sample,
            "fatal_shap": fatal_shap,
            "serious_shap": serious_shap,
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_total": int(len(work_df)),
    }
    tmp_bundle = bundle_path.with_suffix(".joblib.tmp")
    joblib.dump(bundle, tmp_bundle)
    os.replace(tmp_bundle, bundle_path)

    metadata = {
        "trained_at": bundle["trained_at"],
        "n_total": bundle["n_total"],
        "n_train": bundle["n_train"],
        "n_test": bundle["n_test"],
        "classes": SEVERITY_CLASSES,
        "primary_model": "XGBoost",
        "metrics_summary": {
            name: {
                "accuracy": m["accuracy"],
                "f1_macro": m["f1_macro"],
                "f1_weighted": m["f1_weighted"],
                "roc_auc_ovr": m["roc_auc_ovr"],
            }
            for name, m in metrics.items()
        },
    }
    tmp_meta = metadata_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(tmp_meta, metadata_path)
    return bundle


def load_or_train_bundle(
    df: pd.DataFrame,
    bundle_path: Path,
    metadata_path: Path,
) -> Dict[str, Any]:
    """Load persisted model bundle or train a new one if missing."""
    if bundle_path.exists():
        return joblib.load(bundle_path)
    return train_and_save_models(df, bundle_path, metadata_path)


def predict_single(bundle: Dict[str, Any], payload: Dict[str, Any]) -> PredictionResult:
    """Run severity prediction, risk scoring, local SHAP explanation, and safety recommendations."""
    row = {col: payload.get(col) for col in REQUIRED_FEATURE_COLUMNS}
    input_df = pd.DataFrame([row])

    preprocessor: ColumnTransformer = bundle["preprocessor"]
    xgb_model: XGBClassifier = bundle["xgb_model"]
    feature_names: List[str] = bundle["feature_names"]
    class_names: List[str] = bundle["class_names"]

    X_t = preprocessor.transform(input_df)
    probs_arr = xgb_model.predict_proba(X_t)[0]
    pred_idx = int(np.argmax(probs_arr))
    pred_label = class_names[pred_idx]

    probabilities = {cls_name: round(float(p), 4) for cls_name, p in zip(class_names, probs_arr)}
    risk_score, risk_tier = compute_risk_score(probabilities)

    # Local SHAP explanation using cached TreeExplainer
    explainer = _get_tree_explainer(bundle, xgb_model)
    target_explain_idx = pred_idx if pred_idx > 0 else class_names.index("Fatal")
    shap_vals = _extract_shap_array(explainer, X_t, target_explain_idx)[0]

    # Aggregate local SHAP back to base features for clean human-readable waterfall
    base_shap: Dict[str, float] = {}
    for fname, sval in zip(feature_names, shap_vals):
        base = _base_feature_name(fname)
        base_shap[base] = base_shap.get(base, 0.0) + float(sval)

    contributions = sorted(
        [
            {
                "feature": k,
                "value": str(row.get(k, "")),
                "shap_value": round(v, 5),
                "impact_direction": "Increases Risk" if v > 0 else "Reduces Risk",
                "target_class": class_names[target_explain_idx],
            }
            for k, v in base_shap.items()
        ],
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )

    recommendations = generate_recommendations(row, risk_score)

    return PredictionResult(
        predicted_severity=pred_label,
        probabilities=probabilities,
        risk_score=risk_score,
        risk_tier=risk_tier,
        shap_contributions=contributions,
        recommendations=recommendations,
    )


def detect_hotspots(
    df: pd.DataFrame,
    eps_km: float = 1.0,
    min_samples: int = 15,
) -> pd.DataFrame:
    """Detect spatial accident hotspots using haversine DBSCAN clustering."""
    if df.empty or len(df) < min_samples:
        return pd.DataFrame(
            columns=[
                "hotspot_id",
                "corridor",
                "latitude",
                "longitude",
                "incident_count",
                "fatal_count",
                "serious_count",
                "slight_count",
                "severity_index",
                "avg_speed_limit",
                "top_weather",
                "top_light",
                "radius_km",
            ]
        )

    coords_rad = np.radians(df[["latitude", "longitude"]].to_numpy())
    kms_per_radian = 6371.0088
    eps_rad = eps_km / kms_per_radian

    db = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine").fit(coords_rad)
    work = df.copy()
    work["cluster"] = db.labels_
    clustered = work[work["cluster"] >= 0]

    if clustered.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for cid, grp in clustered.groupby("cluster"):
        c_lat = float(grp["latitude"].mean())
        c_lon = float(grp["longitude"].mean())
        # Approximate cluster radius in km
        dlat = np.radians(grp["latitude"] - c_lat)
        dlon = np.radians(grp["longitude"] - c_lon)
        a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(c_lat)) * np.cos(np.radians(grp["latitude"])) * np.sin(dlon / 2) ** 2
        dists = 2 * kms_per_radian * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        radius_km = round(float(np.percentile(dists, 90)) if len(dists) > 1 else 0.5, 2)

        fatal_n = int((grp["severity"] == "Fatal").sum())
        serious_n = int((grp["severity"] == "Serious").sum())
        slight_n = int((grp["severity"] == "Slight").sum())
        total_n = len(grp)
        sev_idx = round((fatal_n * 3.0 + serious_n * 2.0 + slight_n * 1.0) / total_n, 2)

        corridor_name = str(grp["corridor"].mode().iloc[0]) if "corridor" in grp.columns else f"Zone {cid + 1}"
        rows.append(
            {
                "hotspot_id": f"HS-{int(cid) + 1:02d}",
                "corridor": corridor_name,
                "latitude": round(c_lat, 6),
                "longitude": round(c_lon, 6),
                "incident_count": total_n,
                "fatal_count": fatal_n,
                "serious_count": serious_n,
                "slight_count": slight_n,
                "severity_index": sev_idx,
                "avg_speed_limit": round(float(grp["speed_limit"].mean()), 1),
                "top_weather": str(grp["weather"].mode().iloc[0]),
                "top_light": str(grp["light_condition"].mode().iloc[0]),
                "radius_km": max(radius_km, 0.25),
            }
        )

    out = pd.DataFrame(rows).sort_values(["incident_count", "severity_index"], ascending=False).reset_index(drop=True)
    return out
