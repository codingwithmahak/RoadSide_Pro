"""API client for Roadside Pro FastAPI backend with Clerk auth headers and local ML fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests

from backend.auth import is_clerk_configured
from backend.data_generator import ensure_sample_dataset, generate_synthetic_dataset, validate_dataset
from backend.ml_engine import detect_hotspots, load_or_train_bundle, predict_single, train_and_save_models

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "sample_accidents.csv"
ACTIVE_DATA_PATH = ROOT_DIR / "data" / "active_accidents.csv"
BUNDLE_PATH = ROOT_DIR / "models" / "model_bundle.joblib"
METADATA_PATH = ROOT_DIR / "models" / "metadata.json"

API_BASE_URL = os.environ.get("ROADSIDE_API_URL", "http://127.0.0.1:8000")


def _auth_headers(token: Optional[str] = None) -> Dict[str, str]:
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def check_api_health(timeout: float = 1.2) -> Tuple[bool, Optional[Dict[str, Any]]]:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=timeout)
        if resp.status_code == 200:
            return True, resp.json()
    except Exception:
        pass
    return False, None


def get_auth_config() -> Dict[str, Any]:
    try:
        resp = requests.get(f"{API_BASE_URL}/auth/config", timeout=1.5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {"enabled": is_clerk_configured(), "publishable_key": "", "frontend_api": ""}


def verify_clerk_session_token(token: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
    try:
        resp = requests.get(
            f"{API_BASE_URL}/auth/me",
            headers=_auth_headers(token),
            timeout=5.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("authenticated"):
                return True, data.get("user")
    except Exception:
        pass
    return False, None


def get_active_dataset() -> pd.DataFrame:
    ensure_sample_dataset(DATA_PATH)
    path = ACTIVE_DATA_PATH if ACTIVE_DATA_PATH.exists() else DATA_PATH
    return pd.read_csv(path)


def get_model_bundle(df: pd.DataFrame) -> Dict[str, Any]:
    return load_or_train_bundle(df, BUNDLE_PATH, METADATA_PATH)


def predict_incident(
    payload: Dict[str, Any],
    bundle: Dict[str, Any],
    token: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    """Call FastAPI /predict if available, otherwise run local ML engine directly."""
    try:
        resp = requests.post(
            f"{API_BASE_URL}/predict",
            json=payload,
            headers=_auth_headers(token),
            timeout=2.5,
        )
        if resp.status_code == 200:
            return resp.json(), "FastAPI Live"
        if resp.status_code == 401:
            return {"session_expired": True}, "Session Expired"
    except Exception:
        pass

    res = predict_single(bundle, payload)
    return (
        {
            "predicted_severity": res.predicted_severity,
            "probabilities": res.probabilities,
            "risk_score": res.risk_score,
            "risk_tier": res.risk_tier,
            "shap_contributions": res.shap_contributions,
            "recommendations": res.recommendations,
        },
        "Local Engine",
    )


def upload_and_retrain(
    raw_df: pd.DataFrame,
    filename: str = "uploaded.csv",
    token: Optional[str] = None,
) -> Tuple[bool, list[str], Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    ok, issues, cleaned = validate_dataset(raw_df)
    if not ok:
        return False, issues, None, None

    api_online, _ = check_api_health(timeout=0.8)
    if api_online:
        try:
            csv_bytes = cleaned.to_csv(index=False).encode("utf-8")
            resp = requests.post(
                f"{API_BASE_URL}/dataset/upload?retrain=true",
                files={"file": (filename, csv_bytes, "text/csv")},
                headers=_auth_headers(token),
                timeout=60,
            )
            if resp.status_code == 200:
                bundle = load_or_train_bundle(cleaned, BUNDLE_PATH, METADATA_PATH)
                return True, issues, cleaned, bundle
        except Exception:
            pass

    ACTIVE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(ACTIVE_DATA_PATH, index=False)
    bundle = train_and_save_models(cleaned, BUNDLE_PATH, METADATA_PATH)
    return True, issues, cleaned, bundle


def reset_to_default_dataset(token: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    api_online, _ = check_api_health(timeout=0.8)
    if api_online:
        try:
            resp = requests.post(
                f"{API_BASE_URL}/dataset/reset",
                headers=_auth_headers(token),
                timeout=60,
            )
            if resp.status_code == 200:
                df = get_active_dataset()
                bundle = load_or_train_bundle(df, BUNDLE_PATH, METADATA_PATH)
                return df, bundle
        except Exception:
            pass

    if ACTIVE_DATA_PATH.exists():
        ACTIVE_DATA_PATH.unlink()
    df = generate_synthetic_dataset(n_samples=3600)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    bundle = train_and_save_models(df, BUNDLE_PATH, METADATA_PATH)
    return df, bundle


def get_hotspots_df(df: pd.DataFrame, eps_km: float = 1.0, min_samples: int = 15) -> pd.DataFrame:
    return detect_hotspots(df, eps_km=eps_km, min_samples=min_samples)
