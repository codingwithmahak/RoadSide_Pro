"""FastAPI REST service for Road Accident Severity Prediction & Smart Traffic Analytics."""

from __future__ import annotations

import html
import io
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.auth import (
    RequireAuth,
    check_rate_limit,
    clerk_sign_in_with_password,
    clerk_sign_up_user,
    derive_frontend_api,
    fetch_clerk_user_profile,
    get_clerk_publishable_key,
    is_clerk_configured,
    verify_clerk_token,
)
from backend.backup import create_backup, list_backups, restore_latest_backup
from backend.data_generator import (
    ensure_sample_dataset,
    generate_synthetic_dataset,
    validate_dataset,
)
from backend.logger import get_logger
from backend.ml_engine import (
    detect_hotspots,
    load_or_train_bundle,
    predict_single,
    train_and_save_models,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "sample_accidents.csv"
ACTIVE_DATA_PATH = ROOT_DIR / "data" / "active_accidents.csv"
BUNDLE_PATH = ROOT_DIR / "models" / "model_bundle.joblib"
METADATA_PATH = ROOT_DIR / "models" / "metadata.json"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB

logger = get_logger("roadside_pro.api")
_STARTED_AT = time.monotonic()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_initialized()
    logger.info("Roadside Pro API initialized (%d records)", len(state.df) if state.df is not None else 0)
    yield


app = FastAPI(
    title="Roadside Pro — AI Traffic & Accident Severity API",
    version="1.0.0",
    description="Real-time road accident severity prediction, SHAP explainability, hotspot detection, and traffic analytics.",
    lifespan=lifespan,
)

_ui_origin = os.environ.get("ROADSIDE_UI_URL", "http://127.0.0.1:8501").rstrip("/")
_cors_env = os.environ.get("CORS_ORIGINS", "")
_allowed_origins = (
    [o.strip() for o in _cors_env.split(",") if o.strip()]
    if _cors_env
    else list({_ui_origin, "http://127.0.0.1:8501", "http://localhost:8501"})
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def security_and_logging_middleware(request: Request, call_next):
    req_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Request-ID"] = req_id
    if request.url.path != "/health":
        logger.info("%s %s -> %d (%.1fms) [%s]", request.method, request.url.path, response.status_code, elapsed_ms, req_id)
    return response


class PredictionInput(BaseModel):
    hour: int = Field(18, ge=0, le=23)
    day_of_week: str = "Friday"
    month: int = Field(11, ge=1, le=12)
    latitude: float = Field(30.268, ge=-90, le=90)
    longitude: float = Field(-97.734, ge=-180, le=180)
    area_type: str = "Urban"
    road_type: str = "Highway"
    junction_type: str = "Highway Ramp"
    speed_limit: int = Field(65, ge=10, le=120)
    weather: str = "Heavy Rain"
    light_condition: str = "Dark - No Streetlights"
    road_surface: str = "Standing Water"
    traffic_density: str = "High"
    visibility_km: float = Field(1.5, ge=0.05, le=25.0)
    vehicles_involved: int = Field(3, ge=1, le=20)
    driver_age_group: str = "26-40"
    alcohol_suspected: str = "No"


class StateStore:
    df: Optional[pd.DataFrame] = None
    bundle: Optional[Dict[str, Any]] = None


state = StateStore()


def _get_active_path() -> Path:
    return ACTIVE_DATA_PATH if ACTIVE_DATA_PATH.exists() else DATA_PATH


def ensure_initialized() -> None:
    if state.df is None:
        ensure_sample_dataset(DATA_PATH)
        state.df = pd.read_csv(_get_active_path())
    if state.bundle is None:
        state.bundle = load_or_train_bundle(state.df, BUNDLE_PATH, METADATA_PATH)


@app.get("/health")
def health() -> Dict[str, Any]:
    ensure_initialized()
    assert state.df is not None and state.bundle is not None
    return {
        "status": "ok",
        "uptime_seconds": round(time.monotonic() - _STARTED_AT, 1),
        "auth_enabled": is_clerk_configured(),
        "records": int(len(state.df)),
        "trained_at": state.bundle.get("trained_at"),
        "primary_model": "XGBoost",
        "xgb_accuracy": state.bundle["metrics"]["XGBoost"]["accuracy"],
        "xgb_f1_macro": state.bundle["metrics"]["XGBoost"]["f1_macro"],
        "backups_available": len(list_backups(ACTIVE_DATA_PATH.stem, ACTIVE_DATA_PATH.suffix)),
    }


@app.get("/auth/config")
def auth_config() -> Dict[str, Any]:
    pk = get_clerk_publishable_key()
    return {
        "enabled": is_clerk_configured(),
        "publishable_key": pk if is_clerk_configured() else "",
        "frontend_api": derive_frontend_api(pk) if is_clerk_configured() else "",
    }


@app.get("/auth/me")
def auth_me(request: Request) -> Dict[str, Any]:
    if not is_clerk_configured():
        return {"authenticated": False, "auth_enabled": False, "user": None}
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = auth_header.split(" ", 1)[1].strip()
    claims = verify_clerk_token(token)
    profile = fetch_clerk_user_profile(str(claims.get("sub", "")))
    return {"authenticated": True, "auth_enabled": True, "user": profile}


def _render_auth_html(mode: str = "sign-in", error: str = "", email: str = "") -> str:
    safe_mode = "sign-up" if mode == "sign-up" else "sign-in"
    safe_error = html.escape(error)
    safe_email = html.escape(email, quote=True)
    is_signup = safe_mode == "sign-up"
    title_text = "Create your account" if is_signup else "Sign in to Roadside Pro"
    btn_text = "Create account" if is_signup else "Sign in"
    alt_mode = "sign-in" if is_signup else "sign-up"
    alt_prompt = "Already have an account?" if is_signup else "Don't have an account?"
    alt_link_text = "Sign in" if is_signup else "Create account"
    err_html = (
        f'<div style="background:rgba(239,68,68,0.12);border:1px solid rgba(239,68,68,0.4);'
        f'color:#FCA5A5;padding:10px 12px;border-radius:6px;font-size:0.83rem;margin-bottom:14px;">{safe_error}</div>'
        if safe_error else ""
    )
    name_field = (
        '<div style="margin-bottom:14px;">'
        '<label style="display:block;font-size:0.8rem;color:#94A3B8;margin-bottom:6px;">Full name</label>'
        '<input name="full_name" type="text" required placeholder="Alex Rivera" '
        'style="width:100%;box-sizing:border-box;padding:10px 12px;background:#161E2E;color:#F1F5F9;'
        'border:1px solid #232D42;border-radius:6px;font-size:0.875rem;" />'
        '</div>'
        if is_signup else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title_text} | Roadside Pro</title>
  <style>
    body {{
      margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
      padding: 16px; background: #0B0F17; color: #F1F5F9; font-family: Inter, system-ui, sans-serif;
    }}
    .card {{
      width: 100%; max-width: 400px; background: #121826; border: 1px solid #232D42;
      border-radius: 10px; padding: 28px 26px;
    }}
    h1 {{ margin: 0 0 6px 0; font-size: 1.25rem; font-weight: 600; }}
    .sub {{ margin: 0 0 20px 0; font-size: 0.85rem; color: #94A3B8; }}
    label {{ display: block; font-size: 0.8rem; color: #94A3B8; margin-bottom: 6px; }}
    input {{
      width: 100%; box-sizing: border-box; padding: 10px 12px; background: #161E2E; color: #F1F5F9;
      border: 1px solid #232D42; border-radius: 6px; font-size: 0.875rem; margin-bottom: 14px;
    }}
    input:focus {{ outline: 2px solid #3B82F6; border-color: #3B82F6; }}
    button {{
      width: 100%; min-height: 42px; background: #2563EB; color: #FFFFFF; border: 1px solid #3B82F6;
      border-radius: 6px; font-size: 0.875rem; font-weight: 500; cursor: pointer;
    }}
    button:hover {{ background: #1D4ED8; }}
    .alt {{ text-align: center; margin-top: 16px; font-size: 0.82rem; color: #94A3B8; }}
    .alt a {{ color: #3B82F6; text-decoration: none; font-weight: 500; }}
    .foot {{ text-align: center; margin-top: 14px; font-size: 0.74rem; color: #64748B; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>{title_text}</h1>
    <p class="sub">Traffic Analytics &amp; Severity AI</p>
    {err_html}
    <form method="post" action="/auth/submit">
      <input type="hidden" name="mode" value="{safe_mode}" />
      {name_field}
      <label>Email address</label>
      <input name="email" type="email" required value="{safe_email}" placeholder="you@example.com" />
      <label>Password</label>
      <input name="password" type="password" required minlength="8" placeholder="Minimum 8 characters" />
      <button type="submit">{btn_text}</button>
    </form>
    <div class="alt">{alt_prompt} <a href="/auth/login?mode={alt_mode}">{alt_link_text}</a></div>
    <div class="foot">Authenticated via Clerk Backend API</div>
  </div>
</body>
</html>"""


@app.get("/auth/login", response_class=HTMLResponse)
def auth_login_page(mode: str = Query("sign-in")) -> HTMLResponse:
    ui_url = os.environ.get("ROADSIDE_UI_URL", "http://127.0.0.1:8501").rstrip("/")
    if not is_clerk_configured():
        return HTMLResponse(
            f'<html><body style="background:#0B0F17;color:#F1F5F9;font-family:Inter,sans-serif;padding:40px;">'
            f'<h2>Clerk keys not configured</h2><a href="{ui_url}" style="color:#3B82F6;">Return to Roadside Pro</a></body></html>'
        )
    return HTMLResponse(_render_auth_html(mode=mode))


@app.post("/auth/submit", response_model=None)
def auth_submit(
    request: Request,
    mode: str = Form("sign-in"),
    email: str = Form(...),
    password: str = Form(...),
    full_name: str = Form(""),
):
    client_ip = request.client.host if request.client else "unknown"
    if not check_rate_limit(f"auth:{client_ip}", max_requests=12, window_seconds=60):
        return HTMLResponse(
            _render_auth_html(mode=mode, error="Too many authentication attempts. Please wait 60 seconds.", email=email),
            status_code=429,
        )

    ui_url = os.environ.get("ROADSIDE_UI_URL", "http://127.0.0.1:8501").rstrip("/")
    if mode == "sign-up":
        ok, msg, token = clerk_sign_up_user(full_name, email, password)
    else:
        ok, msg, token = clerk_sign_in_with_password(email, password)

    if not ok or not token:
        logger.warning("Failed %s attempt from %s", mode, client_ip)
        return HTMLResponse(_render_auth_html(mode=mode, error=msg, email=email), status_code=400)

    logger.info("Successful %s from %s", mode, client_ip)
    return RedirectResponse(url=f"{ui_url}/?clerk_token={token}", status_code=303)


@app.get("/auth/logout")
def auth_logout_page() -> RedirectResponse:
    ui_url = os.environ.get("ROADSIDE_UI_URL", "http://127.0.0.1:8501").rstrip("/")
    return RedirectResponse(url=f"{ui_url}/?logged_out=1", status_code=303)


@app.post("/predict", dependencies=[RequireAuth])
def predict(payload: PredictionInput) -> Dict[str, Any]:
    ensure_initialized()
    assert state.bundle is not None
    res = predict_single(state.bundle, payload.model_dump())
    return {
        "predicted_severity": res.predicted_severity,
        "probabilities": res.probabilities,
        "risk_score": res.risk_score,
        "risk_tier": res.risk_tier,
        "shap_contributions": res.shap_contributions,
        "recommendations": res.recommendations,
    }


@app.get("/analytics/summary", dependencies=[RequireAuth])
def analytics_summary() -> Dict[str, Any]:
    ensure_initialized()
    assert state.df is not None
    df = state.df
    sev_counts = df["severity"].value_counts().to_dict()
    total = len(df)
    fatal_pct = round(100.0 * sev_counts.get("Fatal", 0) / max(total, 1), 2)
    serious_pct = round(100.0 * sev_counts.get("Serious", 0) / max(total, 1), 2)
    hourly = df.groupby("hour").size().reindex(range(24), fill_value=0).to_dict()
    corridors = (
        df.groupby("corridor")
        .agg(
            incidents=("accident_id", "count"),
            fatal=("severity", lambda s: int((s == "Fatal").sum())),
            avg_speed=("speed_limit", "mean"),
        )
        .reset_index()
        .sort_values("incidents", ascending=False)
        .to_dict(orient="records")
    )
    return {
        "total_incidents": int(total),
        "severity_counts": {k: int(v) for k, v in sev_counts.items()},
        "fatal_rate_pct": fatal_pct,
        "serious_rate_pct": serious_pct,
        "avg_casualties": round(float(df["casualties"].mean()), 2) if "casualties" in df.columns else 0.0,
        "hourly_counts": {int(k): int(v) for k, v in hourly.items()},
        "corridors": corridors,
    }


@app.get("/hotspots", dependencies=[RequireAuth])
def hotspots(
    eps_km: float = Query(1.0, ge=0.2, le=10.0),
    min_samples: int = Query(15, ge=5, le=200),
) -> Dict[str, Any]:
    ensure_initialized()
    assert state.df is not None
    hs_df = detect_hotspots(state.df, eps_km=eps_km, min_samples=min_samples)
    return {
        "count": int(len(hs_df)),
        "eps_km": eps_km,
        "min_samples": min_samples,
        "hotspots": hs_df.to_dict(orient="records"),
    }


@app.get("/models/metrics", dependencies=[RequireAuth])
def model_metrics() -> Dict[str, Any]:
    ensure_initialized()
    assert state.bundle is not None
    return {
        "trained_at": state.bundle.get("trained_at"),
        "n_train": state.bundle.get("n_train"),
        "n_test": state.bundle.get("n_test"),
        "classes": state.bundle.get("class_names"),
        "metrics": state.bundle.get("metrics"),
    }


@app.get("/explain/global", dependencies=[RequireAuth])
def explain_global() -> Dict[str, Any]:
    ensure_initialized()
    assert state.bundle is not None
    return {
        "global_shap_features": state.bundle.get("global_shap_features", []),
        "top_encoded_shap": state.bundle.get("top_encoded_shap", []),
    }


@app.post("/dataset/upload", dependencies=[RequireAuth])
async def upload_dataset(file: UploadFile = File(...), retrain: bool = Query(True)) -> Dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV file exceeds maximum allowed size of 25 MB.")
    try:
        raw_df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    ok, issues, cleaned_df = validate_dataset(raw_df)
    if not ok:
        raise HTTPException(status_code=422, detail={"message": "Schema validation failed", "issues": issues})

    create_backup(ACTIVE_DATA_PATH)
    create_backup(BUNDLE_PATH)

    ACTIVE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = ACTIVE_DATA_PATH.with_suffix(".csv.tmp")
    cleaned_df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, ACTIVE_DATA_PATH)
    state.df = cleaned_df

    if retrain:
        state.bundle = train_and_save_models(cleaned_df, BUNDLE_PATH, METADATA_PATH)

    return {
        "status": "uploaded",
        "rows": int(len(cleaned_df)),
        "warnings": issues,
        "retrained": retrain,
        "xgb_accuracy": state.bundle["metrics"]["XGBoost"]["accuracy"] if state.bundle else None,
    }


@app.post("/dataset/reset", dependencies=[RequireAuth])
def reset_dataset() -> Dict[str, Any]:
    create_backup(ACTIVE_DATA_PATH)
    create_backup(BUNDLE_PATH)
    if ACTIVE_DATA_PATH.exists():
        ACTIVE_DATA_PATH.unlink()
    df = generate_synthetic_dataset(n_samples=3600)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    state.df = df
    state.bundle = train_and_save_models(df, BUNDLE_PATH, METADATA_PATH)
    return {
        "status": "reset",
        "rows": int(len(df)),
        "xgb_accuracy": state.bundle["metrics"]["XGBoost"]["accuracy"],
    }


@app.post("/dataset/rollback", dependencies=[RequireAuth])
def rollback_dataset() -> Dict[str, Any]:
    restored_data = restore_latest_backup(ACTIVE_DATA_PATH)
    restored_bundle = restore_latest_backup(BUNDLE_PATH)
    if not restored_data and not restored_bundle:
        raise HTTPException(status_code=404, detail="No backup snapshots available to restore.")
    state.df = pd.read_csv(_get_active_path())
    state.bundle = load_or_train_bundle(state.df, BUNDLE_PATH, METADATA_PATH)
    return {
        "status": "rolled_back",
        "rows": int(len(state.df)),
        "restored_data": restored_data,
        "restored_bundle": restored_bundle,
    }


@app.post("/retrain", dependencies=[RequireAuth])
def retrain() -> Dict[str, Any]:
    ensure_initialized()
    assert state.df is not None
    state.bundle = train_and_save_models(state.df, BUNDLE_PATH, METADATA_PATH)
    return {
        "status": "retrained",
        "trained_at": state.bundle.get("trained_at"),
        "metrics": {
            k: {
                "accuracy": v["accuracy"],
                "f1_macro": v["f1_macro"],
                "roc_auc_ovr": v["roc_auc_ovr"],
            }
            for k, v in state.bundle["metrics"].items()
        },
    }


@app.get("/report/download", dependencies=[RequireAuth])
def download_report(severity: Optional[str] = Query(None)) -> StreamingResponse:
    ensure_initialized()
    assert state.df is not None
    df = state.df
    if severity and severity != "All":
        df = df[df["severity"] == severity]
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    filename = f"roadside_pro_report_{severity.lower() if severity else 'all'}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )
