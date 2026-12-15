"""Comprehensive unit, integration, security, boundary, backup, and performance tests for Roadside Pro."""

from __future__ import annotations

import base64
import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.api import MAX_UPLOAD_BYTES, app
from backend.auth import check_rate_limit, derive_frontend_api, is_clerk_configured
from backend.backup import create_backup, list_backups, restore_latest_backup
from backend.data_generator import SEVERITY_CLASSES, generate_synthetic_dataset, validate_dataset
from backend.ml_engine import compute_risk_score, detect_hotspots, predict_single, train_and_save_models


def test_synthetic_data_and_negative_validation() -> None:
    df = generate_synthetic_dataset(n_samples=300, seed=7)
    assert len(df) == 300
    assert set(df["severity"].unique()).issubset(set(SEVERITY_CLASSES))

    ok, issues, cleaned = validate_dataset(df)
    assert ok is True
    assert len(cleaned) == 300

    # Negative: missing required columns
    ok_missing, issues_missing, _ = validate_dataset(df.drop(columns=["speed_limit"]))
    assert ok_missing is False
    assert any("Missing required columns" in m for m in issues_missing)

    # Negative: too few rows (< 50)
    ok_small, issues_small, _ = validate_dataset(df.head(20))
    assert ok_small is False
    assert any("at least 50 rows" in m for m in issues_small)

    # Negative: invalid target values
    bad_target = df.copy()
    bad_target.loc[0, "severity"] = "UnknownClass"
    ok_bad, _, _ = validate_dataset(bad_target)
    assert ok_bad is False


def test_risk_score_boundaries() -> None:
    low_score, low_tier = compute_risk_score({"Slight": 1.0, "Serious": 0.0, "Fatal": 0.0})
    assert 0.0 <= low_score <= 29.9 and low_tier == "Low"

    crit_score, crit_tier = compute_risk_score({"Slight": 0.0, "Serious": 0.0, "Fatal": 1.0})
    assert crit_score == 100.0 and crit_tier == "Critical"


def test_ml_training_shap_hotspots_and_latency(tmp_path: Path) -> None:
    df = generate_synthetic_dataset(n_samples=400, seed=11)
    bundle_path = tmp_path / "bundle.joblib"
    meta_path = tmp_path / "meta.json"
    bundle = train_and_save_models(df, bundle_path, meta_path, seed=11)

    assert bundle_path.exists()
    assert meta_path.exists()
    assert "XGBoost" in bundle["metrics"]
    assert bundle["metrics"]["XGBoost"]["accuracy"] > 0.50
    assert len(bundle["global_shap_features"]) > 5

    sample_payload = {
        "hour": 22,
        "day_of_week": "Saturday",
        "month": 11,
        "latitude": 30.268,
        "longitude": -97.734,
        "area_type": "Urban",
        "road_type": "Highway",
        "junction_type": "Highway Ramp",
        "speed_limit": 65,
        "weather": "Heavy Rain",
        "light_condition": "Dark - No Streetlights",
        "road_surface": "Standing Water",
        "traffic_density": "High",
        "visibility_km": 1.2,
        "vehicles_involved": 3,
        "driver_age_group": "26-40",
        "alcohol_suspected": "Yes",
    }
    # Warmup (builds cached TreeExplainer)
    pred = predict_single(bundle, sample_payload)
    assert pred.predicted_severity in SEVERITY_CLASSES
    assert 0.0 <= pred.risk_score <= 100.0
    assert len(pred.shap_contributions) >= 10

    # Performance: cached inference should be fast (< 150ms)
    t0 = time.perf_counter()
    predict_single(bundle, sample_payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 150.0, f"Cached predict_single took {elapsed_ms:.1f}ms"

    hs = detect_hotspots(df, eps_km=1.5, min_samples=8)
    assert len(hs) >= 1


def test_fastapi_endpoints_and_security_headers(monkeypatch) -> None:
    monkeypatch.setattr("backend.api.is_clerk_configured", lambda: False)
    monkeypatch.setattr("backend.auth.is_clerk_configured", lambda: False)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.headers.get("X-Content-Type-Options") == "nosniff"
        assert r_health.headers.get("X-Frame-Options") == "SAMEORIGIN"
        assert "X-Request-ID" in r_health.headers

        r_pred = client.post(
            "/predict",
            json={
                "hour": 18,
                "day_of_week": "Friday",
                "month": 10,
                "latitude": 30.268,
                "longitude": -97.734,
                "area_type": "Urban",
                "road_type": "Highway",
                "junction_type": "Highway Ramp",
                "speed_limit": 65,
                "weather": "Rain",
                "light_condition": "Dark - Streetlights",
                "road_surface": "Wet",
                "traffic_density": "High",
                "visibility_km": 3.5,
                "vehicles_involved": 2,
                "driver_age_group": "26-40",
                "alcohol_suspected": "No",
            },
        )
        assert r_pred.status_code == 200
        assert r_pred.json()["predicted_severity"] in SEVERITY_CLASSES

        assert client.get("/analytics/summary").status_code == 200
        assert client.get("/hotspots").status_code == 200
        assert client.get("/models/metrics").status_code == 200
        assert client.get("/explain/global").status_code == 200
        assert client.get("/report/download").status_code == 200

        # Negative upload tests: non-CSV and oversized CSV
        r_bad_ext = client.post("/dataset/upload", files={"file": ("bad.txt", b"hello", "text/plain")})
        assert r_bad_ext.status_code == 400

        oversized = b"a" * (MAX_UPLOAD_BYTES + 10)
        r_huge = client.post("/dataset/upload", files={"file": ("huge.csv", oversized, "text/csv")})
        assert r_huge.status_code == 413


def test_clerk_auth_enforcement_xss_and_rate_limit(monkeypatch) -> None:
    sample_host = "steady-fox-12.clerk.accounts.dev$"
    pk = "pk_test_" + base64.b64encode(sample_host.encode()).decode()
    assert derive_frontend_api(pk) == "steady-fox-12.clerk.accounts.dev"
    assert derive_frontend_api("invalid_key") == ""

    monkeypatch.setenv("CLERK_PUBLISHABLE_KEY", pk)
    monkeypatch.setenv("CLERK_SECRET_KEY", "sk_test_dummy_secret_for_unit_test")
    assert is_clerk_configured() is True

    with TestClient(app) as client:
        # Protected route must reject unauthenticated requests with 401
        r_unauth = client.post("/predict", json={"hour": 12})
        assert r_unauth.status_code == 401

        # XSS escaping check on /auth/submit error rendering
        xss_email = '"><script>alert(1)</script>@example.com'
        r_xss = client.post(
            "/auth/submit",
            data={"mode": "sign-in", "email": xss_email, "password": "wrongpassword123"},
        )
        assert r_xss.status_code in (400, 429)
        assert "<script>alert(1)</script>" not in r_xss.text

    # Rate limiter unit verification
    rl_key = "test_ip_bucket_unique"
    for _ in range(5):
        assert check_rate_limit(rl_key, max_requests=5, window_seconds=60) is True
    assert check_rate_limit(rl_key, max_requests=5, window_seconds=60) is False


def test_backup_and_rollback_integrity(tmp_path: Path, monkeypatch) -> None:
    import backend.backup as backup_mod

    monkeypatch.setattr(backup_mod, "BACKUP_DIR", tmp_path / "backups")
    target = tmp_path / "active_accidents.csv"
    target.write_text("col1\noriginal_row\n", encoding="utf-8")

    b1 = create_backup(target, keep_last=2)
    assert b1 is not None and b1.exists()

    # Overwrite target with bad data, then rollback
    target.write_text("col1\ncorrupted_row\n", encoding="utf-8")
    assert restore_latest_backup(target) is True
    assert "original_row" in target.read_text(encoding="utf-8")
    assert len(list_backups(target.stem, target.suffix)) == 1
