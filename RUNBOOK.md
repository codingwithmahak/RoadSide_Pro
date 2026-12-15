# Roadside Pro — Operations, Backup & Rollback Runbook

## 1. Environment Configuration
Copy `.env.example` to `.env` and populate:
- `CLERK_PUBLISHABLE_KEY` (`pk_test_...` or `pk_live_...`)
- `CLERK_SECRET_KEY` (`sk_test_...` or `sk_live_...`)
- `ROADSIDE_API_URL` (default `http://127.0.0.1:8000`)
- `ROADSIDE_UI_URL` (default `http://127.0.0.1:8501`)
- `CORS_ORIGINS` (comma-separated allowed origins in production)

## 2. Health Check & Monitoring
- **Liveness / Readiness**: `GET /health` returns uptime, auth status, record count, active model accuracy/F1, and available backup count.
- **Logs**: Structured rotating logs are written to `logs/roadside_pro.log` (5 MB max × 3 backups) with request ID and latency (`ms`).

## 3. Backups & Rollback Procedure
- Before every dataset upload (`POST /dataset/upload`) or reset (`POST /dataset/reset`), timestamped backups of `active_accidents.csv` and `model_bundle.joblib` are saved to `backups/` (last 5 retained).
- **Automated API Rollback**: Send `POST /dataset/rollback` (with valid Clerk Bearer JWT) to restore the latest dataset and model snapshot.
- **Manual Rollback**: Copy the desired snapshot from `backups/` to `data/active_accidents.csv` and `models/model_bundle.joblib`, then restart the API service.

## 4. Known Beta Limitations
- Single-node in-memory state (`StateStore`) and in-memory rate-limit buckets (`check_rate_limit`); multi-worker deployments should share state via Redis/Postgres.
- Spatial hotspot detection uses in-memory DBSCAN on up to active dataset size; datasets > 100k rows should be downsampled or pre-indexed.
