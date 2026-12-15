# Roadside Pro — AI Road Accident Severity Prediction & Smart Traffic Analytics

A full-stack, AI-powered road safety and traffic intelligence platform built with **Python, Pandas, Scikit-learn, XGBoost, SHAP, FastAPI, Streamlit, and Plotly**.

## 8 Core Screens
1. **Command Center**: Executive KPIs, 24-hour severity profile, day × hour risk heatmap, corridor load, priority hotspot alerts, and executive JSON report download.
2. **Accident Explorer**: Multi-dimensional filtering (severity, corridor, weather, road type, lighting, speed limit, hour, alcohol), dynamic subset KPIs, breakdown charts, and CSV export.
3. **Risk Prediction**: Real-time severity prediction (`Slight`, `Serious`, `Fatal`), 0–100 Risk Score gauge, class probability distribution, local SHAP attribution, and AI safety recommendations.
4. **Interactive GIS Map**: OpenStreetMap geospatial visualization with Incident Clusters, Density Heatmap, and DBSCAN Spatial Hotspot Detection.
5. **SHAP Explainable AI**: Global TreeSHAP feature importance, top encoded risk signals, interactive SHAP dependence explorer, and per-incident local SHAP inspection.
6. **Traffic Analytics**: Monthly severity trends, speed limit vs severity, weather × road surface severe crash heatmap, and traffic density × lighting fatality rates.
7. **Model Evaluation**: Multi-model benchmark (`XGBoost`, `Random Forest`, `Logistic Regression`), confusion matrices, multi-class ROC-AUC curves, and per-class metrics.
8. **Dataset Management**: Custom CSV upload with schema validation, automatic model retraining, sample template download, data quality audit, and default dataset reset.

## Quick Start

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Launch FastAPI + Streamlit together
.\run_platform.ps1
```

Or run them separately:
```powershell
.\.venv\Scripts\uvicorn.exe backend.api:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\streamlit.exe run frontend\app.py --server.port 8501
```

## Run Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
