# Production MLOps Data & Concept Drift Monitoring Pipeline

An automated MLOps observability and model governance pipeline built with **Python**, **SciPy**, **Scikit-Learn**, **Pandas**, and **Matplotlib** that audits weekly production inference batches against training baselines using **Population Stability Index (PSI)**, **two-sample Kolmogorov-Smirnov (KS) tests**, and **ROC-AUC / Brier Score** calibration decay to trigger automated retraining alerts.

## MLOps Observability & Governance Architecture
```mermaid
flowchart LR
    A["Reference Training Baseline<br/>Feature Quantiles & ROC-AUC"] --> B["Production Batch Auditor<br/>Weekly Inference Telemetry"]
    B --> C["Covariate Drift Engine<br/>Feature PSI & 2-Sample KS-Test"]
    B --> D["Concept & Calibration Monitor<br/>ROC-AUC & Brier Score Decay"]
    C --> E["Governance Policy Engine<br/>HEALTHY • WARNING • RETRAIN"]
    D --> E
```

## Production Drift & Calibration Governance Report
<img width="570" height="221" alt="image" src="https://github.com/user-attachments/assets/f21c8e9d-93a2-4395-bec5-a12f4c98ab0e" />


## Project Structure
* `src/drift_monitor.py` — Trains a baseline `GradientBoostingClassifier`, simulates 12 weekly production batches undergoing progressive covariate shift and concept drift, computes feature-level PSI and Kolmogorov-Smirnov $p$-values alongside ROC-AUC and Brier calibration loss, enforces automated retraining thresholds, and exports `mlops_drift_monitoring_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Quantile-Anchored PSI Governance:** Evaluates distribution shifts per feature against standard risk-modeling thresholds (`PSI >= 0.10` warning, `PSI >= 0.25` critical drift) paired with non-parametric two-sample Kolmogorov-Smirnov hypothesis tests ($p < 0.01$).
* **Concept Drift vs. Covariate Shift Separation:** Tracks discrimination decay (`ROC-AUC`) and probability calibration error (`Brier Score`) independently from input feature shifts to pinpoint changes in the underlying target relationship $P(Y \mid X)$.
* **Automated Retraining Policy Triggers:** Converts multi-metric statistical telemetry into actionable production lifecycle states (`HEALTHY`, `WARNING`, `RETRAIN TRIGGERED`).

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/mlops-model-drift-monitoring-pipeline.git](https://github.com/oscarmm532-hub/mlops-model-drift-monitoring-pipeline.git)
cd mlops-model-drift-monitoring-pipeline
pip install -r requirements.txt
python src/drift_monitor.py
```
