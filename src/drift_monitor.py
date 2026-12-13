import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
  """Calcula el Population Stability Index (PSI) usando cuantiles de referencia."""
  quantiles = np.linspace(0.0, 1.0, bins + 1)
  bin_edges = np.unique(np.quantile(expected, quantiles))
  if len(bin_edges) < 3:
    return 0.0

  bin_edges[0] = -np.inf
  bin_edges[-1] = np.inf

  exp_counts, _ = np.histogram(expected, bins=bin_edges)
  act_counts, _ = np.histogram(actual, bins=bin_edges)

  exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, 1.0)
  act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, 1.0)

  psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
  return float(psi_val)


def generate_batch_data(
    n_samples: int,
    covariate_shift: float = 0.0,
    concept_shift: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
  """Genera un lote tabular con desplazamiento configurable de variables y concepto."""
  rng = np.random.default_rng(seed)

  credit_utilization = np.clip(
      rng.beta(2.2 + covariate_shift * 1.4, 3.8 - min(covariate_shift, 1.5), size=n_samples),
      0.01,
      0.99,
  )
  tx_velocity_7d = rng.lognormal(
      mean=1.4 + covariate_shift * 0.48, sigma=0.45, size=n_samples
  )
  account_tenure_months = np.clip(
      rng.normal(36.0 - covariate_shift * 7.5, 11.0, size=n_samples), 1.0, 120.0
  )
  debt_to_income = np.clip(
      rng.normal(0.32 + covariate_shift * 0.09, 0.11, size=n_samples), 0.05, 0.95
  )

  # Relación latente con el evento objetivo (afectada por concept_shift)
  logit = (
      2.6 * (credit_utilization - 0.35)
      + 0.38 * np.log1p(tx_velocity_7d)
      - 0.032 * (account_tenure_months - 30.0)
      + 2.4 * (debt_to_income - 0.30)
      + concept_shift * (1.8 * credit_utilization * debt_to_income - 0.55)
      + rng.normal(0.0, 0.45, size=n_samples)
  )
  prob = 1.0 / (1.0 + np.exp(-logit))
  target = rng.binomial(1, prob)

  return pd.DataFrame({
      "credit_utilization": credit_utilization,
      "tx_velocity_7d": tx_velocity_7d,
      "account_tenure_months": account_tenure_months,
      "debt_to_income": debt_to_income,
      "target": target,
  })


def run_mlops_drift_pipeline(n_weeks: int = 12):
  features = [
      "credit_utilization",
      "tx_velocity_7d",
      "account_tenure_months",
      "debt_to_income",
  ]

  # 1. Entrenar modelo de referencia en datos históricos estables
  ref_df = generate_batch_data(n_samples=4000, covariate_shift=0.0, concept_shift=0.0, seed=42)
  X_ref, y_ref = ref_df[features], ref_df["target"]

  model = GradientBoostingClassifier(
      n_estimators=130, learning_rate=0.06, max_depth=3, random_state=42
  )
  model.fit(X_ref, y_ref)

  baseline_probs = model.predict_proba(X_ref)[:, 1]
  baseline_auc = float(roc_auc_score(y_ref, baseline_probs))

  # 2. Auditar 12 lotes semanales en producción con deriva progresiva
  audit_records = []
  for week in range(1, n_weeks + 1):
    # Semanas 1-4: régimen estable | Semanas 5-8: covariate drift | Semanas 9-12: concept drift severo
    cov_shift = max(0.0, (week - 4) * 0.22)
    con_shift = max(0.0, (week - 8) * 0.65)

    batch_df = generate_batch_data(
        n_samples=1500,
        covariate_shift=cov_shift,
        concept_shift=con_shift,
        seed=100 + week,
    )
    X_batch, y_batch = batch_df[features], batch_df["target"]

    psi_scores = {f: compute_psi(X_ref[f].to_numpy(), X_batch[f].to_numpy()) for f in features}
    ks_pvals = {
        f: float(ks_2samp(X_ref[f].to_numpy(), X_batch[f].to_numpy()).pvalue) for f in features
    }

    mean_psi = float(np.mean(list(psi_scores.values())))
    max_psi = float(np.max(list(psi_scores.values())))
    drifted_features = sum(p < 0.01 for p in ks_pvals.values())

    probs = model.predict_proba(X_batch)[:, 1]
    batch_auc = float(roc_auc_score(y_batch, probs))
    batch_brier = float(brier_score_loss(y_batch, probs))
    auc_drop = baseline_auc - batch_auc

    if max_psi >= 0.25 or auc_drop >= 0.05:
      status = "RETRAIN TRIGGERED"
    elif max_psi >= 0.10 or auc_drop >= 0.025:
      status = "WARNING"
    else:
      status = "HEALTHY"

    audit_records.append({
        "week": week,
        "psi_utilization": psi_scores["credit_utilization"],
        "psi_velocity": psi_scores["tx_velocity_7d"],
        "psi_tenure": psi_scores["account_tenure_months"],
        "psi_dti": psi_scores["debt_to_income"],
        "mean_psi": mean_psi,
        "max_psi": max_psi,
        "ks_drifted_cols": drifted_features,
        "roc_auc": batch_auc,
        "brier_score": batch_brier,
        "governance_status": status,
    })

  audit_df = pd.DataFrame(audit_records)

  summary_cols = [
      "week",
      "mean_psi",
      "max_psi",
      "ks_drifted_cols",
      "roc_auc",
      "brier_score",
      "governance_status",
  ]
  print("=== Production MLOps Data & Concept Drift Governance Report ===")
  print(f"Reference Training Baseline ROC-AUC: {baseline_auc:.4f}\n")
  print(audit_df[summary_cols].round(4).to_string(index=False))

  # 3. Visualización doble de observabilidad MLOps
  fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=150)

  # Panel 1: PSI por variable y umbrales estándar de gobernanza (0.10 y 0.25)
  axes[0].plot(
      audit_df["week"],
      audit_df["psi_utilization"],
      marker="o",
      linewidth=2.0,
      color="#2563eb",
      label="Credit Utilization PSI",
  )
  axes[0].plot(
      audit_df["week"],
      audit_df["psi_velocity"],
      marker="s",
      linewidth=2.0,
      color="#7c3aed",
      label="Tx Velocity (7d) PSI",
  )
  axes[0].plot(
      audit_df["week"],
      audit_df["psi_tenure"],
      marker="^",
      linewidth=1.9,
      color="#0891b2",
      label="Account Tenure PSI",
  )
  axes[0].axhline(
      0.10, color="#f59e0b", linestyle="--", linewidth=1.6, label="Moderate Drift Warning (PSI = 0.10)"
  )
  axes[0].axhline(
      0.25, color="#dc2626", linestyle="--", linewidth=1.8, label="Critical Drift Threshold (PSI = 0.25)"
  )

  axes[0].set_xlabel("Production Batch Week")
  axes[0].set_ylabel("Population Stability Index (PSI)")
  axes[0].set_title(
      "1. Feature Covariate Drift Tracking (PSI Governance)",
      fontsize=10.8,
      fontweight="bold",
  )
  axes[0].grid(True, linestyle="--", alpha=0.35)
  axes[0].legend(fontsize=8.2, loc="upper left")

  # Panel 2: Degradación de ROC-AUC y Brier Score en producción
  ax2_twin = axes[1].twinx()
  l1 = axes[1].plot(
      audit_df["week"],
      audit_df["roc_auc"],
      marker="o",
      linewidth=2.3,
      color="#16a34a",
      label="Production ROC-AUC (Left)",
  )
  l2 = ax2_twin.plot(
      audit_df["week"],
      audit_df["brier_score"],
      marker="d",
      linewidth=2.2,
      linestyle="-.",
      color="#dc2626",
      label="Brier Calibration Loss (Right)",
  )
  axes[1].axvspan(8.5, 12.3, color="#dc2626", alpha=0.12, label="Automated Retrain Trigger Zone")

  axes[1].set_xlabel("Production Batch Week")
  axes[1].set_ylabel("ROC-AUC Score", color="#16a34a")
  ax2_twin.set_ylabel("Brier Score (Lower = Better)", color="#dc2626")
  axes[1].set_title(
      "2. Concept Drift & Probability Calibration Decay",
      fontsize=10.8,
      fontweight="bold",
  )
  axes[1].grid(True, linestyle="--", alpha=0.35)

  lines = l1 + l2
  labels = [l.get_label() for l in lines]
  axes[1].legend(lines, labels, fontsize=8.3, loc="center left")

  plt.tight_layout()
  plt.savefig("mlops_drift_monitoring_report.png")
  print("\nMLOps drift governance report saved as: mlops_drift_monitoring_report.png")


if __name__ == "__main__":
  run_mlops_drift_pipeline()
