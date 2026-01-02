from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import auc, roc_curve


def build_report(project_root: Path) -> Path:
    reports_dir = project_root / "reports"
    preds_path = reports_dir / "predictions.csv"
    df = pd.read_csv(preds_path)

    fpr, tpr, _ = roc_curve(df["y_true"], df["y_proba"])
    roc_auc = auc(fpr, tpr)

    out_path = reports_dir / "roc_curve.png"
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return out_path
