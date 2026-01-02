from __future__ import annotations

from pathlib import Path

from etl.pipeline import run_etl
from models.train import train_models
from viz.report import build_report


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    etl_out = run_etl(project_root)
    train_out, metrics, _, _ = train_models(project_root, etl_out.processed_path)
    roc_path = build_report(project_root)

    print("\n✅ Pipeline completo:")
    print(f" - Data procesada: {etl_out.processed_path}")
    print(f" - Modelo guardado: {train_out.best_model_path}")
    print(f" - Métricas: {train_out.metrics_path}")
    print(f" - Predicciones: {train_out.preds_path}")
    print(f" - ROC curve: {roc_path}")
    print(f"\nModelo elegido: {metrics['chosen_model']}")
    print(f"AUC test: {metrics['chosen_test_auc']:.6f}")


if __name__ == "__main__":
    main()
