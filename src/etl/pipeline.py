from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_URL = (
    "https://raw.githubusercontent.com/lmencisoe/CDA/main/taller%204/DataSet_Entrenamiento_v1.json"
)


@dataclass(frozen=True)
class ETLOutput:
    processed_path: Path


def run_etl(project_root: Path) -> ETLOutput:
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "telco_train.json"
    if not raw_path.exists():
        df = pd.read_json(TRAIN_URL)
        df.to_json(raw_path, orient="records")
    else:
        df = pd.read_json(raw_path)

    df = _clean_total_charges(df)
    df = _build_target(df)

    processed_path = processed_dir / "telco_train.parquet"
    df.to_parquet(processed_path, index=False)

    return ETLOutput(processed_path=processed_path)


def _clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = df["TotalCharges"].replace("", 0).astype(float)
    return df


def _build_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Churn" in df.columns:
        df["target"] = np.where(df["Churn"] != "Yes", 1, 0).astype(int)
    return df
