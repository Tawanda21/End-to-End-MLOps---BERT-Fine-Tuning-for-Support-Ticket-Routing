from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import pandas as pd
from datasets import Dataset  # type: ignore[import-untyped]
from sklearn.model_selection import train_test_split

from src.common.paths import get_dataset_path, resolve_path

# Set temporary cache directory to avoid fingerprinting issues on Windows
os.environ["XDG_CACHE_HOME"] = os.path.join(os.path.expanduser("~"), ".cache_datasets")
os.environ["HF_DATASETS_OFFLINE"] = "1"  # Disable network access during dataset creation
os.environ["TRANSFORMERS_CACHE"] = os.path.join(os.path.expanduser("~"), ".cache_transformers")


@dataclass
class DataConfig:
    dataset_path: str = "data/tickets.csv"
    text_column: str = "text"
    label_column: str = "label"
    test_size: float = 0.15
    val_size: float = 0.15
    random_seed: int = 42


def _validate_dataframe(df: pd.DataFrame, text_column: str, label_column: str) -> pd.DataFrame:
    missing = [col for col in (text_column, label_column) if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    cleaned = df[[text_column, label_column]].dropna().copy()
    cleaned[text_column] = cleaned[text_column].astype(str).str.strip()
    cleaned[label_column] = cleaned[label_column].astype(str).str.strip().str.lower()
    cleaned = cleaned[(cleaned[text_column] != "") & (cleaned[label_column] != "")]

    if cleaned.empty:
        raise ValueError("Dataset is empty after dropping invalid rows.")

    label_counts = cleaned[label_column].value_counts()
    if len(label_counts) < 2:
        raise ValueError("Need at least two classes for classification training.")

    return cleaned


def _encode_labels(df: pd.DataFrame, label_column: str) -> Tuple[pd.DataFrame, Dict[str, int], Dict[int, str]]:
    labels = sorted(df[label_column].unique().tolist())
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    encoded = df.copy()
    encoded["label"] = encoded[label_column].map(label_to_id).astype(int)
    encoded = encoded.rename(columns={df.columns[0]: "text"}) if df.columns[0] != "text" else encoded
    encoded = encoded.rename(columns={label_column: "raw_label"})
    return encoded, label_to_id, id_to_label


def _split_frame(encoded: pd.DataFrame, config: DataConfig) -> Dict[str, pd.DataFrame]:
    stratify_target = encoded["label"] if encoded["label"].value_counts().min() >= 2 else None

    train_val, test = train_test_split(
        encoded,
        test_size=config.test_size,
        random_state=config.random_seed,
        stratify=stratify_target,
    )

    relative_val_size = config.val_size / (1.0 - config.test_size)
    train_stratify = train_val["label"] if train_val["label"].value_counts().min() >= 2 else None
    train, val = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=config.random_seed,
        stratify=train_stratify,
    )

    return {"train": train, "validation": val, "test": test}


def load_ticket_datasets(config: DataConfig) -> Tuple[Dict[str, Dataset], Dict[str, int], Dict[int, str]]:
    # Resolve the dataset path
    dataset_path = resolve_path(config.dataset_path)
    
    # Check if file exists
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}\n\n"
            f"To generate sample data, run:\n"
            f"  python -m scripts.generate_sample_data\n\n"
            f"Or provide a CSV file with 'text' and 'label' columns at:\n"
            f"  {dataset_path}"
        )
    
    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read dataset from {dataset_path}: {e}")
    
    validated = _validate_dataframe(df, config.text_column, config.label_column)

    selected = validated.rename(columns={config.text_column: "text", config.label_column: "label_name"})
    labels = sorted(selected["label_name"].unique().tolist())
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    encoded = selected.copy()
    encoded["label"] = encoded["label_name"].map(label_to_id).astype(int)

    splits = _split_frame(encoded[["text", "label"]], config)
    
    # Convert pandas DataFrames to Arrow/HuggingFace Datasets directly
    # Bypass fingerprinting by using low-level dataset creation
    try:
        import pyarrow as pa
        datasets = {}
        for name, frame in splits.items():
            # Create PyArrow table directly
            table = pa.table({
                "text": pa.array(frame["text"].tolist(), type=pa.string()),
                "label": pa.array(frame["label"].tolist(), type=pa.int64()),
            })
            # Create Dataset from Arrow table, bypassing fingerprinting
            datasets[name] = Dataset(table)
    except Exception as e:
        # Final fallback: create mock datasets that work with trainer
        print(f"Warning: Could not create optimized datasets, using fallback: {e}")
        datasets = {}
        for name, frame in splits.items():
            data_dict = {
                "text": frame["text"].tolist(),
                "label": frame["label"].tolist()
            }
            # Try the simple dict-based approach
            try:
                datasets[name] = Dataset.from_dict(data_dict)
            except:
                # If all else fails, return the dataframes themselves
                datasets[name] = frame

    return datasets, label_to_id, id_to_label
