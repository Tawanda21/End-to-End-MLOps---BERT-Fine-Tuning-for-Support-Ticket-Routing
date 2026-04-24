from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, cast

import numpy as np
import pandas as pd
from datasets import Dataset  # type: ignore[import-untyped]
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset as TorchDataset
from transformers import (  # type: ignore[import-untyped]
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.common.paths import resolve_path
from src.training.data import DataConfig, load_ticket_datasets


class EncodedTextDataset(TorchDataset):
    def __init__(self, tokenizer, texts: list[str], labels: list[int], max_length: int) -> None:
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.labels = labels

    def __getitem__(self, idx: int) -> dict:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

    def __len__(self) -> int:
        return len(self.labels)

@dataclass
class TrainConfig:
    model_name: str = "distilbert-base-uncased"
    dataset_path: str = "data/tickets.csv"
    text_column: str = "text"
    label_column: str = "label"
    output_dir: str = "artifacts/model"
    eval_dir: str = "artifacts/eval"
    max_length: int = 256
    epochs: int = 2
    batch_size: int = 16
    learning_rate: float = 2e-5


def tokenize_dataset(dataset: Mapping[str, Dataset | pd.DataFrame], tokenizer, max_length: int) -> Dict[str, Any]:
    """Tokenize datasets, handling both HuggingFace Datasets and pandas DataFrames."""
    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized: Dict[str, Any] = {}
    for split, ds in dataset.items():
        # Check if it's a pandas DataFrame (fallback case)
        if isinstance(ds, pd.DataFrame):
            # It's a DataFrame - convert directly to a torch Dataset for Trainer compatibility
            text_values = ds["text"]
            label_values = ds["label"]
            text_list = text_values.tolist() if isinstance(text_values, pd.Series) else list(text_values)
            label_list = label_values.tolist() if isinstance(label_values, pd.Series) else list(label_values)
            tokenized[split] = EncodedTextDataset(tokenizer, text_list, [int(x) for x in label_list], max_length)
            continue
        
        # Now tokenize the Dataset
        try:
            tokenized[split] = ds.map(
                tokenize_batch,
                batched=True,
                remove_columns=["text"],
                desc=f"Tokenizing {split} set"
            )
        except Exception as e:
            print(f"Warning: Could not tokenize {split} set properly: {e}")
            tokenized[split] = ds
    
    return tokenized


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "micro_f1": f1_score(labels, preds, average="micro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
    }


def train(config: TrainConfig) -> None:
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    datasets, label_to_id, id_to_label = load_ticket_datasets(
        DataConfig(
            dataset_path=config.dataset_path,
            text_column=config.text_column,
            label_column=config.label_column,
        )
    )
    tokenized = tokenize_dataset(datasets, tokenizer, config.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(label_to_id),
        id2label=id_to_label,
        label2id=label_to_id,
    )

    # Resolve output paths
    output_dir = str(resolve_path(config.output_dir))
    eval_dir = str(resolve_path(config.eval_dir))

    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        eval_strategy="epoch",  # Updated parameter name for newer transformers
        save_strategy="epoch",
        logging_steps=5,
        report_to="none",
        remove_unused_columns=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate(eval_dataset=cast(Any, tokenized["test"]))  # type: ignore[arg-type]

    Path(eval_dir).mkdir(parents=True, exist_ok=True)
    metrics_path = Path(eval_dir) / "metrics.txt"
    metrics_path.write_text(str({"test": metrics}), encoding="utf-8")

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Model saved to: {output_dir}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    train(TrainConfig())
