from __future__ import annotations

from typing import List

import torch  # type: ignore[import-untyped]
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore[import-untyped]

from src.common.paths import get_artifacts_dir, resolve_path


class TicketRouter:
    def __init__(self, model_dir: str | None = None) -> None:
        if model_dir is None:
            model_dir = str(get_artifacts_dir() / "model")
        
        model_path = resolve_path(model_dir)
        self.is_ready = model_path.exists()
        self.model_dir = str(model_path)

        if self.is_ready:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self.model.eval()
        else:
            self.tokenizer = None
            self.model = None

    def predict(self, tickets: List[str]) -> List[dict]:
        if not self.is_ready:
            raise RuntimeError(
                "Model artifacts not found. Train first with: python -m src.training.train"
            )

        if self.tokenizer is None or self.model is None:
            raise RuntimeError("Model is marked ready but tokenizer/model is not initialized.")

        tokenizer = self.tokenizer
        model = self.model

        try:
            encoded = tokenizer(
                tickets,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
        except Exception as e:
            raise RuntimeError(f"Tokenization failed: {e}") from e

        try:
            with torch.no_grad():
                logits = model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)
                conf, pred_ids = torch.max(probs, dim=-1)
        except Exception as e:
            raise RuntimeError(f"Model inference failed: {e}") from e

        results = []
        for label_id, confidence in zip(pred_ids.tolist(), conf.tolist()):
            label = model.config.id2label[label_id]
            results.append({"label": label, "confidence": round(float(confidence), 4)})
        return results
