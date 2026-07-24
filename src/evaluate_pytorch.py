import numpy as np
import torch
from torch.utils.data import DataLoader

from .transformer_model_pytorch import SentimentDataset


def _predict(model, encodings, batch_size, device):
    """Run inference and return numpy predictions."""
    dataset = SentimentDataset(encodings, np.zeros(len(encodings["input_ids"])))
    loader = DataLoader(dataset, batch_size=batch_size)

    model.eval()
    all_logits = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids, attention_mask)
            all_logits.append(logits.cpu().numpy())

    return np.concatenate(all_logits, axis=0)


def evaluate_model_pt(model, encodings, y, batch_size=64, label="Test"):
    """Evaluate model and return loss + accuracy."""
    device = next(model.parameters()).device
    logits = _predict(model, encodings, batch_size, device)
    preds = np.argmax(logits, axis=1)

    loss = -np.mean(np.log(logits[np.arange(len(y)), y] + 1e-10))
    acc = np.mean(preds == y)

    print(f"{label} Loss: {loss:.4f}")
    print(f"{label} Accuracy: {acc:.4f}")
    return {"loss": float(loss), "accuracy": float(acc)}


def analyze_errors_pt(model, encodings, y, texts=None, batch_size=64, max_samples=15):
    """Show misclassified samples."""
    device = next(model.parameters()).device
    logits = _predict(model, encodings, batch_size, device)
    preds = np.argmax(logits, axis=1)
    wrong_idx = np.where(preds != y)[0]

    print(f"Total wrong predictions: {len(wrong_idx)}")
    for i in wrong_idx[:max_samples]:
        if texts is not None:
            print(f"Text: {texts[i]}")
        print(f"True: {y[i]}, Pred: {preds[i]}")
        print("---")

    return wrong_idx, preds
