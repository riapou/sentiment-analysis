import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
import numpy as np


MODEL_NAME = "HooshvareLab/bert-fa-base-uncased"
NUM_CLASSES = 3
MAX_LENGTH = 128


def load_tokenizer():
    """Load the Persian BERT tokenizer."""
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def encode_texts(tokenizer, texts, max_length=MAX_LENGTH):
    """Encode a list of texts into transformer input tensors."""
    encodings = tokenizer(
        list(texts),
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
    }


class SentimentDataset(Dataset):
    """PyTorch Dataset for tokenized transformer inputs."""

    def __init__(self, encodings, labels):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


class BERTSentimentModel(nn.Module):
    """BERT-based sentiment classification model."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(self.bert.config.hidden_size, 128)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = output.pooler_output  # (batch, hidden_size)
        x = self.dropout1(pooled)
        x = self.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


def build_transformer_model(config=None):
    """Build a BERT-based sentiment classification model.

    Returns (model, optimizer) — the caller decides device placement.
    """
    if config is None:
        config = {}

    num_classes = config.get("NUM_CLASSES", NUM_CLASSES)
    learning_rate = config.get("LEARNING_RATE", 2e-5)

    model = BERTSentimentModel(num_classes=num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    return model, optimizer


def train_model(model, optimizer, train_enc, y_train, val_enc, y_val,
                batch_size=16, epochs=5, patience_stop=3, patience_lr=1):
    """Train with early stopping and reduce-LR-on-plateau (manual loop)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_dataset = SentimentDataset(train_enc, y_train)
    val_dataset = SentimentDataset(val_enc, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_state = None

    original_lr = optimizer.param_groups[0]["lr"]

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        total_loss, total_correct, total_samples = 0, 0, 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += labels.size(0)

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        # --- Validate ---
        model.eval()
        val_loss_sum, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                logits = model(input_ids, attention_mask)
                loss = loss_fn(logits, labels)

                val_loss_sum += loss.item() * labels.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch + 1}/{epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        # --- Early stopping / LR scheduling ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1

        # Reduce LR on plateau
        if epochs_no_improve == patience_lr + 1:
            new_lr = original_lr * 0.5
            for pg in optimizer.param_groups:
                pg["lr"] = new_lr
            original_lr = new_lr
            print(f"  → Reducing LR to {new_lr:.2e}")

        if epochs_no_improve >= patience_stop:
            print("Early stopping triggered.")
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    return history


def get_train_history(history):
    """Convert history dict to an object with .history attribute for log_experiment compatibility."""
    class _H:
        pass
    h = _H()
    h.history = {
        "accuracy": history["train_acc"],
        "val_accuracy": history["val_acc"],
        "val_loss": history["val_loss"],
    }
    return h
