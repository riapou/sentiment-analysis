import os
import pandas as pd
from datetime import datetime


def log_experiment(config, history, test_metrics, normal_metrics, hard_metrics,
                   notes="", log_dir="results", log_file="experiment_log.csv"):
    """Log experiment results to a CSV file."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "vocab_size": config.get("VOCAB_SIZE"),
        "seq_length": config.get("SEQ_LENGTH"),
        "embed_dim": config.get("EMBED_DIM"),
        "lstm_units": config.get("LSTM_UNITS"),
        "batch_size": config.get("BATCH_SIZE"),
        "epochs": config.get("EPOCHS"),
        "dropout": config.get("DROPOUT"),
        "learning_rate": config.get("LEARNING_RATE"),
        "final_train_acc": history.history["accuracy"][-1],
        "final_val_acc": history.history["val_accuracy"][-1],
        "best_val_loss": min(history.history["val_loss"]),
        "test_acc": test_metrics.get("accuracy"),
        "test_loss": test_metrics.get("loss"),
        "normal_acc": normal_metrics.get("accuracy"),
        "normal_loss": normal_metrics.get("loss"),
        "hard_acc": hard_metrics.get("accuracy"),
        "hard_loss": hard_metrics.get("loss"),
        "notes": notes,
    }

    df_row = pd.DataFrame([row])
    if os.path.exists(log_path):
        df_row.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df_row.to_csv(log_path, mode="w", header=True, index=False)

    print("Experiment logged.")
    return row
