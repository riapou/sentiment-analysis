import numpy as np
import tensorflow as tf


def evaluate_model(model, X, y, batch_size=64, label="Test"):
    """Evaluate model and return loss + accuracy."""
    dataset = tf.data.Dataset.from_tensor_slices((X, y)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    loss, acc = model.evaluate(dataset, verbose=0)
    print(f"{label} Loss: {loss:.4f}")
    print(f"{label} Accuracy: {acc:.4f}")
    return {"loss": loss, "accuracy": acc}

def analyze_errors(model, X, y, batch_size=64, max_samples=15):
    """Show misclassified samples."""
    dataset = tf.data.Dataset.from_tensor_slices((X, y)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    preds = np.argmax(model.predict(dataset, verbose=0), axis=1)
    wrong_idx = np.where(preds != y)[0]

    print(f"Total wrong predictions: {len(wrong_idx)}")
    for i in wrong_idx[:max_samples]:
        print(f"Text: {X[i]}")
        print(f"True: {y[i]}, Pred: {preds[i]}")
        print("---")

    return wrong_idx, preds


def analyze_correct(model, X, y, batch_size=64, max_samples=15):
    """Show correctly classified samples."""
    dataset = tf.data.Dataset.from_tensor_slices((X, y)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    preds = np.argmax(model.predict(dataset, verbose=0), axis=1)
    correct_idx = np.where(preds == y)[0]

    print(f"Total correct predictions: {len(correct_idx)}")
    for i in correct_idx[:max_samples]:
        print(f"Text: {X[i]}")
        print(f"True: {y[i]}, Pred: {preds[i]}")
        print("---")

    return correct_idx, preds
