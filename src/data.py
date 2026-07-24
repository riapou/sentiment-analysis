import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split

from .preprocessing import PersianTextPreprocessor


def load_dataset_robust(file_path):
    """Load sentiment dataset from a text file with robust multi-line handling."""
    texts = []
    labels = []
    current_text_segments = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue

            line_str = re.sub(r'\\\\', '', line_str).strip()
            if not line_str:
                continue

            if line_str in ['0', '1', '2']:
                label = int(line_str)
                full_text = " ".join(current_text_segments).strip()
                texts.append(full_text)
                labels.append(label)
                current_text_segments = []

            elif re.search(r'\s+([012])$', line_str):
                match = re.search(r'\s+([012])$', line_str)
                label = int(match.group(1))
                text_part = line_str[:match.start()].strip()

                if current_text_segments:
                    current_text_segments.append(text_part)
                    full_text = " ".join(current_text_segments).strip()
                    current_text_segments = []
                else:
                    full_text = text_part

                texts.append(full_text)
                labels.append(label)

            else:
                current_text_segments.append(line_str)

    return pd.DataFrame({'text': texts, 'label': labels})

def clean_dataset(df, preprocessor=None):
    """Clean texts and remove empty samples."""
    if preprocessor is None:
        preprocessor = PersianTextPreprocessor()

    texts = df['text'].astype(str).values
    labels = df['label'].values

    cleaned = np.array([preprocessor.clean_text(t) for t in texts], dtype=object)
    mask = cleaned != ''
    return cleaned[mask], labels[mask]

def dataset_data (df):
    texts = df['text'].astype(str).values
    labels = df['label'].values

    return texts, labels

def prepare_train_val_test(texts, labels, test_size=0.2, val_size=0.15, random_state=42):
    """Split data into train, validation, and test sets with stratification."""
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_size, random_state=random_state, stratify=y_train_full
    )
    return (
        np.array(X_train, dtype=object), np.array(X_val, dtype=object), np.array(X_test, dtype=object),
        np.array(y_train), np.array(y_val), np.array(y_test),
    )


def print_dataset_stats(name, texts, labels):
    """Print dataset statistics."""
    print(f"{name} samples: {len(texts)}")
    print(f"  Class distribution: {Counter(labels)}")
