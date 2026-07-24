"""
Sentiment Analysis - Source Package
"""
from .preprocessing import PersianTextPreprocessor
from .data import (
    load_dataset_robust,
    clean_dataset,
    dataset_data,
    prepare_train_val_test,
    print_dataset_stats,
)
from .model import build_model, create_vectorizer, get_callbacks
from .transformer_model import (
    load_tokenizer,
    encode_texts,
    build_transformer_model,
    get_transformer_callbacks,
)
from .transformer_model_pytorch import (
    load_tokenizer as load_tokenizer_pt,
    encode_texts as encode_texts_pt,
    build_transformer_model as build_transformer_model_pt,
    train_model as train_model_pt,
    get_train_history,
)
from .evaluate import evaluate_model, analyze_errors, analyze_correct
from .experiment import log_experiment



# Optional: Visualization
try:
    from .visualize import (
        plot_comparison_bar,
        plot_training_history,
        plot_mode_comparison,
        plot_confusion_matrix,
    )
except ImportError:
    pass

__all__ = [
    "PersianTextPreprocessor",
    "load_dataset_robust",
    "clean_dataset",
    "dataset_data",
    "prepare_train_val_test",
    "print_dataset_stats",
    "build_model",
    "create_vectorizer",
    "get_callbacks",
    "load_tokenizer",
    "encode_texts",
    "build_transformer_model",
    "get_transformer_callbacks",
    "load_tokenizer_pt",
    "encode_texts_pt",
    "build_transformer_model_pt",
    "train_model_pt",
    "get_train_history",
    "evaluate_model",
    "analyze_errors",
    "analyze_correct",
    "log_experiment",
    "SentimentRAG",
]
