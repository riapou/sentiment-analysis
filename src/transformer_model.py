import tensorflow as tf
from transformers import TFAutoModel, AutoTokenizer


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
        return_tensors="tf",
    )
    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
    }


def build_transformer_model(config=None):
    """Build a BERT-based sentiment classification model.

    Args:
        config: Optional dict override for NUM_CLASSES, MAX_LENGTH, LEARNING_RATE.
    """
    if config is None:
        config = {}

    learning_rate = config.get("LEARNING_RATE", 2e-5)

    # Input layers
    input_ids = tf.keras.layers.Input(shape=(MAX_LENGTH,), dtype=tf.int32, name="input_ids")
    attention_mask = tf.keras.layers.Input(shape=(MAX_LENGTH,), dtype=tf.int32, name="attention_mask")

    # BERT backbone — use pooled output ([CLS] token)
    bert = TFAutoModel.from_pretrained(MODEL_NAME)
    bert.trainable = True  # fine-tune all layers

    bert_output = bert(input_ids=input_ids, attention_mask=attention_mask)
    pooled = bert_output.pooler_output  # (batch, hidden_size)

    # Classification head
    x = tf.keras.layers.Dropout(0.1)(pooled)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    output = tf.keras.layers.Dense(3, activation="softmax")(x)

    model = tf.keras.Model(inputs=[input_ids, attention_mask], outputs=output)

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=learning_rate,
        weight_decay=0.01,
    )
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_transformer_callbacks(patience_stop=3, patience_lr=1):
    """Callbacks tuned for transformer fine-tuning (smaller LR, less patience)."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience_stop,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
