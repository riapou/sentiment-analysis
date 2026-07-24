import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_model(vectorizer, config):
    """Build a Bidirectional LSTM sentiment classification model.

    Args:
        vectorizer: A fitted TextVectorization layer.
        config: Dict with keys VOCAB_SIZE, EMBED_DIM, LSTM_UNITS.
    """
    VOCAB_SIZE = config['VOCAB_SIZE']
    EMBED_DIM = config['EMBED_DIM']
    LSTM_UNITS = config['LSTM_UNITS']

    model = models.Sequential([
        layers.Input(shape=(), dtype=tf.string),
        vectorizer,
        layers.Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, mask_zero=True),
        layers.SpatialDropout1D(0.25),
        layers.Bidirectional(
            layers.LSTM(LSTM_UNITS, dropout=0.20, return_sequences=False)
        ),
        layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.40),
        layers.Dense(3, activation="softmax"),
    ])

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=3e-4, weight_decay=1e-4, clipnorm=1.0
    )
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_vectorizer(X_train, vocab_size=20_000, seq_length=128):
    """Create and adapt a TextVectorization layer."""
    vectorizer = layers.TextVectorization(
        max_tokens=vocab_size,
        output_mode='int',
        output_sequence_length=seq_length,
    )
    vectorizer.adapt(X_train)
    return vectorizer


def get_callbacks(patience_stop=3, patience_lr=2):
    """Return standard training callbacks."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=patience_stop,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=patience_lr,
            min_lr=1e-6, verbose=1,
        ),
    ]
