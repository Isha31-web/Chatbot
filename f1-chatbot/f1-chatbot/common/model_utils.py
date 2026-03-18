import os
import numpy as np
import tensorflow as tf
from .data_utils import load_vocab

def build_base_model(vocab_size: int, max_len: int = 64, embed_dim: int = 128, rnn_units: int = 256):
    inputs = tf.keras.Input(shape=(max_len,), dtype="int64", name="tokens")
    x = tf.keras.layers.Embedding(vocab_size, embed_dim, mask_zero=True, name="embed")(inputs)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(rnn_units, return_sequences=True), name="bilstm")(x)
    outputs = tf.keras.layers.Dense(vocab_size, activation="softmax", name="logits")(x)
    model = tf.keras.Model(inputs, outputs, name="lm_bilstm")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy()])
    return model

def build_and_save_base(vocab_path: str, save_path: str, max_len: int = 64):
    vocab = load_vocab(vocab_path)
    model = build_base_model(vocab_size=len(vocab), max_len=max_len)
    _ = model.predict(np.zeros((1, max_len), dtype="int64"), verbose=0)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"Saved base to {save_path} (vocab={len(vocab)}, max_len={max_len})")
