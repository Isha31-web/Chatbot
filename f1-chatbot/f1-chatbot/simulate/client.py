import argparse
import numpy as np
import tensorflow as tf
import pandas as pd
import os
import pickle
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------- Parse command line arguments --------
parser = argparse.ArgumentParser()
parser.add_argument("--client_id", type=str, required=True)
parser.add_argument("--csv_file", type=str, required=True)
parser.add_argument("--global_model", type=str, default=None)
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--batch_size", type=int, default=4)
args = parser.parse_args()

client_id = args.client_id
csv_file = args.csv_file
global_model_path = args.global_model
epochs = args.epochs
batch_size = args.batch_size

# -------- Load dataset --------
csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", csv_file)
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"{csv_file} not found!")

data = pd.read_csv(csv_path)
print("\nCSV Loaded Successfully!")
print(data.head())

# -------- Preprocess text data --------
X = data['question'].values
y = data['answer'].values

# Tokenize questions
tokenizer = Tokenizer()
tokenizer.fit_on_texts(X)
X_seq = tokenizer.texts_to_sequences(X)

# ✅ Save tokenizer for later reuse
tokenizer_file = f"client_{client_id}_tokenizer.pkl"
with open(tokenizer_file, "wb") as f:
    pickle.dump(tokenizer, f)
print(f"Tokenizer saved as {tokenizer_file}")

# Pad sequences
max_len = max(len(seq) for seq in X_seq)
X_pad = pad_sequences(X_seq, maxlen=max_len, padding='post')

# Encode answers
label_encoder = LabelEncoder()
y_enc = label_encoder.fit_transform(y)

# -------- Model definition --------
vocab_size = len(tokenizer.word_index) + 1
num_classes = len(label_encoder.classes_)

def build_model(input_dim, output_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=50, input_length=max_len),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(output_dim, activation="softmax")
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

# -------- Load or create model --------
if global_model_path and os.path.exists(global_model_path):
    print(f"\nLoading global model from {global_model_path}")
    model = tf.keras.models.load_model(global_model_path)
else:
    print("\nNo global model found, creating a new one.")
    model = build_model(vocab_size, num_classes)

# -------- Train client model --------
model.fit(X_pad, y_enc, epochs=epochs, batch_size=batch_size, verbose=1)

# -------- Save client weights --------
weights_file = f"client_{client_id}.weights.h5"
model.save_weights(weights_file)
print(f"Client {client_id} finished training and saved weights to {weights_file}")