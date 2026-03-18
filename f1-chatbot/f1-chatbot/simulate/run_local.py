import pandas as pd
import numpy as np
import tensorflow as tf

# ------------------------------
# Build model (same as global)
# ------------------------------
def build_model(input_dim=20, num_classes=5):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation="relu", input_shape=(input_dim,)),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

# ------------------------------
# Load CSV data
# ------------------------------
def load_data(csv_path):
    data = pd.read_csv(csv_path)
    X = data.iloc[:, :-1].values  # all columns except last
    y = data.iloc[:, -1].values   # last column as label
    return X, y

# ------------------------------
# Train global model on local CSV
# ------------------------------
def train_local_model(global_model_path, csv_path, epochs=5, batch_size=16):
    # Load the global model
    global_model = build_model(input_dim=20, num_classes=5)  # adjust input_dim/classes as needed
    global_model.load_weights(global_model_path)
    print("Global model loaded.")

    # Load local data
    X, y = load_data(csv_path)
    print(f"Loaded {X.shape[0]} samples from {csv_path}")

    # Train locally
    global_model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)

    # Save updated model
    updated_model_path = "global_model_upated_client1.h5"
    global_model.save(updated_model_path)d
    print(f"Updated model saved as {updated_model_path}")

    return updated_model_path

# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":
    global_model_path = "global_model_weights.h5"   # received from server
    csv_path = "simulate/client1_data.csv"          # local CSV path

    train_local_model(global_model_path, csv_path, epochs=5, batch_size=16)
