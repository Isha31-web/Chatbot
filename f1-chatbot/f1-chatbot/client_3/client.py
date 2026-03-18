import argparse
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from common.data_utils import load_csv_data

# ============================
# Parse client arguments
# ============================
parser = argparse.ArgumentParser()
parser.add_argument("--client_id", type=int, required=True, help="Unique client ID")
parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
args = parser.parse_args()

# ============================
# Paths
# ============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "computer.csv")
VOCAB_PATH = os.path.join(BASE_DIR, "base", "vocab.txt")
MODEL_PATH = os.path.join(BASE_DIR, "base", "base_model (2).h5")
OUTPUT_DIR = os.path.join(BASE_DIR, "server", "updates")

# ============================
# Load data
# ============================
print(f"[Client {args.client_id}] Loading dataset...")
X, y, tokenizer = load_csv_data(CSV_PATH, VOCAB_PATH)

# ============================
# Load base model
# ============================
print(f"[Client {args.client_id}] Loading base model...")
model = load_model(MODEL_PATH)

# ============================
# Train locally
# ============================
print(f"[Client {args.client_id}] Training model...")
model.fit(X, y, epochs=args.epochs, batch_size=args.batch_size, verbose=1)

# ============================
# Save local weights
# ============================
os.makedirs(OUTPUT_DIR, exist_ok=True)
client_update_path = os.path.join(OUTPUT_DIR, f"client_{args.client_id}_weights.h5")

model.save_weights(client_update_path)

print(f"[Client {args.client_id}] Training complete. Weights saved to {client_update_path}")
