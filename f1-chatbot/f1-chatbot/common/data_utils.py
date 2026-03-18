import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def load_csv_data(csv_path, vocab_path, max_len=20):
    # Load dataset
    df = pd.read_csv(csv_path)

    # Combine questions and answers for tokenizer training
    texts = df['question'].tolist() + df['answer'].tolist()

    # Load vocab
    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = [line.strip() for line in f.readlines()]

    # Create tokenizer
    tokenizer = Tokenizer(filters='', lower=True, split=' ')
    tokenizer.fit_on_texts(vocab)

    X = tokenizer.texts_to_sequences(df['question'].tolist())
    y = tokenizer.texts_to_sequences(df['answer'].tolist())

    X = pad_sequences(X, maxlen=max_len, padding='post')
    y = pad_sequences(y, maxlen=max_len, padding='post')

    return np.array(X), np.array(y), tokenizer
