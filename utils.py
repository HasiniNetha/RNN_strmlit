# ==========================
# Import Libraries
# ==========================

import tensorflow as tf
import numpy as np
import pickle
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================
# Constants
# ==========================

VOCAB_SIZE = 10000
MAX_LENGTH = 200


# ==========================
# Load RNN Model
# ==========================

MODEL = tf.keras.models.load_model(
    "rnn_model.keras"
)


# ==========================
# Load Word Index
# ==========================

with open(
    "word_index.pkl",
    "rb"
) as file:

    WORD_INDEX = pickle.load(file)


# ==========================
# Text Preprocessing
# ==========================

def preprocess_text(text):
    """
    Convert review text into
    a numerical sequence
    """

    # Convert to lowercase
    text = text.lower()


    # Remove special characters
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )


    # Split into words
    words = text.split()


    # Convert words to integers
    sequence = []

    for word in words:

        index = WORD_INDEX.get(
            word,
            2
        )

        # Keep only vocabulary words
        if index < VOCAB_SIZE:

            sequence.append(
                index + 3
            )


    # Pad sequence
    padded = pad_sequences(
        [sequence],
        maxlen=MAX_LENGTH
    )


    return padded


# ==========================
# Sentiment Prediction
# ==========================

def predict_sentiment(text):

    processed_text = preprocess_text(
        text
    )


    prediction = MODEL.predict(
        processed_text,
        verbose=0
    )


    probability = float(
        prediction[0][0]
    )


    if probability >= 0.5:

        sentiment = "😊 Positive Review"

        confidence = probability * 100


    else:

        sentiment = "😞 Negative Review"

        confidence = (
            1 - probability
        ) * 100


    return (
        sentiment,
        confidence,
        probability
    )


# ==========================
# Load Training History
# ==========================

def load_history():

    with open(
        "history.pkl",
        "rb"
    ) as file:

        history = pickle.load(
            file
        )

    return history


# ==========================
# Load Model Metrics
# ==========================

def load_metrics():

    with open(
        "metrics.pkl",
        "rb"
    ) as file:

        metrics = pickle.load(
            file
        )

    return metrics