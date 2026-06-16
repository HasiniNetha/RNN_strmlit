# ==========================
# Import Libraries
# ==========================

import tensorflow as tf
import numpy as np
import pickle

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    Dense,
    Dropout
)

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)


# ==========================
# Parameters
# ==========================

VOCAB_SIZE = 10000
MAX_LENGTH = 200


# ==========================
# Load IMDB Dataset
# ==========================

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ==========================
# Padding Sequences
# ==========================

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LENGTH
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LENGTH
)


# ==========================
# Build RNN Model
# ==========================

model = Sequential([
    
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=64,
        input_length=MAX_LENGTH
    ),

    SimpleRNN(
        64,
        activation="tanh"
    ),

    Dropout(0.5),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])


# ==========================
# Compile Model
# ==========================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# ==========================
# Train Model
# ==========================

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)


# ==========================
# Evaluate Model
# ==========================

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nTest Accuracy:", accuracy)


# ==========================
# Predictions
# ==========================

predictions = model.predict(
    X_test,
    verbose=0
)

y_pred = (
    predictions > 0.5
).astype(int)


# ==========================
# Save Model
# ==========================

model.save(
    "rnn_model.keras"
)


# ==========================
# Save Training History
# ==========================

with open(
    "history.pkl",
    "wb"
) as file:

    pickle.dump(
        history.history,
        file
    )


# ==========================
# Save Metrics
# ==========================

metrics = {

    "accuracy": accuracy,

    "loss": loss,

    "confusion_matrix":
        confusion_matrix(
            y_test,
            y_pred
        ),

    "classification_report":
        classification_report(
            y_test,
            y_pred,
            output_dict=True
        )
}


with open(
    "metrics.pkl",
    "wb"
) as file:

    pickle.dump(
        metrics,
        file
    )


# ==========================
# Save Word Index
# ==========================

word_index = imdb.get_word_index()

with open(
    "word_index.pkl",
    "wb"
) as file:

    pickle.dump(
        word_index,
        file
    )


# ==========================
# Finished
# ==========================

print("\nModel training completed!")
print("Generated files:")
print("- rnn_model.keras")
print("- history.pkl")
print("- metrics.pkl")
print("- word_index.pkl")