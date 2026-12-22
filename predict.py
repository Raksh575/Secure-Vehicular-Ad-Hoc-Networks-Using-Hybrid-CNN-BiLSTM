import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer


FILE_PATH = r"C:\Users\RAKSHIT\OneDrive\Documents\Final Year Project\final data set .csv"

MODEL_PATH = "outputs/vanet_cnn_bilstm.keras"

SCALER_PATH = "outputs/scaler.pkl"

IMPUTER_PATH = "outputs/imputer.pkl"

ENCODER_PATH = "outputs/label_encoder.pkl"

CATEGORICAL_ENCODER_PATH = "outputs/categorical_encoders.pkl"

SEQUENCE_LENGTH = 10


def load_and_prepare_data():

    df = pd.read_csv(
        FILE_PATH
    )

    df = df.loc[
        :,
        ~df.columns.astype(str).str.startswith("Unnamed")
    ]

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if "attack" in df.columns:

        X = df.drop(
            columns=["attack"]
        )

    else:

        X = df.copy()

    if os.path.exists(
        CATEGORICAL_ENCODER_PATH
    ):

        encoders = joblib.load(
            CATEGORICAL_ENCODER_PATH
        )

        for column, encoder in encoders.items():

            if column in X.columns:

                values = X[column].astype(str)

                mapping = {
                    value: index
                    for index, value
                    in enumerate(
                        encoder.classes_
                    )
                }

                X[column] = values.map(
                    mapping
                ).fillna(-1)

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    imputer = joblib.load(
        IMPUTER_PATH
    )

    scaler = joblib.load(
        SCALER_PATH
    )

    X = imputer.transform(
        X
    )

    X = scaler.transform(
        X
    )

    return X


def main():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    label_encoder = joblib.load(
        ENCODER_PATH
    )

    X = load_and_prepare_data()

    if len(X) < SEQUENCE_LENGTH:

        raise ValueError(
            "Not enough records for sequence prediction."
        )

    sequences = []

    for i in range(
        len(X) - SEQUENCE_LENGTH + 1
    ):

        sequences.append(
            X[
                i:i + SEQUENCE_LENGTH
            ]
        )

    sequences = np.asarray(
        sequences,
        dtype=np.float32
    )

    probabilities = model.predict(
        sequences,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    print(
        "\nVANET Attack Predictions"
    )

    print(
        "========================="
    )

    for i, prediction in enumerate(
        predictions[:20]
    ):

        label = label_encoder.inverse_transform(
            [prediction]
        )[0]

        confidence = (
            probabilities[i][prediction]
            * 100
        )

        print(
            f"Sequence {i + 1}: "
            f"{label} "
            f"({confidence:.2f}%)"
        )


if __name__ == "__main__":

    main()