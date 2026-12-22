import os
import random
import warnings
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from imblearn.over_sampling import SMOTE

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix
)

from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Conv1D,
    BatchNormalization,
    Activation,
    MaxPooling1D,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    GlobalAveragePooling1D
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from tensorflow.keras.optimizers import Adam


# ============================================================
# SETTINGS
# ============================================================

warnings.filterwarnings("ignore")

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_DIR = r"D:\OneDrive\Documents\Final Year Project"

DATA_PATH = os.path.join(
    PROJECT_DIR,
    "final data set.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "outputs"
)

PLOT_DIR = os.path.join(
    PROJECT_DIR,
    "plots"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "vanet_cnn_bilstm.keras"
)

SCALER_PATH = os.path.join(
    OUTPUT_DIR,
    "vanet_scaler.pkl"
)

RESULT_PATH = os.path.join(
    OUTPUT_DIR,
    "vanet_results.csv"
)

METRICS_PATH = os.path.join(
    OUTPUT_DIR,
    "metrics.txt"
)

REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    "classification_report.txt"
)

CONFUSION_PATH = os.path.join(
    PLOT_DIR,
    "confusion_matrix.png"
)

HISTORY_PATH = os.path.join(
    PLOT_DIR,
    "training_history.png"
)

BATCH_SIZE = 64
EPOCHS = 100


# ============================================================
# TITLE
# ============================================================

print("=" * 70)
print("VANET MISBEHAVIOR DETECTION")
print("CNN + BiLSTM + SMOTE")
print("=" * 70)


# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(DATA_PATH):

    raise FileNotFoundError(
        f"\nDataset not found:\n{DATA_PATH}"
    )


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)


# ============================================================
# REMOVE UNNECESSARY COLUMNS
# ============================================================

df = df.loc[
    :,
    ~df.columns.str.contains(
        "^Unnamed",
        case=False,
        regex=True
    )
]


# ============================================================
# CHECK TARGET
# ============================================================

if "attack" not in df.columns:

    raise ValueError(
        "The dataset must contain an 'attack' column."
    )


# ============================================================
# CLEAN DATA
# ============================================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df["attack"] = pd.to_numeric(
    df["attack"],
    errors="coerce"
)

df = df.dropna(
    subset=["attack"]
).reset_index(drop=True)

df["attack"] = df["attack"].astype(int)


print("\nCleaned dataset shape:", df.shape)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nOriginal class distribution:")

print(
    df["attack"]
    .value_counts()
    .sort_index()
)


# ============================================================
# PREPARE FEATURES
# ============================================================

feature_columns = [
    column
    for column in df.columns
    if column != "attack"
]

X = df[feature_columns].copy()


# Convert every feature to numeric

for column in feature_columns:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )


# Replace invalid values

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# Fill missing values using median

X = X.fillna(
    X.median(numeric_only=True)
)

X = X.fillna(0)


X = X.astype(
    np.float32
).values


y = df["attack"].values.astype(
    np.int32
)


print("\nNumber of samples:", X.shape[0])
print("Number of features:", X.shape[1])


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)


print("\nDataset split:")
print("Training   :", X_train.shape)
print("Validation :", X_val.shape)
print("Testing    :", X_test.shape)


# ============================================================
# FEATURE SCALING
# ============================================================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_val = scaler.transform(
    X_val
)

X_test = scaler.transform(
    X_test
)


joblib.dump(
    scaler,
    SCALER_PATH
)


# ============================================================
# SMOTE
# ============================================================

print("\nClass distribution BEFORE SMOTE:")

print(
    pd.Series(y_train)
    .value_counts()
    .sort_index()
)


print("\nApplying SMOTE to training data...")


smote = SMOTE(
    random_state=SEED,
    k_neighbors=5
)


X_train, y_train = smote.fit_resample(
    X_train,
    y_train
)


print("\nClass distribution AFTER SMOTE:")

print(
    pd.Series(y_train)
    .value_counts()
    .sort_index()
)


# ============================================================
# RESHAPE FOR CNN + BiLSTM
# ============================================================

X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_val = X_val.reshape(
    X_val.shape[0],
    X_val.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)


print("\nDeep learning input shape:")

print(
    X_train.shape
)


# ============================================================
# CNN + BiLSTM MODEL
# ============================================================

inputs = Input(
    shape=(
        X_train.shape[1],
        1
    ),
    name="VANET_Input"
)


# CNN layer 1

x = Conv1D(
    filters=64,
    kernel_size=3,
    padding="same"
)(inputs)

x = BatchNormalization()(x)

x = Activation(
    "relu"
)(x)


# CNN layer 2

x = Conv1D(
    filters=128,
    kernel_size=3,
    padding="same"
)(x)

x = BatchNormalization()(x)

x = Activation(
    "relu"
)(x)


# Pooling

x = MaxPooling1D(
    pool_size=2
)(x)

x = Dropout(
    0.20
)(x)


# BiLSTM layer 1

x = Bidirectional(
    LSTM(
        128,
        return_sequences=True
    )
)(x)

x = Dropout(
    0.20
)(x)


# BiLSTM layer 2

x = Bidirectional(
    LSTM(
        64,
        return_sequences=True
    )
)(x)


# Global pooling

x = GlobalAveragePooling1D()(x)


# Dense layer

x = Dense(
    128,
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = Dropout(
    0.30
)(x)


x = Dense(
    64,
    activation="relu"
)(x)

x = Dropout(
    0.20
)(x)


# Output

outputs = Dense(
    2,
    activation="softmax",
    name="Output"
)(x)


model = Model(
    inputs=inputs,
    outputs=outputs,
    name="VANET_CNN_BiLSTM"
)


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer=Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy"
    ]
)


print("\nModel architecture:")

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)


early_stopping = EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=15,
    restore_best_weights=True,
    verbose=1
)


reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.000001,
    verbose=1
)


# ============================================================
# TRAINING
# ============================================================

print("\n")
print("=" * 70)
print("STARTING MODEL TRAINING")
print("=" * 70)


history = model.fit(

    X_train,

    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    shuffle=True,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],

    verbose=1
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best model...")


best_model = tf.keras.models.load_model(
    MODEL_PATH
)


# ============================================================
# TEST PREDICTION
# ============================================================

print("\nEvaluating test set...")


probabilities = best_model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=0
)


predictions = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)


precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)


recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)


f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)


roc_auc = roc_auc_score(
    y_test,
    probabilities[:, 1]
)


mcc = matthews_corrcoef(
    y_test,
    predictions
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")

print("=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)


print(
    f"Accuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)

print(
    f"ROC-AUC   : {roc_auc:.4f}"
)

print(
    f"MCC       : {mcc:.4f}"
)


print("\nAccuracy percentage:")

print(
    f"{accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")


report = classification_report(

    y_test,

    predictions,

    target_names=[
        "Normal",
        "Attack"
    ],

    digits=4,

    zero_division=0
)


print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    predictions
)


print("\nConfusion Matrix:")

print(cm)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(7, 6)
)


sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Normal",
        "Attack"
    ],
    yticklabels=[
        "Normal",
        "Attack"
    ]
)


plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "Actual Label"
)

plt.title(
    "VANET Misbehavior Detection - Confusion Matrix"
)

plt.tight_layout()


plt.savefig(
    CONFUSION_PATH,
    dpi=300
)

plt.close()


# ============================================================
# TRAINING HISTORY
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)


plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.title(
    "CNN-BiLSTM Training and Validation Accuracy"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    HISTORY_PATH,
    dpi=300
)

plt.close()


# ============================================================
# SAVE PREDICTIONS
# ============================================================

results = pd.DataFrame({

    "actual": y_test,

    "predicted": predictions,

    "normal_probability":
        probabilities[:, 0],

    "attack_probability":
        probabilities[:, 1]

})


results.to_csv(
    RESULT_PATH,
    index=False
)


# ============================================================
# SAVE METRICS
# ============================================================

with open(
    METRICS_PATH,
    "w"
) as file:

    file.write(
        f"Accuracy: {accuracy:.6f}\n"
    )

    file.write(
        f"Precision: {precision:.6f}\n"
    )

    file.write(
        f"Recall: {recall:.6f}\n"
    )

    file.write(
        f"F1 Score: {f1:.6f}\n"
    )

    file.write(
        f"ROC-AUC: {roc_auc:.6f}\n"
    )

    file.write(
        f"MCC: {mcc:.6f}\n"
    )


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

with open(
    REPORT_PATH,
    "w"
) as file:

    file.write(report)


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 70)
print("FILES SAVED")
print("=" * 70)

print(
    "\nModel:"
)

print(
    MODEL_PATH
)


print(
    "\nScaler:"
)

print(
    SCALER_PATH
)


print(
    "\nPrediction results:"
)

print(
    RESULT_PATH
)


print(
    "\nMetrics:"
)

print(
    METRICS_PATH
)


print(
    "\nClassification report:"
)

print(
    REPORT_PATH
)


print(
    "\nConfusion matrix:"
)

print(
    CONFUSION_PATH
)


print(
    "\nTraining graph:"
)

print(
    HISTORY_PATH
)


print("\n")

print("=" * 70)
print("TRAINING AND EVALUATION COMPLETED")
print("=" * 70)