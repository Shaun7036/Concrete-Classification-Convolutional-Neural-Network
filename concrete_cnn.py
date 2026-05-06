import os
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# Configuration
DATA_DIR = Path("./Concrete Crack Images for Classification")
CLASS_NAMES = ["Negative", "Positive"]
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
RANDOM_STATE = 42
EPOCHS = 20
OUTPUT_DIR = Path(".")
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# Build file inventory and training, testing and validation splits
records = []
for label_name in CLASS_NAMES:
    class_dir = DATA_DIR / label_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Missing folder: {class_dir}")

    for img_path in class_dir.glob("*.jpg"):
        records.append(
            {
                "filepath": str(img_path),
                "label_name": label_name,
                "label": 0 if label_name == "Negative" else 1,
            }
        )

if not records:
    raise RuntimeError(f"No JPG images found under {DATA_DIR}")

df = pd.DataFrame(records)

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["label"],
)

print("Total images:", len(df))
print("Train/Val/Test:", len(train_df), len(val_df), len(test_df))


# TensorFlow input pipeline & helper functions

AUTOTUNE = tf.data.AUTOTUNE
def process_path(file_path, label):
    image = tf.io.read_file(file_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def df_to_dataset(dataframe, shuffle=False):
    file_paths = dataframe["filepath"].values
    labels = dataframe["label"].values

    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    ds = ds.map(process_path, num_parallel_calls=AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(dataframe), 1000), seed=RANDOM_STATE, reshuffle_each_iteration=True)

    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


train_ds = df_to_dataset(train_df, shuffle=True)
val_ds = df_to_dataset(val_df, shuffle=False)
test_ds = df_to_dataset(test_df, shuffle=False)


# Model definition
def build_cnn(input_shape=(128, 128, 3)):
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),

            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


model = build_cnn()
model.summary()


# Model Training: add early stoppinug and checkpoint to use best model and
# prevent training bad models over extended epochs
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
)

checkpoint = ModelCheckpoint(
    filepath="best_model.keras",
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint],
)

model = tf.keras.models.load_model("best_model.keras")

# Save loss curve
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(history.history["loss"], label="train")
ax.plot(history.history["val_loss"], label="validation")
ax.set_title("Training and Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.legend()
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=300, bbox_inches="tight")
plt.close(fig)


# Evaluation helpers
def get_true_and_pred_labels(dataset, model):
    y_true = []
    y_prob = []

    for images, labels in dataset:
        probs = model.predict(images, verbose=0).ravel()
        y_prob.extend(probs.tolist())
        y_true.extend(labels.numpy().tolist())

    y_true = np.array(y_true, dtype=int)
    y_pred = (np.array(y_prob) >= 0.5).astype(int)
    return y_true, y_pred


# Evaluate on train and test sets
train_eval_ds = df_to_dataset(train_df, shuffle=False)
test_eval_ds = df_to_dataset(test_df, shuffle=False)

y_train_true, y_train_pred = get_true_and_pred_labels(train_eval_ds, model)
y_test_true, y_test_pred = get_true_and_pred_labels(test_eval_ds, model)

train_cm = confusion_matrix(y_train_true, y_train_pred)
test_cm = confusion_matrix(y_test_true, y_test_pred)

train_acc = accuracy_score(y_train_true, y_train_pred)
test_acc = accuracy_score(y_test_true, y_test_pred)


# Save confusion matrices
def plot_cm(cm, title, filename):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(len(CLASS_NAMES))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


plot_cm(train_cm, "Training Confusion Matrix", "train_confusion_matrix.png")
plot_cm(test_cm, "Test Confusion Matrix", "test_confusion_matrix.png")


# Save metrics to text file
metrics_path = OUTPUT_DIR / "metrics.txt"
with open(metrics_path, "w", encoding="utf-8") as f:
    f.write("CNN Results for Concrete Crack Classification\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Training Accuracy: {train_acc:.6f}\n")
    f.write(f"Test Accuracy:     {test_acc:.6f}\n\n")
    f.write("Training Confusion Matrix:\n")
    f.write(np.array2string(train_cm))
    f.write("\n\n")
    f.write("Test Confusion Matrix:\n")
    f.write(np.array2string(test_cm))
    f.write("\n")


# Console summary
print("Training Accuracy:", train_acc)
print("Test Accuracy:", test_acc)
print("Training Confusion Matrix:\n", train_cm)
print("Test Confusion Matrix:\n", test_cm)
print(f"Saved: {loss_path if (loss_path := OUTPUT_DIR / 'loss_curve.png') else ''}")
print(f"Saved: {OUTPUT_DIR / 'train_confusion_matrix.png'}")
print(f"Saved: {OUTPUT_DIR / 'test_confusion_matrix.png'}")
print(f"Saved: {metrics_path}")
