from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications import ResNet50  # pyright: ignore[reportMissingImports]
from tensorflow.keras.applications.resnet50 import preprocess_input  # pyright: ignore[reportMissingImports]
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # pyright: ignore[reportMissingImports]
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


img_size = 299
batch_size = 16
initial_epochs = 15
fine_tune_epochs = 30
seed = 42
project_dir = Path(__file__).resolve().parent
train_dir = project_dir / "dataset" / "train"
model_path = project_dir / "dr_cnn_ann_model.keras"
report_path = project_dir / "classification_report.txt"
matrix_path = project_dir / "confusion_matrix.txt"

if not train_dir.exists():
    raise FileNotFoundError(f"Training directory not found: {train_dir}")

class_dirs = [path for path in train_dir.iterdir() if path.is_dir()]
if not class_dirs:
    raise FileNotFoundError(f"No class folders found in training directory: {train_dir}")


train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=25,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    width_shift_range=0.15,
    height_shift_range=0.15,
    brightness_range=[0.7, 1.3],
    shear_range=0.2,
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
)

train_data = train_datagen.flow_from_directory(
    str(train_dir),
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=seed,
)

val_data = val_datagen.flow_from_directory(
    str(train_dir),
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=seed,
)

num_classes = train_data.num_classes
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_data.classes),
    y=train_data.classes,
)
class_weights = dict(enumerate(class_weights_array))
focal_loss = tf.keras.losses.CategoricalFocalCrossentropy(alpha=0.25, gamma=2.0)

base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(img_size, img_size, 3))

for layer in base_model.layers:
    layer.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.4)(x)
output = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6),
    ModelCheckpoint(str(model_path), monitor="val_accuracy", save_best_only=True),
]

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=focal_loss,
    metrics=["accuracy"],
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=initial_epochs,
    class_weight=class_weights,
    callbacks=callbacks,
)

for layer in base_model.layers[-80:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss=focal_loss,
    metrics=["accuracy"],
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=initial_epochs + fine_tune_epochs,
    initial_epoch=initial_epochs,
    class_weight=class_weights,
    callbacks=callbacks,
)

val_data.reset()
predictions = model.predict(val_data)
y_pred = np.argmax(predictions, axis=1)
y_true = val_data.classes
class_names = [label for label, _ in sorted(val_data.class_indices.items(), key=lambda item: item[1])]

report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
matrix = confusion_matrix(y_true, y_pred)

report_path.write_text(report, encoding="utf-8")
matrix_path.write_text(np.array2string(matrix), encoding="utf-8")

print(f"CNN + ANN model saved as {model_path}")
print(f"Class mapping: {train_data.class_indices}")
print("\nClassification report:")
print(report)
print("\nConfusion matrix:")
print(matrix)
print(f"\nSaved classification report to {report_path}")
print(f"Saved confusion matrix to {matrix_path}")
