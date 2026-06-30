from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input  # pyright: ignore[reportMissingImports]


project_dir = Path(__file__).resolve().parent
model_path = project_dir / "dr_cnn_ann_model.h5"
image_path = project_dir / "test.png"

model = tf.keras.models.load_model(model_path)

labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

img = cv2.imread(str(image_path))
if img is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224, 224)).astype(np.float32)
img = preprocess_input(img)
img = np.expand_dims(img, axis=0)

pred = model.predict(img, verbose=0)
predicted_index = int(np.argmax(pred))
confidence = float(pred[0][predicted_index]) * 100

print("Prediction:", labels[predicted_index])
print(f"Confidence: {confidence:.2f}%")
