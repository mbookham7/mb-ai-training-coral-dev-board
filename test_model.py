import os
import glob
import numpy as np
from PIL import Image
import tensorflow as tf

# ==============================
# Configuration
# ==============================
MODEL_PATH = "heron_int8.tflite"  # uncompiled CPU-friendly model
LABELS_PATH = "labels.txt"
IMAGE_DIR = "dataset/validation"  # Folder with images to test
IMG_SIZE = 224

# ==============================
# Load labels
# ==============================
with open(LABELS_PATH, "r") as f:
    labels = [line.strip() for line in f.readlines()]

print("Labels:", labels)

# ==============================
# Initialize TFLite interpreter
# ==============================
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ==============================
# Prediction function
# ==============================
def predict_image(img_path):
    # Load and resize image
    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    input_data = np.array(img, dtype=np.uint8)

    # Handle quantized input
    scale, zero_point = input_details[0]['quantization']
    if scale > 0:  # quantized model
        input_data = input_data / scale + zero_point

    input_data = np.expand_dims(input_data, axis=0).astype(input_details[0]['dtype'])

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]

    # Handle quantized output if needed
    out_scale, out_zero_point = output_details[0]['quantization']
    if out_scale > 0:
        output = (output - out_zero_point) * out_scale

    predicted_class = 0 if output < 0.5 else 1
    print(f"{os.path.basename(img_path)} -> Predicted: {labels[predicted_class]}, Score: {output:.4f}")
    return labels[predicted_class], float(output)

# ==============================
# Run predictions on all images in IMAGE_DIR
# ==============================
for class_folder in os.listdir(IMAGE_DIR):
    folder_path = os.path.join(IMAGE_DIR, class_folder)
    if not os.path.isdir(folder_path):
        continue

    for img_file in glob.glob(os.path.join(folder_path, "*.jpg")):
        predict_image(img_file)
