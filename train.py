import os
import tensorflow as tf

# ==============================
# Configuration
# ==============================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
DATASET_DIR = "dataset"   # expects dataset/train and dataset/validation
OUTPUT_TFLITE = "heron_int8.tflite"
SAVED_MODEL_DIR = "saved_model"

# ==============================
# Load datasets
# ==============================
train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "validation"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

class_names = train_ds.class_names
print("Class mapping:", dict(enumerate(class_names)))

# Improve performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==============================
# Build model (Keras 3 safe)
# ==============================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
    pooling="avg"
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.Model(inputs=inputs, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==============================
# Train
# ==============================
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ==============================
# Export SavedModel for TFLite
# ==============================
model.export(SAVED_MODEL_DIR)

# ==============================
# Representative dataset for INT8
# ==============================
def representative_data_gen():
    for images, _ in train_ds.unbatch().take(100):
        img = tf.expand_dims(images, axis=0)
        yield [tf.cast(img, tf.float32)]

# ==============================
# Convert to INT8 TFLite
# ==============================
converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8

tflite_model = converter.convert()
with open(OUTPUT_TFLITE, "wb") as f:
    f.write(tflite_model)

print(f"Saved {OUTPUT_TFLITE}")

# ==============================
# Save class labels
# ==============================
with open("labels.txt", "w") as f:
    for name in class_names:
        f.write(name + "\n")

print("Saved labels.txt")
