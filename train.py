import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# ===============================
# 1. Dataset Path
# ===============================
# Expected folder structure:
# dataset/
# ├── degradable/
# │   ├── banana_peel/
# │   ├── paper/
# │   └── cardboard/
# ├── non_degradable/
# │   ├── plastic_bottle/
# │   ├── glass/
# │   └── metal_can/

dataset_dir = "dataset"

# ===============================
# 2. Data Generators
# ===============================
datagen = ImageDataGenerator(
    rescale=1.0/255,
    validation_split=0.2  # 80% train, 20% validation
)

train_data = datagen.flow_from_directory(
    dataset_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# ===============================
# 3. Build Model (MobileNetV2 Transfer Learning)
# ===============================
base_model = tf.keras.applications.MobileNetV2(
    weights="imagenet", 
    include_top=False, 
    input_shape=(224, 224, 3)
)
base_model.trainable = False  # Freeze base model

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(train_data.num_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# ===============================
# 4. Train Model
# ===============================
history = model.fit(train_data, validation_data=val_data, epochs=10)

# ===============================
# 5. Save as Keras & TFLite
# ===============================
os.makedirs("model", exist_ok=True)

# Save normal Keras model
model.save("model/garbage_model.h5")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("model/garbage_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Training complete! Model saved in 'model/garbage_model.tflite'")
