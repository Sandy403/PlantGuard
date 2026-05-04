import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
import torch
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

print("--- GPU Detection ---")
if torch.cuda.is_available():
    print(f"GPUs Available: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]")
    print(f"Device: {torch.cuda.get_device_name(0)}")
else:
    print("GPUs Available: []")
print("---------------------")

DATASET_PATH = "data/PlantVillage/"
MODELS_DIR = "backend/models/"
os.makedirs(MODELS_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
NUM_CLASSES = 15
EPOCHS_PHASE_1 = 5
EPOCHS_PHASE_2 = 5

print("Loading dataset...")
train_ds = keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

val_ds = keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)
print("Data loaded!")

class_names = train_ds.class_names
with open(os.path.join(MODELS_DIR, "class_names.json"), "w") as f:
    json.dump({i: name for i, name in enumerate(class_names)}, f, indent=4)

print("Building model...")
base_model = keras.applications.EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False
x = keras.layers.GlobalAveragePooling2D()(base_model.output)
x = keras.layers.Dense(256, activation='relu')(x)
x = keras.layers.Dropout(0.3)(x)
outputs = keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
model = keras.Model(inputs=base_model.input, outputs=outputs)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("Model built and compiled!")

print("\n--- Phase 1: Training top layers ---")
history1 = model.fit(train_ds, epochs=EPOCHS_PHASE_1, validation_data=val_ds)

print("\n--- Phase 2: Fine-tuning ---")
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5), 
              loss='categorical_crossentropy', metrics=['accuracy'])
history2 = model.fit(train_ds, epochs=EPOCHS_PHASE_2, validation_data=val_ds)

print("Saving model...")
model.save(os.path.join(MODELS_DIR, 'plant_disease_model.h5'))

print("Generating plots...")
acc = history1.history['accuracy'] + history2.history['accuracy']
val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
plt.figure(figsize=(10, 5))
plt.plot(acc, label='Train Acc')
plt.plot(val_acc, label='Val Acc')
plt.axvline(x=EPOCHS_PHASE_1-0.5, color='r', linestyle='--')
plt.legend()
plt.savefig(os.path.join(MODELS_DIR, 'training_history.png'))

print("Generating Confusion Matrix...")
y_true = []
y_pred = []
for x_batch, y_batch in val_ds:
    preds = model.predict(x_batch, verbose=0)
    y_true.extend(np.argmax(keras.ops.convert_to_numpy(y_batch), axis=1))
    y_pred.extend(np.argmax(keras.ops.convert_to_numpy(preds), axis=1))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
plt.tight_layout()
plt.savefig(os.path.join(MODELS_DIR, 'confusion_matrix.png'))

print("\nTraining Complete!")
