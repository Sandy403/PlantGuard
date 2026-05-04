import json
notebook_path = 'PlantDiseaseDetection.ipynb'
with open(notebook_path, 'r') as f:
    nb = json.load(f)

# Update cells to match the required training logic
new_cells = [
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "gpu-setup",
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import json\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from sklearn.metrics import confusion_matrix\n",
            "import tensorflow as tf\n",
            "from tensorflow.keras.applications import EfficientNetB0\n",
            "from tensorflow.keras.preprocessing.image import ImageDataGenerator\n",
            "from tensorflow.keras import layers, Model, optimizers, callbacks\n",
            "\n",
            "# MANDATORY: GPU Setup\n",
            "gpus = tf.config.list_physical_devices('GPU')\n",
            "print(\"GPUs Available:\", gpus)\n",
            "if gpus:\n",
            "    try:\n",
            "        for gpu in gpus:\n",
            "            tf.config.experimental.set_memory_growth(gpu, True)\n",
            "        print(\"GPU Memory Growth Enabled\")\n",
            "    except RuntimeError as e:\n",
            "        print(f\"GPU Setup Error: {e}\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "config",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Path Configuration\n",
            "DATASET_PATH = \"data/PlantVillage/\"\n",
            "MODELS_DIR = \"backend/models/\"\n",
            "os.makedirs(MODELS_DIR, exist_ok=True)\n",
            "\n",
            "# Hyperparameters\n",
            "IMG_SIZE = (224, 224)\n",
            "BATCH_SIZE = 16\n",
            "NUM_CLASSES = 15\n",
            "EPOCHS_PHASE_1 = 5\n",
            "EPOCHS_PHASE_2 = 5\n",
            "LEARNING_RATE = 0.001\n",
            "\n",
            "print(f\"Configuration set. BATCH_SIZE={BATCH_SIZE}, TARGET_CLASSES={NUM_CLASSES}\")"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "data-prep",
        "metadata": {},
        "outputs": [],
        "source": [
            "train_datagen = ImageDataGenerator(\n",
            "    rescale=1./255,\n",
            "    rotation_range=20,\n",
            "    width_shift_range=0.2,\n",
            "    height_shift_range=0.2,\n",
            "    zoom_range=0.2,\n",
            "    horizontal_flip=True,\n",
            "    fill_mode='nearest',\n",
            "    validation_split=0.2\n",
            ")\n",
            "\n",
            "train_generator = train_datagen.flow_from_directory(\n",
            "    DATASET_PATH,\n",
            "    target_size=IMG_SIZE,\n",
            "    batch_size=BATCH_SIZE,\n",
            "    class_mode='categorical', \n",
            "    subset='training',\n",
            "    shuffle=True,\n",
            "    seed=42\n",
            ")\n",
            "\n",
            "val_generator = train_datagen.flow_from_directory(\n",
            "    DATASET_PATH,\n",
            "    target_size=IMG_SIZE,\n",
            "    batch_size=BATCH_SIZE,\n",
            "    class_mode='categorical',\n",
            "    subset='validation',\n",
            "    shuffle=False,\n",
            "    seed=42\n",
            ")\n",
            "\n",
            "class_indices = train_generator.class_indices\n",
            "class_names = {v: k for k, v in class_indices.items()}\n",
            "with open(os.path.join(MODELS_DIR, \"class_names.json\"), \"w\") as f:\n",
            "    json.dump(class_names, f, indent=4)\n",
            "print(f\"Class names saved.\")"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "model-build",
        "metadata": {},
        "outputs": [],
        "source": [
            "base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))\n",
            "base_model.trainable = False\n",
            "x = layers.GlobalAveragePooling2D()(base_model.output)\n",
            "x = layers.Dense(256, activation='relu')(x)\n",
            "x = layers.Dropout(0.3)(x)\n",
            "outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)\n",
            "model = Model(inputs=base_model.input, outputs=outputs)\n",
            "\n",
            "model.compile(optimizer=optimizers.Adam(learning_rate=LEARNING_RATE), \n",
            "              loss='categorical_crossentropy', metrics=['accuracy'])\n",
            "model.summary()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "train",
        "metadata": {},
        "outputs": [],
        "source": [
            "print(\"Starting Phase 1...\")\n",
            "history1 = model.fit(train_generator, epochs=EPOCHS_PHASE_1, validation_data=val_generator)\n",
            "\n",
            "print(\"Starting Phase 2...\")\n",
            "base_model.trainable = True\n",
            "for layer in base_model.layers[:-20]:\n",
            "    layer.trainable = False\n",
            "\n",
            "model.compile(optimizer=optimizers.Adam(learning_rate=1e-5), \n",
            "              loss='categorical_crossentropy', metrics=['accuracy'])\n",
            "history2 = model.fit(train_generator, epochs=EPOCHS_PHASE_2, validation_data=val_generator)\n",
            "\n",
            "model.save(os.path.join(MODELS_DIR, 'plant_disease_model.h5'))"
        ]
    }
]

nb['cells'] = new_cells
with open(notebook_path, 'w') as f:
    json.dump(nb, f, indent=1)
