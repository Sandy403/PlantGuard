import tensorflow as tf
from tensorflow.keras import layers, Model
import os
import numpy as np

model_path = r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend\models\plant_disease_model.h5"
fixed_model_path = r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend\models\plant_disease_model_no_rescale.h5"

try:
    print("Loading original model...")
    old_model = tf.keras.models.load_model(model_path, compile=False)
    
    print("Creating new model without rescaling layer...")
    # Create new input
    input_shape = (224, 224, 3)
    new_input = layers.Input(shape=input_shape, name="input_fixed")
    
    # We want to skip layer 1 (rescaling) and layer 2 (normalization)
    # The first real layer is stem_conv_pad (layer 3)
    x = new_input
    for i in range(3, len(old_model.layers)):
        x = old_model.layers[i](x)
    
    new_model = Model(inputs=new_input, outputs=x)
    
    print("Saving fixed model...")
    new_model.save(fixed_model_path)
    print(f"Fixed model saved to {fixed_model_path}")

    # Verify with a test prediction
    img_array = np.random.rand(1, 224, 224, 3).astype(np.float32)
    pred_old = old_model.predict(img_array / 255.0, verbose=0)
    pred_new = new_model.predict(img_array, verbose=0)
    
    print(f"Old model (with 1/255 input): {np.max(pred_old):.4f}")
    print(f"New model (with [0,1] input): {np.max(pred_new):.4f}")
    
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Error: {e}")
