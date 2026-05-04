import h5py
import json
import tensorflow as tf
from tensorflow.keras.models import model_from_json, Model
from tensorflow.keras import layers
import numpy as np

model_path = r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend\models\plant_disease_model.h5"
fixed_model_path = r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend\models\plant_disease_model_fixed.h5"

try:
    print("Opening model file...")
    with h5py.File(model_path, 'r') as f:
        model_config_str = f.attrs['model_config']
        if isinstance(model_config_str, bytes):
            model_config_str = model_config_str.decode('utf-8')
        model_config = json.loads(model_config_str)

    # Modify config
    layers_config = model_config['config']['layers']
    
    # Find indices
    rescale_idx = -1
    norm_idx = -1
    stem_pad_idx = -1
    
    for i, l in enumerate(layers_config):
        if l['name'] == 'rescaling': rescale_idx = i
        if l['name'] == 'normalization': norm_idx = i
        if l['name'] == 'stem_conv_pad': stem_pad_idx = i
    
    print(f"Indices: rescale={rescale_idx}, norm={norm_idx}, stem_pad={stem_pad_idx}")
    
    # Point stem_conv_pad to input_1
    layers_config[stem_pad_idx]['inbound_nodes'] = [[["input_1", 0, 0, {}]]]
    
    # Remove rescaling and normalization
    # Remove in reverse order to keep indices valid
    new_layers = []
    for i, l in enumerate(layers_config):
        if i != rescale_idx and i != norm_idx:
            new_layers.append(l)
    
    model_config['config']['layers'] = new_layers
    
    print("Creating new model from modified config...")
    new_model = tf.keras.models.model_from_json(json.dumps(model_config))
    
    print("Loading weights from original model...")
    old_model = tf.keras.models.load_model(model_path, compile=False)
    
    # Copy weights for matching layers
    for layer in new_model.layers:
        try:
            old_layer = old_model.get_layer(layer.name)
            layer.set_weights(old_layer.get_weights())
        except Exception as e:
            print(f"Skipping weights for {layer.name}: {e}")
            
    print("Saving fixed model...")
    new_model.save(fixed_model_path)
    print(f"Fixed model saved to {fixed_model_path}")
    
    # Verify
    img_array = np.random.rand(1, 224, 224, 3).astype(np.float32)
    # The new model expects [0, 1] input directly
    pred_new = new_model.predict(img_array, verbose=0)
    print(f"New model prediction max: {np.max(pred_new):.4f}")

except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Error: {e}")
