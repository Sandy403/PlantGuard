"""
Convert plant_disease_model.h5 → ONNX for Triton Inference Server.
Output: triton_models/plant_disease/1/model.onnx
"""
import os
import sys
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H5_MODEL     = os.path.join(PROJECT_ROOT, "backend", "models", "plant_disease_model.h5")
ONNX_OUT     = os.path.join(PROJECT_ROOT, "triton_models", "plant_disease", "1", "model.onnx")

print(f"[1/4] Loading Keras model from {H5_MODEL}")
import tensorflow as tf
model = tf.keras.models.load_model(H5_MODEL, compile=False)
print(f"      Input  shape : {model.input_shape}")
print(f"      Output shape : {model.output_shape}")
n_classes = model.output_shape[-1]
assert n_classes == 15, f"Expected 15 classes, got {n_classes}"

print(f"[2/4] Running smoke-test inference ...")
dummy = np.random.rand(1, 224, 224, 3).astype(np.float32)
out   = model.predict(dummy, verbose=0)
print(f"      Output: shape={out.shape}, sum={out.sum():.4f}")
assert out.shape == (1, 15), f"Unexpected output shape: {out.shape}"

print(f"[3/4] Converting to ONNX (tf2onnx) ...")
import tf2onnx, onnx
spec       = (tf.TensorSpec((1, 224, 224, 3), tf.float32, name="input_1"),)
onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
onnx.save(onnx_model, ONNX_OUT)
size_mb = os.path.getsize(ONNX_OUT) / 1_048_576
print(f"      Saved {size_mb:.1f} MB -> {ONNX_OUT}")

print(f"[4/4] Verifying ONNX model ...")
import onnxruntime as ort
sess     = ort.InferenceSession(ONNX_OUT, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name
result   = sess.run([out_name], {inp_name: dummy})[0]
print(f"      ONNX output shape : {result.shape}")
print(f"      Top class index   : {np.argmax(result)}")
assert result.shape == (1, 15), f"ONNX output shape mismatch: {result.shape}"

print("\n[OK] Conversion complete.  model.onnx is ready for Triton.")
print(f"    Triton model dir : {os.path.dirname(ONNX_OUT)}")
