import requests
import numpy as np
import json

def test_triton():
    print("Testing prediction through Triton...")
    
    # Create dummy input data matching our model shape
    dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
    
    # Prepare Triton inference request payload
    payload = {
        "inputs": [
            {
                "name": "input_1",
                "shape": [1, 224, 224, 3],
                "datatype": "FP32",
                "data": dummy_input.flatten().tolist()
            }
        ],
        "outputs": [
            {
                "name": "dense_1"
            }
        ]
    }
    
    # Send request
    url = "http://localhost:8900/v2/models/plant_disease/infer"
    response = requests.post(url, json=payload)
    
    if response.status_code == 200:
        result = response.json()
        output_data = np.array(result["outputs"][0]["data"]).reshape(result["outputs"][0]["shape"])
        print("\n[OK] Successfully got prediction from Triton!")
        print(f"Output shape: {output_data.shape}")
        print(f"Predicted class index: {np.argmax(output_data)}")
        print(f"Probabilities (first 5): {output_data[0][:5]}")
    else:
        print("\n[ERROR] Failed to get prediction")
        print(f"Status code: {response.status_code}")
        print(f"Response: {response.text}")

if __name__ == "__main__":
    test_triton()
