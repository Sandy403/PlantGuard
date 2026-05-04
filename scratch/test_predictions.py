import requests
import os
import json

base_url = "http://localhost:8000/api/predict"

images = [
    r"D:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\data\PlantVillage\Pepper__bell___Bacterial_spot\0022d6b7-d47c-4ee2-ae9a-392a53f48647___JR_B.Spot 8964.JPG",
    r"D:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\data\PlantVillage\Tomato_Bacterial_spot\00416648-be6e-4bd4-bc8d-82f43f8a7240___GCREC_Bact.Sp 3110.JPG",
    r"D:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\data\PlantVillage\Tomato_Septoria_leaf_spot\002533c1-722b-44e5-9d2e-91f7747b2543___Keller.St_CG 1831.JPG"
]

def test_prediction(image_path):
    print(f"\nTesting image: {os.path.basename(image_path)}")
    if not os.path.exists(image_path):
        print(f"Error: File {image_path} not found")
        return

    with open(image_path, 'rb') as f:
        files = {'image': (os.path.basename(image_path), f, 'image/jpeg')}
        try:
            response = requests.post(base_url, files=files)
            if response.status_code == 200:
                print("Response:")
                print(json.dumps(response.json(), indent=2))
            else:
                print(f"Error {response.status_code}: {response.text}")
        except Exception as e:
            print(f"Request failed: {e}")

for img in images:
    test_prediction(img)
