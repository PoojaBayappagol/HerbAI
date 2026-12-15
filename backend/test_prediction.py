
import json
import sys
from pathlib import Path

from services.model_loader import load_model
from services.prediction_service import predict_plant
from utils.preprocessing import preprocess_image

BASE_DIR = Path(__file__).resolve().parent
CLASS_FILE = BASE_DIR / "models" / "class_names.json"

model = load_model()

with open(CLASS_FILE, "r", encoding="utf-8") as file:
    class_data = json.load(file)

class_names = class_data["class_names"]

if len(sys.argv) > 1:
    image_path = sys.argv[1].strip().replace('"', '')
else:
    image_path = input("Enter plant image path: ").strip().replace('"', '')

image_tensor = preprocess_image(image_path)

result = predict_plant(model, image_tensor, class_names, top_k=5)

print("\nPrediction Result:")
if result["is_uncertain"]:
    print(
        f"UNCERTAIN: Top prediction {result['plant_name']} "
        f"({result['confidence']} %) is below the {result['confidence_threshold']} % threshold. "
        "The image may be out-of-distribution, ambiguous, or poorly captured."
    )
else:
    print("Plant Name:", result["plant_name"])
    print("Confidence:", result["confidence"], "%")

print("\nTop 5 Predictions:")
for item in result["top_predictions"]:
    print(item["plant_name"], "-", item["confidence"], "%")
