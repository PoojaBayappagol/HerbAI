
import json
from pathlib import Path
from datetime import datetime, timezone

from flask import Blueprint, request, jsonify
from pymongo.errors import DuplicateKeyError, PyMongoError
from werkzeug.utils import secure_filename

from services.model_loader import load_model
from services.prediction_service import predict_plant
from services.database import ensure_prediction_indexes, predictions_collection
from utils.preprocessing import preprocess_image

prediction_bp = Blueprint("prediction", __name__)

BASE_DIR = Path(__file__).resolve().parent.parent
CLASS_FILE = BASE_DIR / "models" / "class_names.json"

model = load_model()

with open(CLASS_FILE, "r", encoding="utf-8") as file:
    class_data = json.load(file)

class_names = class_data["class_names"]

try:
    ensure_prediction_indexes()
except PyMongoError as index_error:
    print("Warning: Could not verify MongoDB prediction index:", index_error)


def _upsert_prediction(plant_name, confidence, image_filename):
    """Insert a new plant prediction or atomically increment its count."""
    now = datetime.now(timezone.utc)
    update_doc = {
        "$inc": {"count": 1},
        "$set": {
            "confidence": confidence,
            "image_filename": image_filename,
            "updated_at": now,
        },
        "$setOnInsert": {
            "plant_name": plant_name,
            "created_at": now,
        },
    }

    try:
        update_result = predictions_collection.update_one(
            {"plant_name": plant_name},
            update_doc,
            upsert=True,
        )
    except DuplicateKeyError:
        # Retry once if a concurrent request inserted the same plant_name first.
        update_result = predictions_collection.update_one(
            {"plant_name": plant_name},
            update_doc,
            upsert=True,
        )

    saved_doc = predictions_collection.find_one({"plant_name": plant_name})
    if saved_doc is None:
        raise RuntimeError(
            f"Failed to retrieve persisted prediction for '{plant_name}'."
        )

    is_new = update_result.upserted_id is not None
    return saved_doc, is_new


@prediction_bp.route("/api/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "Please upload an image"
        }), 400

    try:
        image_file = request.files["image"]

        if not image_file or not image_file.filename:
            return jsonify({
                "success": False,
                "error": "No image selected"
            }), 400

        image_filename = secure_filename(image_file.filename) or image_file.filename

        image_tensor = preprocess_image(image_file)

        result = predict_plant(
            model,
            image_tensor,
            class_names
        )

        saved_doc, is_new = _upsert_prediction(
            result["plant_name"],
            result["confidence"],
            image_filename,
        )

        message = (
            "Prediction saved successfully"
            if is_new
            else "Prediction count updated successfully"
        )

        return jsonify({
            "success": True,
            "prediction": result,
            "database_id": str(saved_doc["_id"]),
            "count": int(saved_doc.get("count", 1)),
            "message": message,
        })

    except PyMongoError as db_error:
        return jsonify({
            "success": False,
            "error": f"Database error while saving prediction: {db_error}"
        }), 500
    except Exception as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 500
