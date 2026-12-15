import os
from dotenv import load_dotenv

load_dotenv()

from flask import Flask, jsonify
from flask_cors import CORS
from config import Config
from routes.prediction import prediction_bp
from services.database import test_connection

app = Flask(__name__)

app.config.from_object(Config)

allowed_origins = [
    "http://localhost:5173",
    "http://localhost:4173"
]

frontend_url = os.getenv("FRONTEND_URL")

if frontend_url:
    allowed_origins.append(frontend_url.rstrip("/"))

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": allowed_origins
        }
    },
)

# Create upload directories
app.config["UPLOAD_FOLDER"].mkdir(
    parents=True,
    exist_ok=True,
)

app.config["GRADCAM_FOLDER"].mkdir(
    parents=True,
    exist_ok=True,
)

app.register_blueprint(prediction_bp)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "message": "Welcome to HerbAI Backend API",
    })


@app.route("/api/health", methods=["GET"])
def health():
    db_connected = test_connection()

    return jsonify({
        "success": db_connected,
        "application": "HerbAI",
        "status": "Running" if db_connected else "Degraded",
        "model_status": "Loaded",
        "database_status": "Connected" if db_connected else "Disconnected",
    }), 200 if db_connected else 503


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001)),
        debug=False
    )