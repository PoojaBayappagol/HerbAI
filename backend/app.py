
from dotenv import load_dotenv

load_dotenv()

from flask import Flask, jsonify
from flask_cors import CORS
from config import Config
from routes.prediction import prediction_bp
from services.database import test_connection

app = Flask(__name__)

app.config.from_object(Config)

# Allow React development server
CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                "http://localhost:5173",
                "http://localhost:4173"
            ]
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
        "success": True,
        "application": "HerbAI",
        "status": "Running",
        "model_status": "Loaded",
        "database_status": "Connected" if db_connected else "Disconnected",
    })


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True,
    )