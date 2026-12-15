
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

class Config:

    SECRET_KEY = os.getenv(
        "SECRET_KEY",
        "development-only-change-this"
    )

    MONGO_URI = os.getenv("MONGO_URI")
    MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "HerbAI")

    MAX_CONTENT_LENGTH = 10 * 1024 * 1024

    UPLOAD_FOLDER = BASE_DIR / "uploads"

    GRADCAM_FOLDER = UPLOAD_FOLDER / "gradcam"

    MODEL_PATH = (
        BASE_DIR
        / "models"
        / "best_EnsembleFusionNet.pth"
    )

    ALLOWED_EXTENSIONS = {
        "jpg",
        "jpeg",
        "png",
        "webp"
    }
