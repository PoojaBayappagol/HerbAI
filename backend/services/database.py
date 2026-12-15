
from pymongo import ASCENDING, MongoClient
from pymongo.errors import PyMongoError
from config import Config

if not Config.MONGO_URI:
    raise ValueError(
        "MONGO_URI is not set. Add MONGO_URI to HerbAI/backend/.env."
    )

client = MongoClient(
    Config.MONGO_URI,
    serverSelectionTimeoutMS=10000
)

db = client[Config.MONGO_DB_NAME]

predictions_collection = db["predictions"]


def ensure_prediction_indexes():
    """Ensure a unique MongoDB index exists on plant_name."""
    return predictions_collection.create_index(
        [("plant_name", ASCENDING)],
        unique=True
    )


def test_connection():
    try:
        client.admin.command("ping")
        print(f"MongoDB connected successfully! Database: {db.name}")
        return True
    except PyMongoError as error:
        print("MongoDB connection failed:", error)
        return False
