
from services.database import client, db, test_connection

try:
    if not test_connection():
        raise ConnectionError("Could not connect to MongoDB.")

    print("Database name:", db.name)
    print("Collections:", db.list_collection_names())
finally:
    client.close()
