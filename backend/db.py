from datetime import datetime
from pymongo import MongoClient, ASCENDING
import numpy as np
from werkzeug.security import generate_password_hash

# ----------------------------
# Connect to MongoDB (direct string)
# ----------------------------
client = MongoClient(
    "mongodb+srv://moniii0140_db_user:MySecret123@cluster0.cst0qui.mongodb.net/?appName=Cluster0"
)
db = client["attendance_db"]

# Collections
users_col = db["users"]
attendance_col = db["attendance"]

# ----------------------------
# Get DB (for app.py)
# ----------------------------
def get_db():
    return db

# ----------------------------
# Save user embedding (student or teacher)
# ----------------------------
def save_user_embedding(name, embedding, email=None, role="student", password_hash=None):
    """
    Save or update a user's face embedding in the users collection.
    Embedding is stored as a list (MongoDB cannot store numpy arrays).
    Role can be 'student' or 'teacher'.
    """
    embedding_list = embedding.tolist() if embedding is not None else []
    update_data = {
        "name": name,
        "email": email,
        "embedding": embedding_list,
        "role": role
    }
    if password_hash:
        update_data["password_hash"] = password_hash

    users_col.update_one({"email": email}, {"$set": update_data}, upsert=True)

# ----------------------------
# Create teacher account (with hashed password)
# ----------------------------
def create_teacher(name, email, raw_password):
    """
    Create or update a teacher account with a hashed password.
    No face embedding required for teachers.
    """
    password_hash = generate_password_hash(raw_password)
    update_data = {
        "name": name,
        "email": email,
        "role": "teacher",
        "password_hash": password_hash,
        "embedding": []  # teachers don't need embeddings
    }
    users_col.update_one({"email": email}, {"$set": update_data}, upsert=True)

# ----------------------------
# Get user by email
# ----------------------------
def get_user_by_email(email):
    return users_col.find_one({"email": email})

# ----------------------------
# Get attendance by date
# ----------------------------
def get_attendance_by_date(date_str):
    return list(attendance_col.find({"date": date_str}, {"_id": 0}))

# ----------------------------
# Update attendance
# ----------------------------
def update_attendance(email, date_str, status, teacher_email=None, reason=""):
    attendance_col.update_one(
        {"email": email, "date": date_str},
        {"$set": {
            "status": status,
            "approved_by": teacher_email,
            "reason": reason
        }}
    )

# ----------------------------
# Get all user embeddings
# ----------------------------
def get_all_user_embeddings():
    """
    Fetch all user embeddings from the database.
    Convert stored lists back to numpy arrays for recognition.
    Skip invalid or empty embeddings.
    """
    users = list(users_col.find({}, {"_id": 0}))
    valid_users = []
    for user in users:
        if "embedding" in user and len(user["embedding"]) == 128:
            user["embedding"] = np.array(user["embedding"])
            valid_users.append(user)
    return valid_users

# ----------------------------
# Mark attendance
# ----------------------------
def mark_attendance(name, email=None, status="Present", camera_id="classroom_cam_1"):
    """
    Mark attendance for a user. Only one entry per user per day.
    Default status = 'Present'. Teacher can override later.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    existing = attendance_col.find_one({"email": email, "date": today})
    if not existing:
        attendance_col.insert_one({
            "name": name,
            "email": email,
            "date": today,
            "time": datetime.now().strftime("%H:%M:%S"),
            "status": status,
            "camera_id": camera_id,
            "approved_by": None,
            "reason": ""
        })

# ----------------------------
# Init indexes
# ----------------------------
def init_indexes():
    users_col.create_index([("email", ASCENDING)], unique=True)
    users_col.create_index([("role", ASCENDING)])
    attendance_col.create_index([("email", ASCENDING), ("date", ASCENDING)])
    attendance_col.create_index([("date", ASCENDING)])
