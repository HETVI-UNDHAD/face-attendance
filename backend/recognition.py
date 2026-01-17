# backend/recognition.py
import cv2
import face_recognition
import numpy as np
from backend.db import get_all_embeddings, mark_attendance  # include mark_attendance

def process_frame(frame):
    # Convert frame to RGB (face_recognition expects RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces and encodings
    boxes = face_recognition.face_locations(rgb_frame)
    encodings = face_recognition.face_encodings(rgb_frame, boxes)

    # Load known users from DB
    known_users = get_all_embeddings()  # [{ "name": "Hetvi", "embedding": np.array([...]), "email": "..." }]

    results = []
    for (top, right, bottom, left), encoding in zip(boxes, encodings):
        name = "Unknown"
        min_dist = 0.5  # threshold for recognition

        for user in known_users:
            match = face_recognition.compare_faces([user["embedding"]], encoding, tolerance=0.5)
            dist = face_recognition.face_distance([user["embedding"]], encoding)[0]
            if match[0] and dist < min_dist:
                name = user["name"]
                min_dist = dist

                # ✅ Mark attendance when recognized
                mark_attendance(name, email=user.get("email"))

        results.append({"box": (top, right, bottom, left), "name": name})

    return results
