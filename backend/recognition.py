# backend/recognition.py
import face_recognition
import cv2

def process_frame(frame):
    # Convert frame from BGR (OpenCV) to RGB (face_recognition)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect face locations
    boxes = face_recognition.face_locations(rgb_frame)

    # Encode faces
    encodings = face_recognition.face_encodings(rgb_frame, boxes)

    results = []
    for (top, right, bottom, left), encoding in zip(boxes, encodings):
        # For now, just return "Unknown" name
        results.append({
            "box": (top, right, bottom, left),
            "name": "Unknown"
        })

    return results
