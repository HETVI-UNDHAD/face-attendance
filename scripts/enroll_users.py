import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from backend.db import save_user_embedding
import face_recognition
import numpy as np


# Use the dataset folder where auto_capture.py saved images
DATA_DIR = "./dataset"  # each subfolder = person name

def enroll_from_folder():
    for person in os.listdir(DATA_DIR):
        person_dir = os.path.join(DATA_DIR, person)
        if not os.path.isdir(person_dir):
            continue
        embeddings = []
        for img_name in os.listdir(person_dir):
            path = os.path.join(person_dir, img_name)
            try:
                image = face_recognition.load_image_file(path)
                boxes = face_recognition.face_locations(image)
                if not boxes:
                    print(f"No face found in {img_name}")
                    continue
                encs = face_recognition.face_encodings(image, boxes)
                if encs:
                    embeddings.append(encs[0])
            except Exception as e:
                print(f"Error processing {img_name}: {e}")
        if embeddings:
            avg_emb = np.mean(embeddings, axis=0)
            save_user_embedding(person, avg_emb)
            print(f"✅ Enrolled {person} with {len(embeddings)} images")
        else:
            print(f"⚠️ No embeddings found for {person}")

if __name__ == "__main__":
    print("Starting enrollment...")
    enroll_from_folder()
    print("Done.")
