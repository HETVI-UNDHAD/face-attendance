from flask import Flask, render_template, Response, request, jsonify, redirect, url_for, session, make_response
from backend.recognition import process_frame
from backend.db import save_user_embedding, get_attendance_by_date, get_user_by_email, update_attendance, get_db
import cv2
import face_recognition
import numpy as np
import os
from werkzeug.security import check_password_hash
from datetime import date, timedelta

# ✅ Absolute paths for templates/static
app = Flask(__name__,
            template_folder="D:/face-attendance/frontend/templates",
            static_folder="D:/face-attendance/frontend/static")

app.secret_key = "change-this-secret"   # ⚠️ use env var in production

# ----------------------------
# Generator for video frames
# ----------------------------
def gen_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break

        results = process_frame(frame)
        for r in results:
            top, right, bottom, left = r['box']
            name = r['name']
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ----------------------------
# Helpers
# ----------------------------
def current_user():
    return session.get("user")

def login_required(role=None):
    def decorator(fn):
        def wrapper(*args, **kwargs):
            user = current_user()
            if not user:
                return redirect(url_for("login"))
            if role and user.get("role") != role:
                return redirect(url_for("login"))
            return fn(*args, **kwargs)
        wrapper.__name__ = fn.__name__
        return wrapper
    return decorator

# ----------------------------
# Routes
# ----------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register')
def register():
    return render_template('register.html')

# ----------------------------
# Login / Logout
# ----------------------------
@app.route('/login', methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    user = get_user_by_email(email)
    if not user:
        return render_template("login.html", error="User not found")

    print("Login attempt:", email, "Role:", user.get("role"))

    # ✅ Teacher must enter password
    if user.get("role") == "teacher":
        password_hash = user.get("password_hash")

        if not password_hash or not (password_hash.startswith("pbkdf2:") or password_hash.startswith("scrypt:")):
            return render_template("login.html", error="Invalid or missing password hash for teacher")

        if not check_password_hash(password_hash, password):
            return render_template("login.html", error="Invalid teacher password")

        session["user"] = {"email": user["email"], "role": "teacher", "name": user["name"]}
        return redirect(url_for("teacher_dashboard"))

    # ✅ Student login without password
    elif user.get("role") == "student":
        session["user"] = {"email": user["email"], "role": "student", "name": user["name"]}
        return redirect(url_for("student_dashboard"))

    return render_template("login.html", error="Invalid role")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ----------------------------
# Teacher Dashboard (day-wise)
# ----------------------------
@app.route("/teacher/dashboard", methods=["GET", "POST"])
@login_required(role="teacher")
def teacher_dashboard():
    if request.method == "POST":
        date_str = request.form.get("date") or date.today().isoformat()
    else:
        date_str = request.args.get("date", date.today().isoformat())

    records = get_attendance_by_date(date_str)
    return render_template("teacher_dashboard.html", records=records, selected_date=date_str)

@app.route("/api/attendance/approve", methods=["POST"])
@login_required(role="teacher")
def approve_attendance():
    email = request.form.get("email")
    date_str = request.form.get("date")
    update_attendance(email, date_str, status="Approved", teacher_email=current_user()["email"])
    return jsonify({"ok": True})

@app.route("/api/attendance/reject", methods=["POST"])
@login_required(role="teacher")
def reject_attendance():
    email = request.form.get("email")
    date_str = request.form.get("date")
    reason = request.form.get("reason", "")
    update_attendance(email, date_str, status="Rejected", teacher_email=current_user()["email"], reason=reason)
    return jsonify({"ok": True})

@app.route("/export.csv")
@login_required(role="teacher")
def export_csv():
    date_str = request.args.get("date", date.today().isoformat())
    records = get_attendance_by_date(date_str)

    lines = ["name,email,status,time,camera_id,reason"]
    for r in records:
        lines.append(f"{r.get('name','')},{r.get('email','')},{r.get('status','')},{r.get('time','')},{r.get('camera_id','')},{r.get('reason','')}")
    csv_data = "\n".join(lines)

    resp = make_response(csv_data)
    resp.headers["Content-Type"] = "text/csv"
    resp.headers["Content-Disposition"] = f"attachment; filename=attendance_{date_str}.csv"
    return resp

# ----------------------------
# Student Dashboard (with Absent fill)
# ----------------------------
@app.route("/student/dashboard")
@login_required(role="student")
def student_dashboard():
    user = current_user()
    db = get_db()

    # ✅ Fetch records for this student
    records = list(db.attendance.find({"email": user["email"]}, {"_id": 0}))
    record_dict = {r["date"]: r for r in records}

    today = date.today()
    all_dates = [today - timedelta(days=i) for i in range(7)]

    final_records = []
    for d in all_dates:
        d_str = d.isoformat()
        if d_str in record_dict:
            final_records.append(record_dict[d_str])
        else:
            # ✅ Don't mark today as Absent
            if d == today:
                final_records.append({
                    "date": d_str,
                    "status": "Pending Scan",
                    "time": "-",
                    "subject": "-",
                    "teacher": "-",
                    "remarks": "Scan to mark attendance"
                })
            else:
                final_records.append({
                    "date": d_str,
                    "status": "Absent",
                    "time": "-",
                    "subject": "-",
                    "teacher": "-",
                    "remarks": "No record"
                })

    print("Final records:", final_records)  # Debugging
    return render_template("student_dashboard.html", records=final_records, student=user)

# ----------------------------
# API: Register new user (student)
# ----------------------------
@app.route('/api/register', methods=['POST'])
def register_user():
    name = request.form.get('name')
    email = request.form.get('email')
    file = request.files.get('image')
    if not name or not email or not file:
        return render_template("register.html", error="name, email and image required")

    image = face_recognition.load_image_file(file)
    boxes = face_recognition.face_locations(image)
    if not boxes:
        return render_template("register.html", error="no face detected")

    encodings = face_recognition.face_encodings(image, boxes)
    embedding = encodings[0]

    save_user_embedding(name, embedding, email=email, role="student")

    dataset_path = os.path.join("dataset", name)
    os.makedirs(dataset_path, exist_ok=True)
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    img_path = os.path.join(dataset_path, f"{name}_1.jpg")
    cv2.imwrite(img_path, img_bgr)

    session["user"] = {"email": email, "role": "student", "name": name}
    return redirect(url_for("student_dashboard"))

# ----------------------------
# API: Attendance
# ----------------------------
@app.route('/api/attendance', methods=['GET'])
def attendance_today():
    date_str = request.args.get("date", date.today().isoformat())
    return jsonify(get_attendance_by_date(date_str))

# ----------------------------
# Run app
# ----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
