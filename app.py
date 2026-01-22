from flask import Flask, render_template, Response
import cv2

app = Flask(__name__)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Camera
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Variables for tracking attention
face_visible_frames = 0
total_frames = 0

def generate_frames():
    global face_visible_frames, total_frames

    while True:
        success, frame = camera.read()
        if not success:
            break

        total_frames += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        participant_count = len(faces)

        # Draw green face boxes
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Update counters if face detected
        if participant_count > 0:
            face_visible_frames += 1

        # --- Scores (dummy logic for now) ---
        face_score = int((face_visible_frames / max(1, total_frames)) * 100)
        eye_score = 78
        head_score = 72
        overall = int((face_score + eye_score + head_score) / 3)
        status = "ATTENTIVE" if overall >= 70 else "NOT ATTENTIVE"

        # --- Draw black panel ---
        cv2.rectangle(frame, (10, 10), (420, 260), (0, 0, 0), -1)

        # --- Student Engagement Report ---
        cv2.putText(frame, "Student Engagement Report", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.putText(frame, f'Face Detected Time: {face_score}%', (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Eye Contact Score: {eye_score}%', (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Head Stability Score: {head_score}%', (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f'Overall Attention Level: {overall}%', (20, 185),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(frame, f'Status: {status}', (20, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)