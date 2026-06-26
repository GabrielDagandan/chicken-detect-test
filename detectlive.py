from flask import Flask, request, send_file
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import io

app = Flask(__name__)
CORS(app)
model = YOLO("best.pt")

@app.route("/detect", methods=["POST"])
def detect():
    print("Frame received!")  # add this
    file = request.files["frame"]
    img = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(img, cv2.IMREAD_COLOR)

    results = model(frame, imgsz=640, conf=0.5)
    annotated = results[0].plot()

    _, buffer = cv2.imencode(".jpg", annotated)
    return send_file(io.BytesIO(buffer), mimetype="image/jpeg")

if __name__ == "__main__":
    app.run(port=5000)