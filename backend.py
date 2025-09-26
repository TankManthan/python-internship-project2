import asyncio
import websockets
import json
import cv2
import numpy as np
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import threading
import random
from fastapi import UploadFile, File
import io
from PIL import Image


# ----------------------------
# CONFIGURATION
# ----------------------------
WS_PORT = 8000
FETCH_INTERVAL = 5  # seconds
app = FastAPI()

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Webcam Capture
# ----------------------------
cap = cv2.VideoCapture(0)

def gen_frames():
    """Generator that yields JPEG frames from webcam."""
    while True:
        success, frame = cap.read()
        if not success:
            break
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

@app.get("/video")
def video_feed():
    """HTTP MJPEG video stream for frontend <img> tag."""
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

# ----------------------------
# Analysis Function
# ----------------------------
def analyze_frame(frame, prev_frame=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 🌞 Sun detection → brightness %
    brightness = np.mean(gray)
    sun_index = round((brightness / 255) * 100, 1)

    # 💧 Wetness detection → contrast %
    contrast = np.std(gray)
    wetness_index = round(min((contrast / 128) * 100, 100), 1)

    # 💨 Wind detection → motion %
    wind_index = 0
    if prev_frame is not None:
        diff = cv2.absdiff(prev_frame, gray)
        motion = np.sum(diff) / diff.size
        wind_index = round(min((motion / 50) * 100, 100), 1)

    # 🌡 Simulated environmental parameters
    temperature = round(random.uniform(15, 40), 1)  # °C
    humidity = round(random.uniform(20, 90), 1)     # %
    visibility = round(100 - wetness_index, 1)      # inverse of wetness
    noise = round(random.uniform(30, 90), 1)        # dB

    # 🏡 Comfort Index (simple heuristic)
    comfort_score = (
        (100 - abs(25 - temperature) * 2) +   # ideal temp ~25°C
        (100 - abs(50 - humidity)) +          # ideal humidity ~50%
        (100 - wind_index) +
        (sun_index if sun_index < 80 else 100 - sun_index) +
        (100 - wetness_index)
    ) / 5
    comfort_label = "Comfortable"
    if comfort_score < 50:
        comfort_label = "Uncomfortable"
    if comfort_score < 30:
        comfort_label = "Extreme"

    return {
        "sun": {"label": "Sunny" if sun_index > 50 else "Shadowed", "index": sun_index, "unit": "%"},
        "wetness": {"label": "Wet" if wetness_index > 50 else "Dry", "index": wetness_index, "unit": "%"},
        "wind": {"label": "Windy" if wind_index > 30 else "Calm", "index": wind_index, "unit": "%"},
        "temperature": {"label": f"{temperature} °C", "index": temperature, "unit": "°C"},
        "humidity": {"label": f"{humidity} %", "index": humidity, "unit": "%"},
        "visibility": {"label": f"{visibility} %", "index": visibility, "unit": "%"},
        "noise": {"label": f"{noise} dB", "index": noise, "unit": "dB"},
        "comfort": {"label": comfort_label, "index": round(comfort_score, 1), "unit": "%"}
    }
    

@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    """Accept an uploaded image, analyze it, return weather JSON."""
    contents = await file.read()
    np_img = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    if frame is None:
        return {"error": "Invalid image"}

    result = analyze_frame(frame)

    return {
        "source": f"Uploaded: {file.filename}",
        **result,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

# ----------------------------
# WebSocket Server
# ----------------------------
connected_clients = set()
prev_gray = None

async def ws_handler(websocket):
    global prev_gray
    connected_clients.add(websocket)
    print(f"Client connected: {websocket.remote_address}")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = analyze_frame(frame, prev_gray)
            prev_gray = gray

            data = {
                "source": "My Webcam",
                **result,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

            await websocket.send(json.dumps(data))
            await asyncio.sleep(FETCH_INTERVAL)
    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected")
    finally:
        connected_clients.remove(websocket)

async def start_ws():
    server = await websockets.serve(ws_handler, "localhost", WS_PORT)
    print(f"✅ WebSocket server running at ws://localhost:{WS_PORT}")
    await server.wait_closed()

# ----------------------------
# MAIN
# ----------------------------
async def main():
    await asyncio.gather(start_ws())

if __name__ == "__main__":
    # Run FastAPI in a thread
    def run_fastapi():
        uvicorn.run(app, host="0.0.0.0", port=5000)

    t = threading.Thread(target=run_fastapi, daemon=True)
    t.start()

    # Run WebSocket loop
    asyncio.run(main())
