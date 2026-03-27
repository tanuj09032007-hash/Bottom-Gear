"""
ADAS System — FastAPI WebSocket Backend
Serves the browser frontend and streams depth + detection data via WebSocket.
"""

import asyncio
import base64
import json
import os
import sys
import time
import threading

import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import tempfile

# ─── Path Setup ────────────────────────────────────────────────────────────────
# Ensure project1/ is on sys.path so we can import sibling modules
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from video_input import VideoInput
from depth_model import DepthModel
from object_detector import ObjectDetector
from object_tracker import ObjectTracker
from utils import normalize_depth_map, get_depth_stats, classify_collision_risk
import audio_analyzer

# ─── CPU Optimization ──────────────────────────────────────────────────────────
if not torch.cuda.is_available():
    torch.set_num_threads(4)
else:
    torch.backends.cudnn.benchmark = True

# ─── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="ADAS Perception System")

# Serve frontend static files
FRONTEND_DIR = os.path.join(PROJECT_DIR, "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# ─── Global Model State ────────────────────────────────────────────────────────
print("=" * 60)
print("  ADAS Perception System — Starting Up")
print("=" * 60)

print("\n[1/2] Loading Depth Anything V2 (vits)...")
depth_model = DepthModel(
    model_type='vits',
    checkpoint_path='checkpoints/depth_anything_v2_vits.pth'
)
print(f"  [OK] Depth model loaded on {depth_model.device.upper()}")

print("\n[2/2] Loading YOLOv8n...")
object_detector = ObjectDetector(model_name='yolov8n.pt', confidence_threshold=0.4)
print("  [OK] Object detector loaded")

print("\n" + "=" * 60)
print("  All models ready. Open http://localhost:8000 in your browser.")
print("=" * 60 + "\n")


# ─── Audio Analysis Endpoint ───────────────────────────────────────────────────────
AUDIO_TIMEOUT = 30  # seconds — max time for audio analysis

@app.post("/api/analyze-audio")
async def analyze_audio(file: UploadFile = File(...)):
    """Accept an uploaded audio/video file and return Doppler analysis JSON."""
    suffix = ".wav"
    if file.filename:
        ext = file.filename.rsplit(".", 1)[-1].lower()
        if ext in ("mp4", "wav", "mp3", "m4a", "ogg", "flac"):
            suffix = f".{ext}"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    loop = asyncio.get_event_loop()

    try:
        # Run CPU-heavy analysis in a thread pool so it doesn't block the event loop
        result = await asyncio.wait_for(
            loop.run_in_executor(None, audio_analyzer.analyze, tmp_path),
            timeout=AUDIO_TIMEOUT
        )
        return result
    except asyncio.TimeoutError:
        return {"error": f"Audio analysis timed out after {AUDIO_TIMEOUT}s. Try a shorter clip."}
    except Exception as e:
        return {"error": str(e)}
    finally:
        import os as _os
        try:
            _os.unlink(tmp_path)
        except OSError:
            pass


# ─── WebSocket Endpoint ────────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("[WS] Client connected")

    video_input = None
    running = False
    loop = asyncio.get_event_loop()

    try:
        while True:
            # Wait for a command from the client
            raw = await ws.receive_text()
            msg = json.loads(raw)
            action = msg.get("action", "")

            # ── Stop ────────────────────────────────────────────────────
            if action == "stop":
                running = False
                if video_input:
                    video_input.release()
                    video_input = None
                await ws.send_json({"type": "status", "message": "Stopped"})
                continue

            # ── Start / Set Source ───────────────────────────────────────
            if action == "start":
                # Tear down previous source if any
                if video_input:
                    video_input.release()
                    video_input = None

                source = msg.get("source", "").strip()
                if source.lower() in ("", "webcam", "0"):
                    source = ""  # VideoInput treats empty as webcam

                try:
                    video_input = VideoInput(source)
                except Exception as e:
                    await ws.send_json({"type": "error", "message": str(e)})
                    continue

                running = True
                await ws.send_json({"type": "status", "message": "Streaming..."})

                # ── Processing Loop ─────────────────────────────────────
                frame_count = 0
                start_time = time.time()
                tracker = ObjectTracker(frame_width=512)

                while running:
                    ret, frame = video_input.read_frame()
                    if not ret:
                        # For video files, loop back to start
                        if source:
                            video_input.release()
                            video_input = VideoInput(source)
                            continue
                        else:
                            await ws.send_json({"type": "status", "message": "Stream ended"})
                            running = False
                            break

                    frame_count += 1

                    # Skip every other frame for performance
                    if frame_count % 2 != 0:
                        continue

                    # Resize for performance
                    frame = cv2.resize(frame, (512, 288))
                    now = time.time()

                    # ── Depth Inference ──────────────────────────────────
                    with torch.no_grad():
                        depth_map = depth_model.predict(frame)

                    depth_vis = normalize_depth_map(depth_map)
                    stats = get_depth_stats(depth_map)
                    risk = classify_collision_risk(stats["center_depth"])

                    # ── Object Detection + Dynamic Distance ──────────────
                    scale = tracker.get_scale_factor()
                    focal = tracker.focal_length
                    detections = object_detector.detect(frame)
                    detections = object_detector.get_object_distances(
                        detections, depth_map, scale_factor=scale,
                        focal_length=focal
                    )

                    # ── Tracking + Velocity + TTC ────────────────────────
                    detections = tracker.update(detections, frame_count)

                    # Strip internal fields from payload
                    for det in detections:
                        det.pop('raw_depth', None)
                        det.pop('pinhole_distance', None)

                    # ── FPS ──────────────────────────────────────────────
                    elapsed = now - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0.0

                    # ── Render Zone Guides ───────────────────────────────
                    height, width = frame.shape[:2]
                    left_bound = int(0.3 * width)
                    right_bound = int(0.7 * width)
                    overlay = frame.copy()
                    cv2.line(overlay, (left_bound, 0), (left_bound, height), (255, 255, 255), 1)
                    cv2.line(overlay, (right_bound, 0), (right_bound, height), (255, 255, 255), 1)
                    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

                    # ── Encode Images ────────────────────────────────────
                    _, frame_jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    frame_b64 = base64.b64encode(frame_jpg.tobytes()).decode('utf-8')

                    _, depth_jpg = cv2.imencode('.jpg', depth_vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    depth_b64 = base64.b64encode(depth_jpg.tobytes()).decode('utf-8')

                    # ── Convert depth stats to meters (dynamic scale) ────
                    def depth_to_meters(relative):
                        return float(round(relative * scale + 0.5, 1))

                    # ── Global collision warning ─────────────────────────
                    warning_level, warning_ttc = tracker.get_global_warning()

                    # ── Send Payload ─────────────────────────────────────
                    payload = {
                        "type": "frame",
                        "image": frame_b64,
                        "depth_image": depth_b64,
                        "depth_stats": {
                            "average_depth": depth_to_meters(stats["average_depth"]),
                            "closest_object": depth_to_meters(stats["closest_object"]),
                            "farthest_object": depth_to_meters(stats["farthest_object"]),
                            "center_depth": depth_to_meters(stats["center_depth"]),
                            "depth_variance": float(round(float(stats["depth_variance"]), 4)),
                        },
                        "collision_risk": risk,
                        "collision_warning": warning_level,
                        "collision_ttc": warning_ttc,
                        "detections": detections,
                        "fps": float(round(fps, 1)),
                        "calibration_factor": tracker.get_scale_factor(),
                    }

                    await ws.send_json(payload)

                    # Small yield to keep the event loop responsive
                    await asyncio.sleep(0.01)

                    # Check for incoming stop message (non-blocking)
                    try:
                        raw = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                        cmd = json.loads(raw)
                        if cmd.get("action") == "stop":
                            running = False
                            if video_input:
                                video_input.release()
                                video_input = None
                            await ws.send_json({"type": "status", "message": "Stopped"})
                    except asyncio.TimeoutError:
                        pass

    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[WS] Error: {e}")
    finally:
        if video_input:
            video_input.release()
        print("[WS] Connection closed")
