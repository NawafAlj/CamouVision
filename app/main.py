from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List
import uuid
import base64  
from app.logger import save_event
from app.logger import load_events
from app.threat_engine import ThreatEngine
import tensorflow as tf
import cv2
import numpy as np
from ultralytics import YOLO
from app.tracker import SimpleTracker
import os
from fastapi.responses import FileResponse
import tempfile



# ======================
# LOAD MODELS (step 4)
# ======================
print("Loading YOLO Weapon Model...")
weapon_model = YOLO("models/weapon.pt")
print("✓ Weapon model loaded.")

print("Loading YOLO Drone Model...")
drone_model = YOLO("models/drone_yolo.pt")
print("✓ Drone model loaded.")

print("Loading Soldier Segmentation Model (.h5)...")
seg_model = tf.keras.models.load_model("models/resnet_finetuned_best.h5", compile=False)
print("✓ Soldier segmentation model loaded.")


engine = ThreatEngine()
tracker = SimpleTracker()


def run_weapon_detector(img_bgr):
    """
    Runs the YOLO weapon detector on a BGR image.
    Returns: list of dicts [ {trackless detections} ]
    """
    results = weapon_model(img_bgr)[0]  # YOLO returns list, take first frame

    dets = []
    for box in results.boxes:
        dets.append({
            "track_id": None,
            "type": "weapon",
            "conf": float(box.conf.cpu().numpy()),
            "bbox": box.xyxy[0].cpu().numpy().tolist()
        })

    return dets

def run_drone_detector(img_bgr):
    """
    Runs the YOLO drone detector.
    Returns list of detections in the unified format.
    """
    results = drone_model(img_bgr)[0]

    dets = []
    for box in results.boxes:
        dets.append({
            "track_id": None,
            "type": "drone",
            "conf": float(box.conf.cpu().numpy()),
            "bbox": box.xyxy[0].cpu().numpy().tolist()
        })

    return dets

def run_soldier_segmentation(img_bgr):
    target_size = (256, 256)
    img_resized = cv2.resize(img_bgr, target_size)

    img_norm = img_resized.astype(np.float32) / 255.0
    inp = np.expand_dims(img_norm, axis=0)

    pred = seg_model.predict(inp)[0]
    mask = pred[:, :, 0]

    binary_mask = (mask > 0.5).astype(np.uint8)

    ratio = np.sum(binary_mask) / binary_mask.size

    soldier_detected = bool(ratio > 0.03)   # <-- FIXED

    confidence = float(np.mean(mask))

    return {
        "mask": mask,
        "binary_mask": binary_mask,
        "soldier_detected": soldier_detected,  # <-- NOW SAFE
        "confidence": confidence
    }


def run_all_detectors(img_bgr):
    """
    Runs soldier segmentation + weapon YOLO + drone YOLO.
    Returns unified list of detections (WITHOUT tracking).
    """
    detections = []

    # 1) Soldier segmentation
    seg = run_soldier_segmentation(img_bgr)
    if seg["soldier_detected"]:
        detections.append({
            "track_id": None,          # will be assigned later
            "type": "soldier",
            "conf": seg["confidence"],
            "bbox": None,              # segmentation doesn’t provide a box yet
            "mask": seg["binary_mask"] # keep for possible overlay
        })

    # 2) Weapon detection
    weapon_dets = run_weapon_detector(img_bgr)
    detections.extend(weapon_dets)

    # 3) Drone detection
    drone_dets = run_drone_detector(img_bgr)
    detections.extend(drone_dets)

    return detections


def read_image_from_upload(data: bytes) -> np.ndarray:
    """Decode raw bytes from UploadFile into a BGR OpenCV image."""
    img_array = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img


def encode_image_to_base64(img_bgr: np.ndarray) -> str:
    """Encode a BGR image as PNG base64 string."""
    success, buffer = cv2.imencode(".png", img_bgr)
    if not success:
        raise RuntimeError("Failed to encode image to PNG.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def build_overlays(img_bgr: np.ndarray, detections: List[dict]) -> dict:
    """
    Build:
      - boxed overlay with rectangles on weapon/drone boxes
      - soldier heatmap overlay if soldier mask is available
    Returns dict with optional keys: original, boxed, heatmap (BGR images).
    """
    h, w = img_bgr.shape[:2]

    # 1) Original image
    original = img_bgr.copy()

    # 2) Boxed overlay
    boxed = img_bgr.copy()
    for d in detections:
        bbox = d.get("bbox")
        if bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(boxed, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # 3) Soldier heatmap (if any soldier detection with 'mask')
    heatmap_overlay = None
    for d in detections:
        if d.get("type") == "soldier" and "mask" in d:
            mask = d["mask"]  # 256x256
            # Resize mask to image size
            mask_resized = cv2.resize(mask, (w, h))
            mask_norm = cv2.normalize(
                mask_resized, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)
            heatmap = cv2.applyColorMap(mask_norm, cv2.COLORMAP_JET)
            heatmap_overlay = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0.0)
            break  # only first soldier mask

    return {
        "original": original,
        "boxed": boxed,
        "heatmap": heatmap_overlay,
    }



# ============================================================
# 1) FastAPI app + CORS (to allow your HTML / JS to call it)
# ============================================================
app = FastAPI(title="CamouVision Threat Engine API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later you can restrict to your dashboard domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 2) Pydantic models (what we return to the frontend)
#    These match what your HTML expects from /predict_v5
# ============================================================
class ThreatPrediction(BaseModel):
    # image fields (base64 images – we’ll fill them later with real data)
    original_base64: Optional[str] = None
    heatmap_overlay_base64: Optional[str] = None
    boxed_overlay_base64: Optional[str] = None

    # core metadata
    environment: str = "Unknown"
    threat_level: str = "LOW"     # "LOW" | "MEDIUM" | "HIGH"
    num_detections: int = 0
    confidence: Optional[float] = None  # 0–100 (%)

    # extra metadata
    timestamp: str
    source: str = "browser"       # later: "ios", "tower", etc.
    track_id: Optional[str] = None
    object_type: Optional[str] = None   # e.g. "weapon", "drone", "soldier"


class SummaryAlert(BaseModel):
    id: str
    severity: str  # e.g. "CRITICAL" | "WARNING"
    title: str
    description: str
    time: str


class SummaryResponse(BaseModel):
    total_detections: int
    high_threat_count: int
    active_alerts: int
    avg_confidence: Optional[float]
    environment_distribution: dict
    alerts: List[SummaryAlert]
    last_mobile_capture: Optional[ThreatPrediction] = None
    last_browser_upload: Optional[ThreatPrediction] = None


from fastapi.responses import HTMLResponse

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("app/frontend/dashboard_v5.html", "r", encoding="utf-8") as f:
        html = f.read()
    return HTMLResponse(content=html)

# ============================================================
# 3) Simple health check
# ============================================================
@app.get("/summary", response_model=SummaryResponse)
async def get_summary():
    """
    Load last 200 events and compute:
    - total_detections
    - high_threat_count
    - active_alerts
    - avg_confidence
    - environment distribution
    - alerts (CRITICAL + WARNING)
    """
    events = load_events()

    # If nothing logged yet
    if not events:
        return SummaryResponse(
            total_detections=0,
            high_threat_count=0,
            active_alerts=0,
            avg_confidence=None,
            environment_distribution={},
            alerts=[],
            last_mobile_capture=None,
            last_browser_upload=None
        )

    # ----- Detection statistics -----
    total_det = sum(e["num_detections"] for e in events)
    high_threat = sum(1 for e in events if e["threat_level"] == "HIGH")
    avg_conf = sum(e["confidence"] for e in events) / len(events)

    # ----- Environment distribution -----
    env_dist = {}
    for e in events:
        env = e["environment"]
        env_dist[env] = env_dist.get(env, 0) + 1

    # ----- Last captures -----
    last_browser = next((e for e in reversed(events) if e["source"] == "browser"), None)
    last_mobile  = next((e for e in reversed(events) if e["source"] == "mobile"), None)

    # ----- ALERT GENERATION LOGIC -----
    alerts = []

    for e in events[-10:]:  # look only at recent events
        lvl = e.get("threat_level", "LOW")

        if lvl == "HIGH":
            alerts.append(SummaryAlert(
                id=str(uuid.uuid4()),
                severity="CRITICAL",
                title="High Threat Detected",
                description="Persistent high-risk activity detected.",
                time=e["timestamp"]
            ))

        elif lvl == "MEDIUM":
            alerts.append(SummaryAlert(
                id=str(uuid.uuid4()),
                severity="WARNING",
                title="Suspicious Activity",
                description="Medium-level threat detected.",
                time=e["timestamp"]
            ))

    # Count of active alerts
    active_alerts = len(alerts)

    # Build response
    return SummaryResponse(
        total_detections=total_det,
        high_threat_count=high_threat,
        active_alerts=active_alerts,
        avg_confidence=avg_conf,
        environment_distribution=env_dist,
        alerts=alerts,
        last_mobile_capture=last_mobile,
        last_browser_upload=last_browser
    )




# ============================================================
# 5) Stub /predict_v5 — accepts file, returns fake threat event
# ============================================================
import uuid
from app.logger import save_event

@app.post("/predict_v5", response_model=ThreatPrediction)
async def predict_v5(file: UploadFile = File(...)):
    """
    Full pipeline for a single IMAGE:
      - decode image
      - run soldier segmentation, weapon YOLO, drone YOLO
      - tracking layer → track_id assignment
      - threat engine smoothing + scoring
      - build overlays (boxed, heatmap)
      - save compact JSONL event
      - return ThreatPrediction response
    """

    # =============================
    # 1) Decode uploaded image
    # =============================
    data = await file.read()
    img = read_image_from_upload(data)

    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    # =============================
    # 2) Run all detectors
    # =============================
    raw_dets = run_all_detectors(img)
    # raw_dets contains: type, conf, bbox, (mask for soldiers)

    # =============================
    # 3) Tracking layer
    # =============================
    tracked_dets = tracker.update(raw_dets)
    # tracked_dets now includes "track_id"

    # =============================
    # 4) Prepare detections for threat engine
    # =============================
    detections_for_engine = [
        {
            "type": d["type"],
            "conf": float(d["conf"]),
            "has_bbox": d.get("bbox") is not None,
        }
        for d in tracked_dets
    ]

    event = engine.process(detections_for_engine)

    # =============================
    # 5) Overlays (boxed, heatmap, original)
    # =============================
    overlays = build_overlays(img, tracked_dets)

    original_b64 = (
        encode_image_to_base64(overlays["original"]) if overlays["original"] is not None else None
    )
    boxed_b64 = (
        encode_image_to_base64(overlays["boxed"]) if overlays["boxed"] is not None else None
    )
    heatmap_b64 = (
        encode_image_to_base64(overlays["heatmap"]) if overlays["heatmap"] is not None else None
    )

    # =============================
    # 6) Choose main object (highest confidence)
    # =============================
    main_object_type = None
    main_track_id = None

    if tracked_dets:
        best = max(tracked_dets, key=lambda d: float(d["conf"]))
        main_object_type = best["type"]
        main_track_id = str(best["track_id"]) if best.get("track_id") else None

    timestamp = datetime.utcnow().isoformat()
    environment = "Test-Env"

    # =============================
    # 7) Response to Frontend
    # =============================
    response_payload = ThreatPrediction(
        original_base64=original_b64,
        heatmap_overlay_base64=heatmap_b64,
        boxed_overlay_base64=boxed_b64,
        environment=environment,
        threat_level=event["threat_level"],
        num_detections=event["num_detections"],
        confidence=event["confidence"],  # already in %
        timestamp=timestamp,
        source="browser",
        track_id=main_track_id,
        object_type=main_object_type,
    )

    # ==========================
    # 8) Build alert (if needed)
    # ==========================
    alert_data = None

    if event["threat_level"] == "HIGH":
        alert_data = {
            "id": f"A-{uuid.uuid4().hex[:6].upper()}",
            "severity": "CRITICAL",
            "title": "CRITICAL Threat Detected",
            "description": "Weapon or drone detected with high confidence OR multiple threats combined.",
            "time": timestamp
        }

    elif event["threat_level"] == "MEDIUM":
        alert_data = {
            "id": f"A-{uuid.uuid4().hex[:6].upper()}",
            "severity": "WARNING",
            "title": "Suspicious Activity",
            "description": "Medium-level threat: soldier or weapon detected, awaiting confirmation.",
            "time": timestamp
        }

    # =============================
    # 9) Save event for /summary
    # =============================
    save_event(
        {
            "timestamp": timestamp,
            "source": "browser",
            "environment": environment,
            "threat_level": event["threat_level"],
            "num_detections": event["num_detections"],
            "confidence": event["confidence"],
            "threat_score": event["threat_score"],
            "targets": event["targets"],  # soldier/weapon/drone summary
            "alert": alert_data,                               # <-- NEW
            "original_base64": original_b64,
            "heatmap_overlay_base64": heatmap_b64,
            "boxed_overlay_base64": boxed_b64,
        }
    )

    return response_payload




@app.post("/test_weapon")
async def test_weapon(file: UploadFile = File(...)):
    """
    Step 4 test 1:
    Direct test of the weapon YOLO model.
    No tracking, no threat engine.
    """
    import numpy as np
    import cv2

    data = await file.read()
    img = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    dets = run_weapon_detector(img)

    return {
        "num_detections": len(dets),
        "detections": dets
    }


@app.post("/test_drone")
async def test_drone(file: UploadFile = File(...)):
    """
    Step 4 test 2:
    Direct test of the drone YOLO model.
    """
    import cv2
    import numpy as np

    data = await file.read()
    img = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    dets = run_drone_detector(img)

    return {
        "num_detections": len(dets),
        "detections": dets
    }


@app.post("/test_segmentation")
async def test_segmentation(file: UploadFile = File(...)):
    import numpy as np
    import cv2

    data = await file.read()
    img = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    result = run_soldier_segmentation(img)

    return {
        "soldier_detected": result["soldier_detected"],
        "confidence": round(result["confidence"], 3),
        "mask_shape": result["mask"].shape,
        "binary_mask_shape": result["binary_mask"].shape,
        "mask_mean": float(np.mean(result["mask"])),
        "binary_mask_sum": int(np.sum(result["binary_mask"]))
    }


@app.post("/test_all_models")
async def test_all_models(file: UploadFile = File(...)):
    import cv2
    import numpy as np

    data = await file.read()
    img = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    dets = run_all_detectors(img)

    return {
        "num_detections": len(dets),
        "detections": [
            {
                "type": d["type"],
                "conf": round(float(d["conf"]), 3),
                "has_bbox": d["bbox"] is not None
            }
            for d in dets
        ]
    }


# ============================================================
# STEP 2 — Fake Video Analysis Endpoint (for frontend testing)
# ============================================================
from fastapi import HTTPException
import base64

@app.post("/analyze_video")
async def analyze_video(file: UploadFile = File(...)):
    """
    Fake video analysis endpoint.
    Accepts a video file and returns 3 dummy frames.
    No real model inference yet.
    """

    # 1) Validate file
    if not file.filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        raise HTTPException(
            status_code=400,
            detail="Only video files are accepted (.mp4, .mov, .avi, .mkv)"
        )

    # 2) Read the bytes but do nothing with them yet
    data = await file.read()
    if len(data) < 10:
        raise HTTPException(status_code=400, detail="Invalid video file.")

    # 3) Dummy base64 1x1 PNG (colored pixel)
    dummy_png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAA"
        "AAC0lEQVR42mP8/x8AAwMCAOvvSbwAAAAASUVORK5CYII="
    )

    # 4) Build response with fake results
    return {
        "status": "ok",
        "environment": "Video",
        "threat_level": "MEDIUM",
        "num_frames_processed": 120,
        "best_frames": [
            {"frame_id": 1, "image_base64": dummy_png},
            {"frame_id": 2, "image_base64": dummy_png},
            {"frame_id": 3, "image_base64": dummy_png}
        ]
    }



# ============================================
# STEP 2 — VIDEO FRAME EXTRACTOR (3 FRAMES)
# ============================================
import base64
import tempfile
import cv2
import numpy as np
from fastapi import HTTPException

def encode_np_to_base64(img_np):
    """Convert a BGR numpy image → PNG base64 string."""
    if img_np is None:
        return None
    _, buffer = cv2.imencode(".png", img_np)
    return base64.b64encode(buffer).decode("utf-8")


@app.post("/video_frames")
async def extract_video_frames(file: UploadFile = File(...)):
    """
    Upload a video → return 3 frames (start, middle, end) as base64.
    No ML. No detection yet. Just extraction step for dashboard testing.
    """
    # 1) Read uploaded video file
    data = await file.read()

    # 2) Save video to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(data)
        video_path = tmp.name

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Cannot open video file")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < 3:
        raise HTTPException(status_code=400, detail="Video too short (<3 frames)")

    # Choose frame indices: start, middle, end
    idxs = [0, frame_count // 2, frame_count - 1]
    frames_b64 = []

    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            frames_b64.append(None)
        else:
            frames_b64.append(encode_np_to_base64(frame))

    cap.release()

    return {
    "frames_returned": len(frames_b64),
    "frame_indices": idxs,
    "frames_base64": frames_b64
}

# --------------------------------------------
# Standalone helper (correct indentation)
# --------------------------------------------
def encode_frame_to_base64(frame):
    _, buffer = cv2.imencode(".jpg", frame)
    return base64.b64encode(buffer).decode("utf-8")



@app.post("/process_video_top3")
async def process_video_top3(file: UploadFile = File(...)):
    """
    STEP 2: Mock-only video processing
    - Extracts frames from video
    - Returns 3 base64 images
    - No model inference yet
    """

    # 1) Validate input
    if not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Upload a valid video file.")

    # 2) Save video to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    # 3) Open video with OpenCV
    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        os.remove(tmp_path)
        raise HTTPException(status_code=500, detail="Could not open video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("TOTAL FRAMES:", total_frames)

    if total_frames == 0:
        cap.release()
        os.remove(tmp_path)
        raise HTTPException(status_code=500, detail="Video contains 0 frames.")

    # 4) Select indices: pick evenly spaced frames
    idxs = []
    if total_frames >= 30:
        idxs = [5, 15, 25]
    elif total_frames >= 3:
        idxs = [0, total_frames // 2, total_frames - 1]
    else:
        idxs = list(range(total_frames))  # 1 or 2 frames only

    frames_b64 = []

    # 5) Extract selected frames
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = cap.read()
        if success:
            frames_b64.append(encode_frame_to_base64(frame))

    cap.release()
    os.remove(tmp_path)

    # 6) Response (clean and simple)
    return {
        "frames_returned": len(frames_b64),
        "frame_indices": idxs,
        "frames_base64": frames_b64
    }



# ============================================================
# NEW ENDPOINT: /mobile_upload
# Accepts image from the CamouVision iOS app
# ============================================================
from fastapi import Request

@app.post("/mobile_upload", response_model=ThreatPrediction)
async def mobile_upload(
    request: Request,
    file: UploadFile = File(...)
):
    """
    Receives:
      - Image (multipart)
      - Device name from "X-Device" header
    """

    # --------- READ DEVICE NAME FROM HEADER ---------
    device_name = request.headers.get("x-device", "Unknown Device")
    print("📱 Mobile upload from:", device_name)

    # --------- 1) Decode Image ---------
    data = await file.read()
    img = read_image_from_upload(data)

    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    # --------- 2) Run detectors ---------
    raw_dets = run_all_detectors(img)

    # --------- 3) Tracking ---------
    tracked_dets = tracker.update(raw_dets)

    # --------- 4) Threat Engine ---------
    detections_for_engine = [
        {"type": d["type"], "conf": float(d["conf"]), "has_bbox": d.get("bbox") is not None}
        for d in tracked_dets
    ]
    event = engine.process(detections_for_engine)

    # --------- 5) Overlays ---------
    overlays = build_overlays(img, tracked_dets)

    original_b64 = encode_image_to_base64(overlays["original"]) if overlays["original"] is not None else None
    boxed_b64    = encode_image_to_base64(overlays["boxed"])    if overlays["boxed"] is not None else None
    heatmap_b64  = encode_image_to_base64(overlays["heatmap"])  if overlays["heatmap"] is not None else None

    # --------- 6) Determine main object ---------
    main_object_type = None
    main_track_id = None
    if tracked_dets:
        best = max(tracked_dets, key=lambda d: float(d["conf"]))
        main_object_type = best["type"]
        main_track_id = str(best["track_id"]) if best.get("track_id") else None

    timestamp = datetime.utcnow().isoformat()
    environment = f"iPhone: {device_name}"

    # --------- 7) Build response ---------
    response_payload = ThreatPrediction(
        original_base64=original_b64,
        heatmap_overlay_base64=heatmap_b64,
        boxed_overlay_base64=boxed_b64,
        environment=environment,
        threat_level=event["threat_level"],
        num_detections=event["num_detections"],
        confidence=event["confidence"],
        timestamp=timestamp,
        source="mobile",
        track_id=main_track_id,
        object_type=main_object_type,
    )

    # --------- 8) Build alert ---------
    alert_data = None
    if event["threat_level"] == "HIGH":
        alert_data = {
            "id": f"A-{uuid.uuid4().hex[:6].upper()}",
            "severity": "CRITICAL",
            "title": "Mobile Threat",
            "description": "High-risk object detected from a mobile device.",
            "time": timestamp
        }

    # --------- 9) Save event ---------
    save_event({
        "timestamp": timestamp,
        "source": "mobile",
        "device_name": device_name,  # <-- stored here
        "environment": environment,
        "threat_level": event["threat_level"],
        "num_detections": event["num_detections"],
        "confidence": event["confidence"],
        "threat_score": event["threat_score"],
        "targets": event["targets"],
        "alert": alert_data,
        "original_base64": original_b64,
        "heatmap_overlay_base64": heatmap_b64,
        "boxed_overlay_base64": boxed_b64,
    })

    return response_payload

@app.post("/process_video", response_class=FileResponse)
async def process_video(file: UploadFile = File(...)):
    if not file.content_type.startswith("video/"):
        raise HTTPException(400, "Upload a valid video file.")

    # Save input video
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_in:
        contents = await file.read()
        tmp_in.write(contents)
        in_path = tmp_in.name

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        os.remove(in_path)
        raise HTTPException(500, "Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Resize large videos
    MAX_W, MAX_H = 640, 640
    do_resize = (width > MAX_W or height > MAX_H)
    if do_resize:
        scale = min(MAX_W / width, MAX_H / height)
        new_w = int(width * scale)
        new_h = int(height * scale)
    else:
        new_w, new_h = width, height

    # --------------------------------------------------
    # *** FIX: AVI writer instead of MP4 ***
    # --------------------------------------------------
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out_fd, out_path = tempfile.mkstemp(suffix=".avi")
    os.close(out_fd)
    writer = cv2.VideoWriter(out_path, fourcc, fps, (new_w, new_h))

    engine = ThreatEngine()
    tracker = SimpleTracker()

    frame_counter = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_counter += 1
        if frame_counter % 3 != 0:
            continue

        if do_resize:
            frame = cv2.resize(frame, (new_w, new_h))

        # detections
        raw_dets = run_all_detectors(frame)
        tracked = tracker.update(raw_dets)

        engine.process([
            {
                "type": d["type"],
                "conf": float(d["conf"]),
                "has_bbox": d.get("bbox") is not None
            }
            for d in tracked
        ])

        overlays = build_overlays(frame, tracked)
        if overlays.get("boxed") is not None:
            out_frame = overlays["boxed"]
        else:
            out_frame = frame
        out_frame = cv2.resize(out_frame, (new_w, new_h))

        writer.write(out_frame)

    cap.release()
    writer.release()
    os.remove(in_path)

    return FileResponse(
        out_path,
        media_type="video/avi",
        filename="camouvision_processed.avi"
    )
