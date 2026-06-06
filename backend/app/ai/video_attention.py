"""
Video Attention Analyzer
────────────────────────────────────────────────────────────────────────────
Offline video-file variant of the real-time attention monitor.
Runs YOLO → DeepSORT → MediaPipe → UniGaze on sampled frames.
No GUI or webcam — pure pipeline that returns structured data.

Public API
----------
models = initialize_models()               # call once at startup
results = analyze_video_file(path, models) # call per video
"""

import gc
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as _mp_tasks_python
from mediapipe.tasks.python import vision as _mp_tasks_vision
import numpy as np
import torch
import unigaze
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# ── Weight paths ──────────────────────────────────────────────────────────────
_WEIGHTS_DIR = Path(__file__).parent / "weights"
_FACE_LANDMARKER_PATH = _WEIGHTS_DIR / "face_landmarker.task"
_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def _ensure_face_landmarker() -> str:
    if not _FACE_LANDMARKER_PATH.exists():
        _WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading FaceLandmarker model (~29 MB)…")
        urllib.request.urlretrieve(_FACE_LANDMARKER_URL, str(_FACE_LANDMARKER_PATH))
        logger.info("FaceLandmarker model downloaded.")
    return str(_FACE_LANDMARKER_PATH)


# ── Configuration ─────────────────────────────────────────────────────────────
@dataclass
class _Config:
    # YOLO
    yolo_conf: float = 0.45
    yolo_person_class: int = 0
    min_box_w: int = 40
    min_box_h: int = 60
    min_box_area_ratio: float = 0.005

    # UniGaze
    unigaze_model: str = "unigaze_b16_joint"
    face_crop_size: int = 224
    face_crop_scale: float = 1.5
    max_batch_size: int = 4
    use_fp16: bool = False  # enabled at runtime if CUDA is available

    # Eye Aspect Ratio
    ear_threshold: float = 0.20
    ear_closed_seconds: float = 1.5

    # Gaze thresholds (radians: ±34° horizontal, ±30° vertical)
    yaw_threshold: float = 0.60
    pitch_threshold: float = 0.52

    # Head pose thresholds (degrees)
    head_yaw_threshold: float = 45.0
    head_pitch_threshold: float = 38.0

    # EMA smoothing
    gaze_ema_alpha: float = 0.65
    adaptive_alpha_fast: float = 0.85
    adaptive_velocity_threshold: float = 0.30

    # Confidence weights (must sum to 1.0)
    w_gaze: float = 0.40
    w_head: float = 0.50
    w_ear: float = 0.10

    # Attention state
    attentive_threshold: float = 0.30
    not_attentive_delay: float = 2.5   # seconds before marking distracted
    recover_delay: float = 0.5         # seconds eyes must stay on screen to mark attentive

    # Face/sleep detection
    sleep_threshold_sec: float = 10.0
    face_lost_grace_period: float = 4.0

    # DeepSORT
    deepsort_max_age: int = 30


CFG = _Config()

# ── 3-D face model for solvePnP (generic face proportions in mm) ─────────────
_FACE_3D = np.array([
    [  0.0,    0.0,    0.0  ],
    [  0.0,  -63.6,  -12.5  ],
    [-43.3,   32.7,  -26.0  ],
    [ 43.3,   32.7,  -26.0  ],
    [-28.9,  -28.9,  -24.1  ],
    [ 28.9,  -28.9,  -24.1  ],
], dtype=np.float64)

_FACE_LM_IDX  = [1, 152, 263, 33, 287, 57]
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]


# ── Helper functions ──────────────────────────────────────────────────────────

def estimate_head_pose(
    landmarks, img_w: int, img_h: int
) -> Tuple[float, float, float]:
    """Return (yaw, pitch, roll) in degrees via solvePnP on 6 face landmarks."""
    try:
        pts_2d = np.array(
            [[landmarks[i].x * img_w, landmarks[i].y * img_h] for i in _FACE_LM_IDX],
            dtype=np.float64,
        )
        focal = float(img_w)
        cam = np.array([
            [focal, 0,     img_w / 2.0],
            [0,     focal, img_h / 2.0],
            [0,     0,     1.0        ],
        ], dtype=np.float64)
        dist = np.zeros((4, 1), dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(
            _FACE_3D, pts_2d, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return 0.0, 0.0, 0.0
        rmat, _ = cv2.Rodrigues(rvec)
        sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        if sy > 1e-6:
            pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
            yaw   = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
            roll  = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
        else:
            pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
            yaw   = 0.0
            roll  = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
        return float(yaw), float(pitch), float(roll)
    except Exception:
        return 0.0, 0.0, 0.0


def eye_aspect_ratio(
    landmarks, eye_indices: List[int], w: int, h: int
) -> float:
    """Eye Aspect Ratio (EAR) for drowsiness detection."""
    try:
        pts = np.array(
            [[landmarks[i].x * w, landmarks[i].y * h] for i in eye_indices],
            dtype=np.float32,
        )
        A = np.linalg.norm(pts[1] - pts[5])
        B = np.linalg.norm(pts[2] - pts[4])
        C = np.linalg.norm(pts[0] - pts[3])
        return float((A + B) / (2.0 * C + 1e-6))
    except Exception:
        return 0.25


def extract_face_crop(
    frame_rgb: np.ndarray,
    landmarks,
    output_size: int = None,
    crop_scale: float = None,
) -> Optional[np.ndarray]:
    """Extract a square padded face crop for UniGaze inference."""
    if output_size is None:
        output_size = CFG.face_crop_size
    if crop_scale is None:
        crop_scale = CFG.face_crop_scale
    try:
        rh, rw = frame_rgb.shape[:2]
        xs = np.array([lm.x * rw for lm in landmarks], dtype=np.float32)
        ys = np.array([lm.y * rh for lm in landmarks], dtype=np.float32)
        box_w = xs.max() - xs.min()
        box_h = ys.max() - ys.min()
        cx = int((xs.min() + xs.max()) * 0.5)
        cy = int((ys.min() + ys.max()) * 0.5 - 0.08 * box_h)
        half = int(max(box_w, box_h) * crop_scale * 0.5)
        x1, y1 = max(0, cx - half), max(0, cy - half)
        x2, y2 = min(rw, cx + half), min(rh, cy + half)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame_rgb[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
            return None
        ch, cw = crop.shape[:2]
        if ch != cw:
            side = max(ch, cw)
            pt = (side - ch) // 2
            pb = side - ch - pt
            pl = (side - cw) // 2
            pr = side - cw - pl
            crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
        return cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    except Exception:
        return None


# ── Student state ─────────────────────────────────────────────────────────────

class StudentState:
    """Per-student attention tracker across frames."""

    def __init__(self, sid) -> None:
        self.id = int(sid)
        self.is_attentive = True
        self.confidence = 1.0
        self.reason = ""

        self.inattentive_since: Optional[float] = None
        self.attentive_since: Optional[float] = None
        self.eye_closed_since: Optional[float] = None
        self.no_face_since: Optional[float] = None

        self.last_pred: Optional[Tuple[float, float]] = None
        self.gaze_ema: Optional[np.ndarray] = None
        self.prev_gaze: Optional[np.ndarray] = None

        self.last_seen: float = 0.0
        self.total_frames: int = 0
        self.attentive_frames: int = 0
        self.sleeping_frames: int = 0
        self.distraction_events: int = 0
        self.confidence_sum: float = 0.0
        self._was_attentive: bool = True

    def smooth_gaze(self, yaw: float, pitch: float) -> Tuple[float, float]:
        raw = np.array([yaw, pitch], dtype=np.float32)
        if self.gaze_ema is None:
            self.gaze_ema = raw.copy()
            self.prev_gaze = raw.copy()
            return float(raw[0]), float(raw[1])
        velocity = np.linalg.norm(raw - self.prev_gaze) if self.prev_gaze is not None else 0.0
        alpha = (
            CFG.adaptive_alpha_fast
            if velocity > CFG.adaptive_velocity_threshold
            else CFG.gaze_ema_alpha
        )
        self.gaze_ema = alpha * raw + (1.0 - alpha) * self.gaze_ema
        self.prev_gaze = raw.copy()
        return float(self.gaze_ema[0]), float(self.gaze_ema[1])

    def compute_confidence(
        self,
        gaze_yaw: float, gaze_pitch: float,
        head_yaw: float, head_pitch: float,
        avg_ear: float,
    ) -> float:
        gaze_score = max(0.0, 1.0 - max(
            abs(gaze_yaw) / CFG.yaw_threshold,
            abs(gaze_pitch) / CFG.pitch_threshold,
        ))
        head_score = max(0.0, 1.0 - max(
            abs(head_yaw) / CFG.head_yaw_threshold,
            abs(head_pitch) / CFG.head_pitch_threshold,
        ))
        ear_score = min(1.0, avg_ear / (CFG.ear_threshold * 1.5))
        return float(np.clip(
            CFG.w_gaze * gaze_score + CFG.w_head * head_score + CFG.w_ear * ear_score,
            0.0, 1.0,
        ))

    def update(self, confidence: float, reason: str, now: float) -> None:
        """Update state using video-time `now` (seconds from video start)."""
        self.confidence = confidence
        self.last_seen = now
        attentive_now = confidence >= CFG.attentive_threshold

        if attentive_now:
            self.inattentive_since = None
            if not self.is_attentive:
                if self.attentive_since is None:
                    self.attentive_since = now
                elif now - self.attentive_since >= CFG.recover_delay:
                    self.is_attentive = True
                    self.attentive_since = None
            self.reason = ""
        else:
            self.attentive_since = None
            if self.is_attentive:
                if self.inattentive_since is None:
                    self.inattentive_since = now
                elif now - self.inattentive_since >= CFG.not_attentive_delay:
                    self.is_attentive = False
                    self.inattentive_since = None
            self.reason = reason

        self.total_frames += 1
        self.confidence_sum += confidence
        if self.is_attentive:
            self.attentive_frames += 1
        if reason == "Sleeping":
            self.sleeping_frames += 1
        if self._was_attentive and not self.is_attentive:
            self.distraction_events += 1
        self._was_attentive = self.is_attentive

    def attention_pct(self) -> float:
        if self.total_frames == 0:
            return 100.0
        return 100.0 * self.attentive_frames / self.total_frames


# ── Batched gaze inference ────────────────────────────────────────────────────

def _batch_gaze_inference(
    model,
    crops: List[np.ndarray],
    device: torch.device,
) -> List[Tuple[float, float]]:
    if not crops:
        return []
    all_preds: List[Tuple[float, float]] = []
    for i in range(0, len(crops), CFG.max_batch_size):
        sub = crops[i: i + CFG.max_batch_size]
        try:
            batch = torch.stack([
                torch.from_numpy(c).permute(2, 0, 1).float().div(255.0) for c in sub
            ]).to(device, non_blocking=True)
            if CFG.use_fp16:
                batch = batch.half()
            with torch.inference_mode():
                preds = model(batch)["pred_gaze"].float().cpu().numpy()
            all_preds.extend((float(p[0]), float(p[1])) for p in preds)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            logger.warning("GPU OOM on batch, falling back to sequential")
            torch.cuda.empty_cache()
            for c in sub:
                try:
                    t = (
                        torch.from_numpy(c)
                        .permute(2, 0, 1).float().div(255.0)
                        .unsqueeze(0).to(device)
                    )
                    if CFG.use_fp16:
                        t = t.half()
                    with torch.inference_mode():
                        pred = model(t)["pred_gaze"].float()[0].cpu().numpy()
                    all_preds.append((float(pred[0]), float(pred[1])))
                except Exception:
                    all_preds.append((0.0, 0.0))
    return all_preds


# ── Model container ───────────────────────────────────────────────────────────

class AttentionModels:
    """Holds all loaded model objects. Created once via initialize_models()."""

    __slots__ = ("device", "yolo", "tracker", "gaze_model", "face_mesh")

    def __init__(self, device, yolo, tracker, gaze_model, face_mesh):
        self.device = device
        self.yolo = yolo
        self.tracker = tracker
        self.gaze_model = gaze_model
        self.face_mesh = face_mesh


# ── Public API ────────────────────────────────────────────────────────────────

def initialize_models() -> AttentionModels:
    """
    Load YOLO, DeepSORT, UniGaze, and MediaPipe FaceLandmarker into memory.
    Call this ONCE at application startup and cache the result.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        CFG.use_fp16 = True
        logger.info(f"Attention models: GPU — {torch.cuda.get_device_name(0)}")
    else:
        CFG.use_fp16 = False
        torch.set_num_threads(max(1, os.cpu_count() or 4))
        logger.info("Attention models: CPU mode")

    # YOLO — use local weight file if available, else let ultralytics download
    yolo_path = _WEIGHTS_DIR / "yolov8n.pt"
    yolo = YOLO(str(yolo_path) if yolo_path.exists() else "yolov8n.pt")
    yolo.to(device.type)

    tracker = DeepSort(
        max_age=CFG.deepsort_max_age,
        n_init=2,
        nms_max_overlap=0.7,
        max_cosine_distance=0.4,
        nn_budget=100,
    )

    # UniGaze (ViT-B/16) — downloaded from HuggingFace on first run, then cached
    logger.info(f"Loading UniGaze: {CFG.unigaze_model}")
    gaze_model = unigaze.load(CFG.unigaze_model).to(device).eval()
    if CFG.use_fp16:
        try:
            gaze_model = gaze_model.half()
        except Exception:
            CFG.use_fp16 = False

    # Warmup passes so the first real inference isn't slow
    with torch.inference_mode():
        dummy = torch.zeros(
            1, 3, CFG.face_crop_size, CFG.face_crop_size, device=device
        )
        if CFG.use_fp16:
            dummy = dummy.half()
        for _ in range(3):
            _ = gaze_model(dummy)

    # MediaPipe FaceLandmarker
    model_path = _ensure_face_landmarker()
    base_opts = _mp_tasks_python.BaseOptions(model_asset_path=model_path)
    fl_opts = _mp_tasks_vision.FaceLandmarkerOptions(
        base_options=base_opts,
        num_faces=10,
        min_face_detection_confidence=0.2,
        min_face_presence_confidence=0.2,
        min_tracking_confidence=0.2,
    )
    face_mesh = _mp_tasks_vision.FaceLandmarker.create_from_options(fl_opts)

    logger.info("All attention models ready")
    return AttentionModels(device, yolo, tracker, gaze_model, face_mesh)


def analyze_video_file(
    file_path: str,
    models: AttentionModels,
    sample_fps: int = 1,
) -> dict:
    """
    Process a video file and return per-sampled-frame attention data.

    Parameters
    ----------
    file_path : str
        Absolute path to the uploaded video.
    models : AttentionModels
        Models loaded by initialize_models().
    sample_fps : int
        Frames per second to sample (default 1 = one frame every second).

    Returns
    -------
    dict with keys:
        "frames" : list[dict]  — one entry per sampled frame:
            {
              'frame_number':   int,
              'timestamp_ms':   float,
              'student_results': [
                  {
                    'id':           int,
                    'is_attentive': bool,
                    'confidence':   float,
                    'reason':       str,
                    'attention_pct': float,
                  }
              ]
            }
        "student_summaries" : dict[int, dict] — keyed by track_id:
            {
              'track_id':          int,
              'total_frames':      int,
              'attentive_frames':  int,
              'sleeping_frames':   int,
              'distraction_events': int,
              'attention_pct':     float,
              'avg_confidence':    float,
              'face_crop_rgb':     np.ndarray | None,  # (H,W,3) RGB
            }
    """
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {file_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(video_fps / sample_fps)))

    device    = models.device
    yolo      = models.yolo
    tracker   = models.tracker
    gaze_model = models.gaze_model
    face_mesh = models.face_mesh

    students: Dict[int, StudentState] = {}
    student_best_crops: Dict[int, Tuple[Optional[np.ndarray], float]] = {}
    frame_results: List[dict] = []
    frame_idx = 0
    sampled = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

            if frame_idx % step != 0:
                frame_idx += 1
                continue

            # Use video time (seconds) as the clock for all temporal filters
            now = timestamp_ms / 1000.0
            frame_h, frame_w = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ── Step 1: YOLO person detection ─────────────────────────────────
            yolo_out = yolo(
                frame, conf=CFG.yolo_conf,
                classes=[CFG.yolo_person_class], verbose=False
            )[0]
            raw_dets = []
            for box in yolo_out.boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                if (bx2 - bx1) < CFG.min_box_w or (by2 - by1) < CFG.min_box_h:
                    continue
                raw_dets.append((
                    [bx1, by1, bx2 - bx1, by2 - by1],
                    float(box.conf[0]),
                    "person",
                ))

            # ── Step 2: DeepSORT tracking ─────────────────────────────────────
            tracks = tracker.update_tracks(raw_dets, frame=frame)
            active_ids: Set = {t.track_id for t in tracks if t.is_confirmed()}

            # ── Step 3: Full-frame face detection ─────────────────────────────
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            face_result = face_mesh.detect(mp_img)
            detected_faces = []
            for flms in face_result.face_landmarks:
                cx = float(np.mean([lm.x for lm in flms])) * frame_w
                cy = float(np.mean([lm.y for lm in flms])) * frame_h
                detected_faces.append((cx, cy, flms))

            # ── Step 4: Match faces to tracks, build inference queue ──────────
            track_data = []
            for track in tracks:
                if not track.is_confirmed():
                    continue
                sid = track.track_id
                tx1, ty1, tx2, ty2 = map(int, track.to_ltrb())
                tx1, ty1 = max(0, tx1), max(0, ty1)
                tx2, ty2 = min(frame_w, tx2), min(frame_h, ty2)
                if tx2 <= tx1 or ty2 <= ty1:
                    continue
                if ((tx2 - tx1) * (ty2 - ty1)) / (frame_w * frame_h) < CFG.min_box_area_ratio:
                    continue

                if sid not in students:
                    students[sid] = StudentState(sid)
                st = students[sid]

                matched_face = None
                for (cx, cy, flms) in detected_faces:
                    if tx1 <= cx <= tx2 and ty1 <= cy <= ty2:
                        matched_face = flms
                        break

                if matched_face is None:
                    if st.no_face_since is None:
                        st.no_face_since = now
                    elapsed = now - st.no_face_since
                    if elapsed >= CFG.sleep_threshold_sec:
                        track_data.append({
                            "sid": sid, "st": st,
                            "face_crop": None, "landmarks": None,
                            "rw": frame_w, "rh": frame_h, "is_sleeping": True,
                        })
                    elif elapsed >= CFG.face_lost_grace_period:
                        st.update(0.2, "Face occluded", now)
                    continue

                st.no_face_since = None
                face_crop = extract_face_crop(frame_rgb, matched_face)
                track_data.append({
                    "sid": sid, "st": st,
                    "face_crop": face_crop, "landmarks": matched_face,
                    "rw": frame_w, "rh": frame_h, "is_sleeping": False,
                })

            # ── Step 5: Batched UniGaze inference ─────────────────────────────
            infer_idx, infer_crops = [], []
            for i, d in enumerate(track_data):
                if not d["is_sleeping"] and d["face_crop"] is not None:
                    infer_idx.append(i)
                    infer_crops.append(d["face_crop"])

            gaze_preds = _batch_gaze_inference(gaze_model, infer_crops, device)
            for idx, pred in zip(infer_idx, gaze_preds):
                track_data[idx]["st"].last_pred = pred

            # ── Step 6: Compute attention confidence per student ──────────────
            student_results = []
            for d in track_data:
                sid, st = d["sid"], d["st"]
                lms, rw, rh = d["landmarks"], d["rw"], d["rh"]

                if d["is_sleeping"]:
                    st.update(0.0, "Sleeping", now)
                else:
                    ear_l = eye_aspect_ratio(lms, LEFT_EYE_IDX,  rw, rh)
                    ear_r = eye_aspect_ratio(lms, RIGHT_EYE_IDX, rw, rh)
                    avg_ear = (ear_l + ear_r) / 2.0

                    if avg_ear < CFG.ear_threshold:
                        if st.eye_closed_since is None:
                            st.eye_closed_since = now
                        eyes_open = (now - st.eye_closed_since) < CFG.ear_closed_seconds
                    else:
                        st.eye_closed_since = None
                        eyes_open = True

                    head_yaw, head_pitch, _ = estimate_head_pose(lms, rw, rh)
                    gaze_yaw = gaze_pitch = 0.0
                    if st.last_pred is not None:
                        gaze_yaw, gaze_pitch = st.smooth_gaze(*st.last_pred)

                    if not eyes_open:
                        confidence, reason = 0.05, "Drowsy (eyes closed)"
                    else:
                        confidence = st.compute_confidence(
                            gaze_yaw, gaze_pitch, head_yaw, head_pitch, avg_ear
                        )
                        if abs(head_yaw) > CFG.head_yaw_threshold or abs(head_pitch) > CFG.head_pitch_threshold:
                            reason = "Head turned away"
                        elif abs(gaze_yaw) > CFG.yaw_threshold or abs(gaze_pitch) > CFG.pitch_threshold:
                            reason = "Looking away"
                            if st.last_pred is not None:
                                confidence = min(confidence, 0.20)
                        else:
                            reason = ""

                    st.update(confidence, reason, now)

                student_results.append({
                    "id":            st.id,
                    "is_attentive":  st.is_attentive,
                    "confidence":    round(st.confidence, 4),
                    "reason":        st.reason,
                    "attention_pct": round(st.attention_pct(), 1),
                })

            # Update best face crop per student (highest confidence wins)
            for d in track_data:
                sid = d["sid"]
                st  = d["st"]
                crop = d.get("face_crop")
                if crop is not None:
                    _, prev_best_conf = student_best_crops.get(sid, (None, -1.0))
                    if st.confidence > prev_best_conf:
                        student_best_crops[sid] = (crop.copy(), st.confidence)

            frame_results.append({
                "frame_number":   frame_idx,
                "timestamp_ms":   timestamp_ms,
                "student_results": student_results,
            })
            sampled += 1

            # Periodic GC to keep memory in check during long videos
            if sampled % 60 == 0:
                gc.collect()

            frame_idx += 1

    finally:
        cap.release()

    logger.info(
        f"Video analysis complete: {sampled} frames sampled, "
        f"{len(students)} students tracked"
    )

    student_summaries: Dict[int, dict] = {}
    for sid, st in students.items():
        best_crop, _ = student_best_crops.get(sid, (None, 0.0))
        student_summaries[sid] = {
            "track_id":          sid,
            "total_frames":      st.total_frames,
            "attentive_frames":  st.attentive_frames,
            "sleeping_frames":   st.sleeping_frames,
            "distraction_events": st.distraction_events,
            "attention_pct":     round(st.attention_pct(), 1),
            "avg_confidence":    round(st.confidence_sum / st.total_frames, 4) if st.total_frames > 0 else 0.0,
            "face_crop_rgb":     best_crop,   # np.ndarray (H,W,3 RGB) or None
        }

    return {"frames": frame_results, "student_summaries": student_summaries}
