"""
Collaboration route — POST /analyze-collaboration

Accepts a classroom video upload, runs the full attention + collaboration
pipeline, and returns combined results in a single synchronous response.
Models are loaded lazily on first call and cached for the process lifetime.
"""
import base64
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.ai.collaboration import CollabConfig, analyze_video_with_collaboration
from app.ai.video_attention import AttentionModels, initialize_models
from app.models.models import User
from app.services.auth_service import get_current_user

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
MAX_SIZE_MB = 500

router = APIRouter(tags=["Collaboration"])

# ── Model singleton ──────────────────────────────────────────────────────────
# Kept separate from model_runner so the collab endpoint can be used
# independently.  If the main pipeline has already been called first,
# OS-level file caches (HuggingFace, YOLO weights) mean the second load
# is nearly free in terms of download cost.
_collab_models: Optional[AttentionModels] = None


def _get_models() -> AttentionModels:
    global _collab_models
    if _collab_models is None:
        logger.info("Initializing models for /analyze-collaboration …")
        _collab_models = initialize_models()
    return _collab_models


# ── Endpoint ─────────────────────────────────────────────────────────────────

# ADD THIS ────────────────────────────────────────────────────────────────────
@router.post("/analyze-collaboration")
async def analyze_collaboration_endpoint(
    file: UploadFile = File(...),
    teacher: User = Depends(get_current_user),
):
    """
    Upload a classroom video, run gaze-based attention AND collaboration
    analysis, and return combined structured results.

    Unlike /upload-video + /process-video, this endpoint processes the video
    synchronously and returns everything in a single response — no DB record
    is created.
    """
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415, detail=f"Unsupported file type: {suffix}"
        )

    tmp_path: Optional[str] = None
    try:
        # Stream upload to a temp file so we never hold the whole video in RAM
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            bytes_written = 0
            while chunk := await file.read(1024 * 1024):  # 1 MB chunks
                bytes_written += len(chunk)
                if bytes_written > MAX_SIZE_MB * 1024 * 1024:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {MAX_SIZE_MB} MB",
                    )
                tmp.write(chunk)

        models = _get_models()
        cfg    = CollabConfig()
        raw    = analyze_video_with_collaboration(tmp_path, models, cfg=cfg)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Collaboration analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # ── Shape student summaries the same way existing /student-results does ──
    students_out = []
    for sid, s in raw["student_summaries"].items():
        photo_url = None
        crop_rgb  = s.get("face_crop_rgb")
        if crop_rgb is not None:
            try:
                bgr     = cv2.cvtColor(np.asarray(crop_rgb), cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    b64       = base64.b64encode(buf.tobytes()).decode("ascii")
                    photo_url = f"data:image/jpeg;base64,{b64}"
            except Exception:
                pass

        total = s["total_frames"]
        students_out.append({
            "id":                 s["track_id"],
            "track_id":           s["track_id"],
            "attention_pct":      s["attention_pct"],
            "distraction_events": s["distraction_events"],
            "total_frames":       total,
            "sleeping_frames":    s["sleeping_frames"],
            "avg_confidence":     s["avg_confidence"],
            "dominant_behavior":  (
                "Attentive"
                if s["attentive_frames"] >= total * 0.5
                else "Sleeping"
                if s["sleeping_frames"] >= total * 0.3
                else "Distracted"
            ),
            "is_attentive": s["attentive_frames"] >= total * 0.5,
            "photo_url":    photo_url,
        })

    # ── Build per-second attention timeline ───────────────────────────────────
    frame_results = raw["frames"]
    tl_buckets: dict = {}
    for fr in frame_results:
        sec = int(fr["timestamp_ms"] / 1000.0)
        srs = fr["student_results"]
        pct = (
            sum(1 for s in srs if s["is_attentive"]) / len(srs)
            if srs else 0.0
        )
        tl_buckets.setdefault(sec, []).append(pct)

    max_sec = max(tl_buckets.keys()) + 1 if tl_buckets else 0
    attention_timeline = [
        round(float(np.mean(tl_buckets[s])), 4)
        if s in tl_buckets else 0.0
        for s in range(max_sec)
    ]

    total_frames     = len(frame_results)
    duration_seconds = round(
        frame_results[-1]["timestamp_ms"] / 1000.0 if frame_results else 0.0, 2
    )

    return {
        "students":           students_out,
        "total_frames":       total_frames,
        "duration_seconds":   duration_seconds,
        "attention_timeline": attention_timeline,
        "collaboration":      raw["collaboration"],
    }
# END ADD THIS ─────────────────────────────────────────────────────────────────
