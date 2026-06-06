"""
Video Processing Service
────────────────────────────────────────────────────────────────────────────
Orchestrates the full pipeline for a video:
  1. Mark video as "processing"
  2. Call analyze_video() in app/ai/model_runner.py  ← plug your model there
  3. Persist each FrameResult to the database
  4. Mark video as "completed" (or "failed" on error)

To add your model: edit  backend/app/ai/model_runner.py  only.
This file does NOT need to change.
"""
import json
from datetime import datetime
from pathlib import Path
import cv2
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import AsyncSessionLocal
from app.models.models import Video, FrameResult, StudentTrackResult
from app.ai.model_runner import analyze_video

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"
RESULT_VIDEOS_DIR = UPLOAD_DIR / "result_videos"

# ─── Processing Steps (shown in the UI progress bar) ─────────────────────────
STEPS = [
    "Extracting Frames",
    "Detecting Students (YOLO)",
    "Classifying Behavior (Swin)",
    "Saving Results",
]


def _get_step(progress: int) -> str:
    if progress < 10:
        return STEPS[0]
    elif progress < 50:
        return STEPS[1]
    elif progress < 90:
        return STEPS[2]
    else:
        return STEPS[3]


def _write_result_video(source_path: str, destination_path: Path, predictions: list) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(source_path)
    if not capture.isOpened():
        raise ValueError(f"Cannot open video file: {source_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Invalid video dimensions for: {source_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(destination_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise ValueError(f"Cannot create result video: {destination_path}")

    prediction_index = 0
    current_prediction = None
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            while prediction_index < len(predictions) and predictions[prediction_index].frame_number <= frame_index:
                current_prediction = predictions[prediction_index]
                prediction_index += 1

            if current_prediction is not None:
                overlay = [
                    f"Behavior: {current_prediction.behavior}",
                    f"Confidence: {current_prediction.confidence:.2f}",
                    f"Students: {current_prediction.student_count}",
                ]
                cv2.rectangle(frame, (12, 12), (330, 102), (0, 0, 0), -1)
                for line_index, text in enumerate(overlay):
                    cv2.putText(
                        frame,
                        text,
                        (24, 40 + (line_index * 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()


# ─── Main Service ─────────────────────────────────────────────────────────────

async def _run_processing(video_id: str) -> None:
    """
    Background task — runs the full pipeline for a video.
    Creates its own DB session (runs outside the request context).

    The actual inference is done by analyze_video() in app/ai/model_runner.py.
    Replace that function to plug in your model — no changes needed here.
    """
    async with AsyncSessionLocal() as db:
        try:
            video: Video | None = await db.scalar(select(Video).where(Video.id == video_id))
            if not video:
                return

            # Mark as processing
            video.status = "processing"
            video.processed_frames = 0
            await db.commit()

            # ── Call the model (or its stub) ──────────────────────────────────────
            # analyze_video receives the absolute path of the saved video file.
            # Replace the body of analyze_video() in app/ai/model_runner.py with
            # your real inference code.
            predictions, student_summaries = analyze_video(video.file_path)

            result_video_path = RESULT_VIDEOS_DIR / f"{video_id}.mp4"
            _write_result_video(video.file_path, result_video_path, predictions)

            total = len(predictions)
            video.total_frames = total
            video.duration_seconds = float(total)   # 1 prediction/s by default
            await db.commit()

            # ── Persist per-frame results ─────────────────────────────────────────
            for idx, pred in enumerate(predictions):
                result = FrameResult(
                    video_id=video_id,
                    frame_number=pred.frame_number,
                    timestamp_ms=pred.timestamp_ms,
                    behavior=pred.behavior,
                    confidence=pred.confidence,
                    student_count=pred.student_count,
                    bbox_data=json.dumps(pred.bbox_data),
                    raw_output=json.dumps(pred.all_scores),
                )
                db.add(result)
                video.processed_frames = idx + 1
                await db.commit()

            # ── Persist per-student summaries + save face photos ─────────────────
            photos_dir = UPLOAD_DIR / "student_photos" / video_id
            photos_dir.mkdir(parents=True, exist_ok=True)

            for summary in student_summaries:
                photo_path_str = None
                if summary.face_crop_jpeg is not None:
                    photo_file = photos_dir / f"student_{summary.track_id}.jpg"
                    photo_file.write_bytes(summary.face_crop_jpeg)
                    photo_path_str = str(photo_file)

                student_record = StudentTrackResult(
                    video_id=video_id,
                    track_id=int(summary.track_id),
                    total_frames=summary.total_frames,
                    attentive_frames=summary.attentive_frames,
                    sleeping_frames=summary.sleeping_frames,
                    distraction_events=summary.distraction_events,
                    avg_confidence=summary.avg_confidence,
                    dominant_behavior=summary.dominant_behavior,
                    photo_path=photo_path_str,
                )
                db.add(student_record)
            await db.commit()

            # ── Done ──────────────────────────────────────────────────────────────
            video.status = "completed"
            video.completed_at = datetime.utcnow()
            await db.commit()

        except Exception as exc:
            await db.rollback()
            try:
                video = await db.scalar(select(Video).where(Video.id == video_id))
                if video:
                    video.status = "failed"
                    video.error_message = str(exc)
                    await db.commit()
            except Exception:
                pass
