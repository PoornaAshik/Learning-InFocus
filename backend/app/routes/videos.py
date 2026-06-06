"""
Video routes:
  POST /upload-video
  POST /process-video/{video_id}
  GET  /video-status/{video_id}
  GET  /videos
"""
import os
from pathlib import Path
from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_db
from app.models.models import User, Video
from app.schemas.schemas import VideoOut, VideoStatusOut
from app.services.auth_service import get_current_user
from app.services.processing_service import _run_processing, _get_step

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
MAX_SIZE_MB = 500

router = APIRouter(tags=["Videos"])


@router.post("/upload-video", response_model=VideoOut, status_code=201)
async def upload_video(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """Upload a classroom video. Returns video record with status=pending."""
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {suffix}")

    # Save to disk, enforcing size limit in-memory (no per-chunk stat() syscall)
    dest = UPLOAD_DIR / f"{teacher.id}_{os.urandom(6).hex()}{suffix}"
    bytes_written = 0
    try:
        with dest.open("wb") as f:
            while chunk := await file.read(1024 * 1024):  # 1 MB chunks
                bytes_written += len(chunk)
                if bytes_written > MAX_SIZE_MB * 1024 * 1024:
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"File exceeds {MAX_SIZE_MB} MB")
                f.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")

    video = Video(
        teacher_id=teacher.id,
        original_filename=file.filename or dest.name,
        file_path=str(dest),
        status="pending",
    )
    db.add(video)
    await db.commit()
    await db.refresh(video)
    return video


@router.post("/process-video/{video_id}")
async def process_video(
    video_id: str,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """Kick off background AI processing for a video."""
    video = await db.scalar(select(Video).where(
        Video.id == video_id,
        Video.teacher_id == teacher.id,
    ))
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.status in ("processing", "completed"):
        raise HTTPException(status_code=400, detail=f"Video is already {video.status}")

    background_tasks.add_task(_run_processing, video_id)
    return {"message": "Processing started", "video_id": video_id}


@router.get("/video-status/{video_id}", response_model=VideoStatusOut)
async def video_status(
    video_id: str,
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """Poll processing progress for a video."""
    video = await db.scalar(select(Video).where(
        Video.id == video_id,
        Video.teacher_id == teacher.id,
    ))
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    status = str(video.status or "pending").lower()
    total     = video.total_frames or 0
    processed = video.processed_frames or 0
    progress  = int((processed / total * 100) if total > 0 else 0)
    if status == "completed":
        progress = 100
    elif status == "pending":
        progress = 0

    if status == "processing":
        current_step = _get_step(progress)
    elif status == "completed":
        current_step = "Completed"
    elif status == "failed":
        current_step = "Failed"
    else:
        current_step = status.capitalize()

    return VideoStatusOut(
        id=video.id,
        status=status,
        progress=progress,
        total_frames=video.total_frames,
        processed_frames=processed,
        current_step=current_step,
    )


@router.get("/videos", response_model=list[VideoOut])
async def list_videos(
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """List all videos for the authenticated teacher."""
    result = await db.execute(
        select(Video)
        .where(Video.teacher_id == teacher.id)
        .order_by(Video.upload_time.desc())
    )
    return result.scalars().all()
