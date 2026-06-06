"""
Results routes:
  GET /results/{video_id}
  GET /engagement-summary/{video_id}
  GET /student-results/{video_id}
"""
import json
from collections import Counter
from typing import List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_db
from app.models.models import User, Video, FrameResult, StudentTrackResult
from app.schemas.schemas import VideoResultsOut, EngagementSummaryOut, FrameResultOut, StudentTrackResultOut
from app.services.auth_service import get_current_user

POSITIVE_BEHAVIORS = {"Attentive"}

router = APIRouter(tags=["Results"])


async def _get_video_or_404(video_id: str, teacher: User, db: AsyncSession) -> Video:
    video = await db.scalar(select(Video).where(
        Video.id == video_id,
        Video.teacher_id == teacher.id,
    ))
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.status != "completed":
        raise HTTPException(status_code=400, detail=f"Video analysis is {video.status}, not completed")
    return video


@router.get("/results/{video_id}", response_model=VideoResultsOut)
async def get_results(
    video_id: str,
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """Return all per-frame analysis results for a completed video."""
    video = await _get_video_or_404(video_id, teacher, db)
    frames = (await db.execute(
        select(FrameResult)
        .where(FrameResult.video_id == video_id)
        .order_by(FrameResult.frame_number)
    )).scalars().all()
    return VideoResultsOut(
        video_id=video.id,
        filename=video.original_filename,
        status=video.status,
        total_frames_analyzed=len(frames),
        duration_seconds=video.duration_seconds,
        result_video_url=video.result_video_url,
        results=[FrameResultOut.model_validate(f) for f in frames],
    )


@router.get("/engagement-summary/{video_id}", response_model=EngagementSummaryOut)
async def engagement_summary(
    video_id: str,
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """Return aggregated engagement metrics and charts data for a completed video."""
    video = await _get_video_or_404(video_id, teacher, db)
    frames = (await db.execute(
        select(FrameResult)
        .where(FrameResult.video_id == video_id)
        .order_by(FrameResult.frame_number)
    )).scalars().all()
    if not frames:
        raise HTTPException(status_code=404, detail="No analysis results found for this video")

    dist = Counter(f.behavior for f in frames)
    dominant = dist.most_common(1)[0][0]

    attentive_count = sum(1 for f in frames if f.behavior in POSITIVE_BEHAVIORS)
    overall = round(attentive_count / len(frames), 4)

    # Per-frame score: fraction of students attentive in that frame (stored in raw_output).
    # Falls back to 1.0/0.0 based on dominant behavior if raw_output is missing.
    def _frame_score(f) -> float:
        if f.raw_output:
            try:
                return float(json.loads(f.raw_output).get("Attentive", 0.0))
            except Exception:
                pass
        return 1.0 if f.behavior in POSITIVE_BEHAVIORS else 0.0

    scores = [_frame_score(f) for f in frames]

    timeline = [
        {"timestamp": f.timestamp_ms / 1000, "behavior": f.behavior, "confidence": round(f.confidence, 4)}
        for f in frames
    ]
    engagement_over_time = [
        {"timestamp": f.timestamp_ms / 1000, "score": round(s, 4)}
        for f, s in zip(frames, scores)
    ]

    return EngagementSummaryOut(
        video_id=video.id,
        overall_engagement_score=overall,
        dominant_behavior=dominant,
        behavior_distribution=dict(dist),
        timeline=timeline,
        engagement_over_time=engagement_over_time,
    )


@router.get("/student-results/{video_id}", response_model=List[StudentTrackResultOut])
async def get_student_results(
    video_id: str,
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """Return per-student (DeepSORT track) attention summaries for a completed video."""
    video = await _get_video_or_404(video_id, teacher, db)
    records = (await db.execute(
        select(StudentTrackResult)
        .where(StudentTrackResult.video_id == video_id)
        .order_by(StudentTrackResult.track_id)
    )).scalars().all()
    out = []
    for r in records:
        att_pct = round(r.attentive_frames / r.total_frames * 100, 1) if r.total_frames > 0 else 0.0
        photo_url = f"/student-photos/{video_id}/student_{r.track_id}.jpg" if r.photo_path else None
        out.append(StudentTrackResultOut(
            id                 = r.id,
            video_id           = r.video_id,
            track_id           = r.track_id,
            total_frames       = r.total_frames,
            attentive_frames   = r.attentive_frames,
            sleeping_frames    = r.sleeping_frames,
            distraction_events = r.distraction_events,
            avg_confidence     = round(r.avg_confidence, 3),
            dominant_behavior  = r.dominant_behavior,
            attention_pct      = att_pct,
            photo_url          = photo_url,
        ))
    return out

