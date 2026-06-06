"""
Dashboard route — GET /dashboard
"""
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import func, select
from collections import Counter

from app.core.database import get_db
from app.models.models import User, Video, FrameResult
from app.schemas.schemas import DashboardOut
from app.services.auth_service import get_current_user

router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard", response_model=DashboardOut)
async def get_dashboard(
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """Return overview stats and recent videos for the authenticated teacher."""
    # SQL aggregates — avoid loading all rows into Python
    status_stmt = (
        select(Video.status, func.count(Video.id).label("cnt"))
        .where(Video.teacher_id == teacher.id)
        .group_by(Video.status)
    )
    status_counts = (await db.execute(status_stmt)).all()
    counts = {row.status: row.cnt for row in status_counts}
    total = sum(counts.values())

    total_frames = (await db.scalar(
        select(func.sum(Video.processed_frames)).where(Video.teacher_id == teacher.id)
    )) or 0

    recent_videos = (await db.execute(
        select(Video)
        .where(Video.teacher_id == teacher.id)
        .order_by(Video.upload_time.desc())
        .limit(10)
    )).scalars().all()

    # Behavior distribution — limit to top 5
    behaviors = (await db.execute(
        select(FrameResult.behavior)
        .join(Video, FrameResult.video_id == Video.id)
        .where(Video.teacher_id == teacher.id)
    )).all()
    top_behaviors = dict(Counter(b.behavior for b in behaviors).most_common(5))

    return DashboardOut(
        stats={
            "total_videos":      total,
            "completed_videos":  counts.get("completed", 0),
            "processing_videos": counts.get("processing", 0),
            "pending_videos":    counts.get("pending", 0),
            "failed_videos":     counts.get("failed", 0),
            "total_analyses":    total_frames,
        },
        recent_videos=recent_videos,
        top_behaviors=top_behaviors,
    )

