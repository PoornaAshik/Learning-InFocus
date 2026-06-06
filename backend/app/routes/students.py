"""
Student routes:
  GET  /student/{student_id}/timeline
  POST /students
  GET  /students
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List

from app.core.database import get_db
from app.models.models import Student, User
from app.schemas.schemas import StudentCreate, StudentOut
from app.services.auth_service import get_current_user

router = APIRouter(tags=["Students"])


@router.get("/student/{student_id}/timeline")
async def student_timeline(
    student_id: str,
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    """Placeholder — returns empty timeline. Extend when students are linked to frame results."""
    student = await db.scalar(
        select(Student).where(
            Student.id == student_id,
            Student.teacher_id == teacher.id,
        )
    )
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    return {
        "student_id": student.id,
        "name": student.name,
        "class_name": student.class_name,
        "timeline": [],  # Populated when YOLO tracking is enabled
    }


@router.post("/students", response_model=StudentOut, status_code=201)
async def create_student(
    data: StudentCreate,
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    student = Student(name=data.name, class_name=data.class_name, teacher_id=teacher.id)
    db.add(student)
    await db.commit()
    await db.refresh(student)
    return student


@router.get("/students", response_model=List[StudentOut])
async def list_students(
    db: AsyncSession = Depends(get_db),
    teacher: User = Depends(get_current_user),
):
    result = await db.execute(select(Student).where(Student.teacher_id == teacher.id))
    return result.scalars().all()

