"""
Database engine and session management using SQLAlchemy.
Supports both SQLite (dev) and PostgreSQL (prod) via DATABASE_URL env var.
"""
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.declarative import declarative_base
from app.core.config import settings

database_url = settings.sqlalchemy_database_url
_is_sqlite = str(database_url).startswith("sqlite")

engine = create_async_engine(
    database_url,
    pool_pre_ping=True,
    **({"pool_size": 10, "max_overflow": 20} if not _is_sqlite else {}),
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)

Base = declarative_base()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency that provides a database session per request."""
    async with AsyncSessionLocal() as db:
        yield db
