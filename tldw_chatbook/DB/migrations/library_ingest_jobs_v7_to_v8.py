"""Admit skipped jobs without changing existing identifiers or metadata."""

from ..recovery_core_schema import (
    INGEST_JOBS_V7_TO_V8_SQL as MIGRATION,
    INGEST_JOBS_V8_TABLE_SQL as CREATE_INGEST_JOBS_V8,
)

__all__ = ["CREATE_INGEST_JOBS_V8", "MIGRATION"]
