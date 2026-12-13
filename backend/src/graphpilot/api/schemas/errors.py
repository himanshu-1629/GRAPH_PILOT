"""Structured error response schema for GraphPilot API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ApiErrorDetail(BaseModel):
    field: str | None = None
    message: str


class ApiErrorResponse(BaseModel):
    error_code: str = Field(description="Machine-readable error code.")
    message: str = Field(description="Human-readable safe error description.")
    details: list[ApiErrorDetail] | list[dict[str, Any]] = Field(default_factory=list)
