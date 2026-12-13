"""FastAPI dependency helpers."""

from __future__ import annotations

from fastapi import Request

from graphpilot.api.lifespan import AppRuntimeState


def get_runtime_state(request: Request) -> AppRuntimeState:
    return request.app.state.runtime
