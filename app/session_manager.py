from __future__ import annotations

import asyncio
from collections import defaultdict

from fastapi import WebSocket


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, WebSocket] = {}
        self._lock = asyncio.Lock()
        self._session_state: dict[str, dict] = defaultdict(dict)

    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._sessions[session_id] = websocket

    async def disconnect(self, session_id: str) -> None:
        async with self._lock:
            self._sessions.pop(session_id, None)

    async def send(self, session_id: str, payload: dict) -> None:
        websocket = self._sessions.get(session_id)
        if websocket is not None:
            await websocket.send_json(payload)

    def get_state(self, session_id: str) -> dict:
        return self._session_state[session_id]
