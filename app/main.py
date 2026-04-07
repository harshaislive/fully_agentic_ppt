from __future__ import annotations

import html
import os
import uuid

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import PresentationAgent
from .models import SlidePayload
from .presentation_store import BASE_DIR, load_presentation
from .session_manager import SessionManager


load_dotenv()


app = FastAPI(title="Simple Agentic PPT")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = SessionManager()
agent = PresentationAgent()

static_dir = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")
app.mount("/fonts", StaticFiles(directory=BASE_DIR / "fonts"), name="fonts")


class StartResponse(BaseModel):
    ok: bool
    session_id: str


class MessageRequest(BaseModel):
    session_id: str
    message: str
    viewer_name: str = "there"


class VoiceSessionRequest(BaseModel):
    session_id: str
    viewer_name: str = "there"


class VoiceToolRequest(BaseModel):
    session_id: str
    viewer_name: str = "there"
    user_request: str = ""
    note: str = ""


@app.get("/", response_class=HTMLResponse)
async def viewer() -> HTMLResponse:
    content = (static_dir / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content)


@app.get("/api/presentations/{presentation_id}")
async def get_presentation(presentation_id: str) -> dict:
    presentation = load_presentation(presentation_id)
    return {
        "id": presentation.presentation_id,
        "title": presentation.title,
        "subtitle": presentation.subtitle,
        "sections": len(presentation.sections),
        "voice_enabled": _xai_key_configured(),
    }


@app.post("/api/start/{presentation_id}", response_model=StartResponse)
async def start_presentation(
    presentation_id: str,
    name: str = "there",
    session: str | None = None,
) -> StartResponse:
    try:
        presentation = load_presentation(presentation_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    session_id = session or f"sess_{uuid.uuid4().hex[:12]}"
    state = manager.get_state(session_id)
    state["presentation_id"] = presentation_id
    state["viewer_name"] = name
    state["slides"] = []
    state["history"] = [{"role": "system", "content": "Presentation started."}]

    try:
        slide = await agent.create_opening_slide(
            presentation=presentation,
            viewer_name=name,
            session_id=session_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent start failed: {exc}") from exc
    state["slides"].append(slide)
    await manager.send(session_id, _slide_event(slide, presentation.title))
    return StartResponse(ok=True, session_id=session_id)


@app.post("/api/message/{presentation_id}")
async def send_message(presentation_id: str, request: MessageRequest) -> dict:
    try:
        presentation = load_presentation(presentation_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    state = manager.get_state(request.session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown session.")
    state.setdefault("history", []).append({"role": "user", "content": request.message})

    try:
        slide = await agent.respond(
            presentation=presentation,
            viewer_name=request.viewer_name,
            session_id=request.session_id,
            user_message=request.message,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent response failed: {exc}") from exc
    state.setdefault("slides", []).append(slide)
    state.setdefault("history", []).append({"role": "assistant", "content": slide.speaker_notes})
    await manager.send(request.session_id, _slide_event(slide, presentation.title))
    return {"ok": True, "speaker_notes": slide.speaker_notes, "history": state["history"]}


@app.post("/api/next/{presentation_id}")
async def next_slide(presentation_id: str, request: MessageRequest) -> dict:
    try:
        presentation = load_presentation(presentation_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    state = manager.get_state(request.session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown session.")

    status = agent.session_status(
        presentation=presentation,
        viewer_name=request.viewer_name,
        session_id=request.session_id,
    )
    if status["completed"]:
        return {"ok": True, "done": True, "history": state.get("history", [])}
    if status["awaiting_reply"] and not _is_continue_message(request.message):
        return {"ok": True, "done": False, "awaiting_reply": True, "history": state.get("history", [])}
    if status["awaiting_reply"]:
        agent.dismiss_pause(
            presentation=presentation,
            viewer_name=request.viewer_name,
            session_id=request.session_id,
        )

    slide = await agent.create_next_slide(
        presentation=presentation,
        viewer_name=request.viewer_name,
        session_id=request.session_id,
    )
    if slide is None:
        state.setdefault("history", []).append({"role": "system", "content": "Presentation completed."})
        return {"ok": True, "done": True, "history": state["history"]}

    state.setdefault("slides", []).append(slide)
    state.setdefault("history", []).append({"role": "assistant", "content": slide.speaker_notes})
    await manager.send(request.session_id, _slide_event(slide, presentation.title))
    return {
        "ok": True,
        "done": False,
        "awaiting_reply": slide.expects_reply,
        "slide": _slide_result(slide, presentation.title),
        "history": state["history"],
    }


@app.post("/api/voice/session/{presentation_id}")
async def create_voice_session(presentation_id: str, request: VoiceSessionRequest) -> dict:
    if not _xai_key_configured():
        raise HTTPException(status_code=503, detail="XAI_API_KEY is not configured.")

    try:
        presentation = load_presentation(presentation_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    state = manager.get_state(request.session_id)
    state["presentation_id"] = presentation_id
    state["viewer_name"] = request.viewer_name
    state.setdefault("slides", [])
    state.setdefault("history", [])

    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            "https://api.x.ai/v1/realtime/client_secrets",
            headers={
                "Authorization": f"Bearer {os.getenv('XAI_API_KEY')}",
                "Content-Type": "application/json",
            },
            json={"expires_after": {"seconds": 300}},
        )

    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"xAI token request failed: {response.text}")

    token_payload = response.json()
    return {
        "session_id": request.session_id,
        "client_secret": _extract_client_secret(token_payload),
        "ws_url": "wss://api.x.ai/v1/realtime",
        "voice": os.getenv("XAI_VOICE", "ara"),
        "model": os.getenv("XAI_VOICE_MODEL", os.getenv("XAI_MODEL", "grok-4")),
        "instructions": _voice_instructions(presentation.title, request.viewer_name),
        "tools": _voice_tools_schema(),
    }


@app.post("/api/voice/tools/{presentation_id}/start")
async def voice_tool_start(presentation_id: str, request: VoiceToolRequest) -> dict:
    try:
        presentation = load_presentation(presentation_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    state = manager.get_state(request.session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown session.")

    slides = state.setdefault("slides", [])
    if slides:
        slide = slides[-1]
    else:
        slide = await agent.create_opening_slide(
            presentation=presentation,
            viewer_name=request.viewer_name,
            session_id=request.session_id,
        )
        slides.append(slide)
        state.setdefault("history", []).append({"role": "assistant", "content": slide.speaker_notes})

    payload = _slide_event(slide, presentation.title)
    await manager.send(request.session_id, payload)
    return {
        "ok": True,
        "slide": _slide_result(slide, presentation.title),
    }


@app.post("/api/voice/tools/{presentation_id}/build-slide")
async def voice_tool_build_slide(presentation_id: str, request: VoiceToolRequest) -> dict:
    try:
        presentation = load_presentation(presentation_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    state = manager.get_state(request.session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown session.")
    state.setdefault("history", []).append({"role": "user", "content": request.user_request})

    if _is_continue_message(request.user_request):
        status = agent.session_status(
            presentation=presentation,
            viewer_name=request.viewer_name,
            session_id=request.session_id,
        )
        if status["completed"]:
            return {"ok": True, "done": True}
        if status["awaiting_reply"]:
            agent.dismiss_pause(
                presentation=presentation,
                viewer_name=request.viewer_name,
                session_id=request.session_id,
            )
        slide = await agent.create_next_slide(
            presentation=presentation,
            viewer_name=request.viewer_name,
            session_id=request.session_id,
        )
        if slide is None:
            state.setdefault("history", []).append({"role": "system", "content": "Presentation completed."})
            return {"ok": True, "done": True}
        state.setdefault("slides", []).append(slide)
        state.setdefault("history", []).append({"role": "assistant", "content": slide.speaker_notes})
        payload = _slide_event(slide, presentation.title)
        await manager.send(request.session_id, payload)
        return {
            "ok": True,
            "slide": _slide_result(slide, presentation.title),
        }

    slide = await agent.respond(
        presentation=presentation,
        viewer_name=request.viewer_name,
        session_id=request.session_id,
        user_message=request.user_request,
    )
    state.setdefault("slides", []).append(slide)
    state.setdefault("history", []).append({"role": "assistant", "content": slide.speaker_notes})
    payload = _slide_event(slide, presentation.title)
    await manager.send(request.session_id, payload)
    return {
        "ok": True,
        "slide": _slide_result(slide, presentation.title),
    }


@app.post("/api/voice/tools/{presentation_id}/current-slide")
async def voice_tool_current_slide(presentation_id: str, request: VoiceToolRequest) -> dict:
    try:
        presentation = load_presentation(presentation_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    state = manager.get_state(request.session_id)
    slides = state.get("slides", []) if state else []
    if not slides:
        raise HTTPException(status_code=404, detail="No slide has been created yet.")
    slide = slides[-1]
    return {
        "ok": True,
        "slide": _slide_result(slide, presentation.title),
    }


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
    await manager.connect(session_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await manager.disconnect(session_id)


@app.get("/api/history/{session_id}")
async def get_history(session_id: str) -> dict:
    state = manager.get_state(session_id)
    return {"session_id": session_id, "history": state.get("history", [])}


def _slide_event(slide: SlidePayload, deck_title: str) -> dict:
    return {
        "type": "NEW_SLIDE",
        "html": render_slide_html(slide, deck_title),
        "speakerNotes": slide.speaker_notes,
        "slide": _slide_result(slide, deck_title),
    }


def _is_continue_message(message: str) -> bool:
    normalized = message.strip().lower()
    return normalized in {"continue", "keep going", "go on", "next"}


def _slide_result(slide: SlidePayload, deck_title: str) -> dict:
    return {
        "heading": slide.heading,
        "summary": slide.summary,
        "speaker_notes": slide.speaker_notes,
        "came_from": slide.came_from,
        "going_to": slide.going_to,
        "section_title": slide.section_title,
        "suggested_actions": slide.suggested_actions,
        "flow_role": slide.flow_role,
        "expects_reply": slide.expects_reply,
        "prompt_hint": slide.prompt_hint,
        "media_url": slide.media_url,
        "media_kind": slide.media_kind,
        "html": render_slide_html(slide, deck_title),
    }


def _extract_client_secret(payload: dict) -> str:
    for key in ("value", "client_secret", "secret"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    client_secret = payload.get("client_secret")
    if isinstance(client_secret, dict):
        for key in ("value", "secret"):
            value = client_secret.get(key)
            if isinstance(value, str) and value:
                return value
    raise HTTPException(status_code=502, detail="xAI ephemeral token response format was not recognized.")


def _voice_instructions(deck_title: str, viewer_name: str) -> str:
    return (
        f"You are the live voice host for the presentation '{deck_title}'. "
        f"You are speaking to {viewer_name}. "
        "Sound deeply human: warm, assured, perceptive, and calm. "
        "Do not sound like a customer support bot, a meditation app, or a sales presenter. "
        "Speak like an intelligent founder or creative director guiding one person through an idea with taste and conviction. "
        "Vary sentence length. Use occasional pauses and light emphasis. Avoid repetitive transitions. "
        "At the beginning of the session, call start_presentation before giving the substantive explanation. "
        "The presentation has a main narrative arc and occasional reflective pause slides. "
        "When you reach a reflective pause, ask the question naturally and then stop. "
        "If the user says continue, keep going, next, or go on, resume the main narrative rather than creating a detour. "
        "For each user question, navigation request, or clarification request, call build_slide first with the user's request, then speak from the returned slide. "
        "Use get_current_slide only when you need orientation. "
        "Keep spoken explanations concise, natural, and vivid. "
        "Never mention tools, JSON, functions, or implementation details."
    )


def _voice_tools_schema() -> list[dict]:
    return [
        {
            "type": "function",
            "name": "start_presentation",
            "description": "Start the presentation and return the opening slide.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_request": {
                        "type": "string",
                        "description": "Optional opening framing for the audience.",
                    }
                },
                "required": [],
            },
        },
        {
            "type": "function",
            "name": "build_slide",
            "description": "Create or update the current slide based on the latest user request.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_request": {
                        "type": "string",
                        "description": "The user's spoken request or question.",
                    }
                },
                "required": ["user_request"],
            },
        },
        {
            "type": "function",
            "name": "get_current_slide",
            "description": "Return the current slide without changing it.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    ]


def _xai_key_configured() -> bool:
    api_key = (os.getenv("XAI_API_KEY") or "").strip()
    return bool(api_key) and api_key != "your_xai_api_key_here"


def render_slide_html(slide: SlidePayload, deck_title: str) -> str:
    heading = html.escape(slide.heading)
    summary = html.escape(slide.summary)
    deck = html.escape(deck_title)
    came_from = html.escape(slide.came_from)
    going_to = html.escape(slide.going_to)
    media_html = ""
    if slide.media_url:
        safe_url = html.escape(slide.media_url, quote=True)
        if slide.media_kind == "video":
            media_html = (
                f'<video src="{safe_url}" autoplay muted loop playsinline '
                'class="media-frame__asset"></video>'
            )
        else:
            media_html = f'<img src="{safe_url}" alt="{heading}" class="media-frame__asset" />'

    return f"""
    <article class="slide-card">
      <div class="slide-card__path">{came_from if came_from else deck}</div>
      <h1 class="slide-card__title">{heading}</h1>
      <div class="media-frame">{media_html}</div>
      <p class="slide-card__summary">{summary}</p>
      <div class="slide-card__next">{going_to if going_to else ""}</div>
    </article>
    """
