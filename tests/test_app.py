from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import app, manager
from app.models import SlidePayload


client = TestClient(app)


def test_presentation_metadata() -> None:
    response = client.get("/api/presentations/pres_10percent")
    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == "pres_10percent"
    assert payload["title"] == "Beforest 10% Club"
    assert payload["sections"] == 10


def test_start_presentation_returns_session_and_initializes_state() -> None:
    session_id = "pytest_start_session"
    response = client.post(f"/api/start/pres_10percent?name=Tester&session={session_id}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["session_id"] == session_id

    state = manager.get_state(session_id)
    assert state["presentation_id"] == "pres_10percent"
    assert state["viewer_name"] == "Tester"
    assert len(state["slides"]) == 1
    assert state["slides"][0].heading == "The Art of Return"
    assert state["slides"][0].suggested_actions
    assert state["history"][0]["role"] == "system"


def test_voice_session_returns_ephemeral_bootstrap(monkeypatch) -> None:
    async def fake_post(self, url, headers=None, json=None):  # noqa: ANN001
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"value": "ephemeral_secret_for_test", "expires_at": 1775562243},
            text='{"value":"ephemeral_secret_for_test"}',
        )

    monkeypatch.setenv("XAI_API_KEY", "test_key")
    monkeypatch.setattr("httpx.AsyncClient.post", fake_post, raising=True)

    response = client.post(
        "/api/voice/session/pres_10percent",
        json={"session_id": "pytest_voice_session", "viewer_name": "Tester"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["client_secret"] == "ephemeral_secret_for_test"
    assert payload["ws_url"] == "wss://api.x.ai/v1/realtime"
    assert len(payload["tools"]) == 3


def test_voice_build_slide_uses_agent_response(monkeypatch) -> None:
    session_id = "pytest_followup_session"
    manager.get_state(session_id)["slides"] = []

    async def fake_respond(*, presentation, viewer_name, session_id, user_message):  # noqa: ANN001
        assert presentation.presentation_id == "pres_10percent"
        assert viewer_name == "Tester"
        assert session_id == "pytest_followup_session"
        assert user_message == "Tell me about the sanctuaries"
        return SlidePayload(
            heading="The Sanctuaries",
            summary="A calm explanation of the sanctuary network.",
            media_url="https://example.com/sanctuary.jpg",
            media_kind="image",
            speaker_notes="Let me walk you through the sanctuaries.",
            came_from="The 10% Solution",
            going_to="The Experience",
            section_title="The Sanctuaries",
            suggested_actions=["Describe the experience", "How do I join?"],
        )

    monkeypatch.setattr("app.main.agent.respond", fake_respond, raising=True)

    response = client.post(
        "/api/voice/tools/pres_10percent/build-slide",
        json={
            "session_id": session_id,
            "viewer_name": "Tester",
            "user_request": "Tell me about the sanctuaries",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["slide"]["heading"] == "The Sanctuaries"
    assert payload["slide"]["came_from"] == "The 10% Solution"
    assert payload["slide"]["going_to"] == "The Experience"
    assert payload["slide"]["suggested_actions"][0] == "Describe the experience"
    assert "sanctuary.jpg" in payload["slide"]["html"]


def test_history_route_returns_messages() -> None:
    session_id = "pytest_history_session"
    state = manager.get_state(session_id)
    state["history"] = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]

    response = client.get(f"/api/history/{session_id}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == session_id
    assert len(payload["history"]) == 2


def test_next_slide_route_advances_main_narrative() -> None:
    session_id = "pytest_next_session"
    start = client.post(f"/api/start/pres_10percent?name=Tester&session={session_id}")
    assert start.status_code == 200

    response = client.post(
        "/api/next/pres_10percent",
        json={"session_id": session_id, "message": "continue", "viewer_name": "Tester"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["done"] is False
    assert payload["slide"]["heading"] == "The Great Disconnect"
    assert payload["slide"]["flow_role"] == "main"


def test_next_slide_pauses_on_reflective_question_until_reply() -> None:
    session_id = "pytest_question_pause_session"
    start = client.post(f"/api/start/pres_10percent?name=Tester&session={session_id}")
    assert start.status_code == 200

    client.post(
        "/api/next/pres_10percent",
        json={"session_id": session_id, "message": "continue", "viewer_name": "Tester"},
    )
    main_response = client.post(
        "/api/next/pres_10percent",
        json={"session_id": session_id, "message": "continue", "viewer_name": "Tester"},
    )
    assert main_response.status_code == 200
    assert main_response.json()["slide"]["flow_role"] == "main"

    question_response = client.post(
        "/api/next/pres_10percent",
        json={"session_id": session_id, "message": "continue", "viewer_name": "Tester"},
    )
    assert question_response.status_code == 200
    question_payload = question_response.json()
    assert question_payload["slide"]["flow_role"] == "question"
    assert question_payload["slide"]["expects_reply"] is True

    paused_response = client.post(
        "/api/next/pres_10percent",
        json={"session_id": session_id, "message": "hold on", "viewer_name": "Tester"},
    )
    assert paused_response.status_code == 200
    paused_payload = paused_response.json()
    assert paused_payload["awaiting_reply"] is True
    assert paused_payload["done"] is False

    resumed_response = client.post(
        "/api/next/pres_10percent",
        json={"session_id": session_id, "message": "continue", "viewer_name": "Tester"},
    )
    assert resumed_response.status_code == 200
    resumed_payload = resumed_response.json()
    assert resumed_payload["done"] is False
    assert resumed_payload["slide"]["flow_role"] == "main"


def test_voice_continue_resumes_main_flow(monkeypatch) -> None:
    session_id = "pytest_voice_continue_session"
    state = manager.get_state(session_id)
    state["presentation_id"] = "pres_10percent"
    state["viewer_name"] = "Tester"
    state["slides"] = []
    state["history"] = []

    def fake_session_status(*, presentation, viewer_name, session_id):  # noqa: ANN001
        assert presentation.presentation_id == "pres_10percent"
        assert viewer_name == "Tester"
        assert session_id == "pytest_voice_continue_session"
        return {"current_index": 2, "awaiting_reply": True, "completed": False, "has_started": True}

    def fake_dismiss_pause(*, presentation, viewer_name, session_id):  # noqa: ANN001
        assert presentation.presentation_id == "pres_10percent"
        assert viewer_name == "Tester"
        assert session_id == "pytest_voice_continue_session"
        return True

    async def fake_create_next_slide(*, presentation, viewer_name, session_id):  # noqa: ANN001
        assert presentation.presentation_id == "pres_10percent"
        assert viewer_name == "Tester"
        assert session_id == "pytest_voice_continue_session"
        return SlidePayload(
            heading="The 10% Solution",
            summary="A simple rhythm that turns retreat into a livable practice.",
            media_url="https://example.com/solution.jpg",
            media_kind="image",
            speaker_notes="Let me continue with the practical structure.",
            came_from="Nature Changes the Self",
            going_to="The Sanctuaries",
            section_title="The 10% Solution",
            suggested_actions=["Show me the sanctuaries"],
            flow_role="main",
            expects_reply=False,
        )

    monkeypatch.setattr("app.main.agent.session_status", fake_session_status, raising=True)
    monkeypatch.setattr("app.main.agent.dismiss_pause", fake_dismiss_pause, raising=True)
    monkeypatch.setattr("app.main.agent.create_next_slide", fake_create_next_slide, raising=True)

    response = client.post(
        "/api/voice/tools/pres_10percent/build-slide",
        json={
            "session_id": session_id,
            "viewer_name": "Tester",
            "user_request": "continue",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["slide"]["heading"] == "The 10% Solution"
    assert payload["slide"]["flow_role"] == "main"
    assert payload["slide"]["expects_reply"] is False
