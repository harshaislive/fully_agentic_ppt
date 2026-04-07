from __future__ import annotations

import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from textwrap import shorten
import ast

from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend
from langchain.tools import tool
from langchain_xai import ChatXAI
from langgraph.checkpoint.memory import InMemorySaver

from .models import MediaItem, Presentation, SlidePayload


@dataclass(slots=True)
class AgentSession:
    agent: Any
    config: dict[str, Any]
    slides: list[SlidePayload] = field(default_factory=list)
    prefetched: dict[str, SlidePayload] = field(default_factory=dict)
    pending_question_for_index: int | None = None
    current_index: int = -1
    awaiting_reply: bool = False
    completed: bool = False
    visited_main_indices: set[int] = field(default_factory=set)


class PresentationAgent:
    def __init__(self) -> None:
        self._sessions: dict[str, AgentSession] = {}

    async def create_opening_slide(
        self,
        *,
        presentation: Presentation,
        viewer_name: str,
        session_id: str,
    ) -> SlidePayload:
        session = self._get_or_create_session(
            presentation=presentation,
            viewer_name=viewer_name,
            session_id=session_id,
        )
        slide = await self._generate_main_slide(
            session=session,
            presentation=presentation,
            viewer_name=viewer_name,
            section_index=0,
        )
        session.slides.append(slide)
        session.current_index = 0
        session.awaiting_reply = False
        session.completed = len(presentation.sections) <= 1
        session.visited_main_indices = {0}
        self.prefetch_likely_next(
            presentation=presentation,
            session_id=session_id,
            current_section_title=slide.section_title,
        )
        return slide

    async def create_next_slide(
        self,
        *,
        presentation: Presentation,
        viewer_name: str,
        session_id: str,
    ) -> SlidePayload | None:
        session = self._get_or_create_session(
            presentation=presentation,
            viewer_name=viewer_name,
            session_id=session_id,
        )
        if session.completed:
            return None
        if session.pending_question_for_index is not None:
            question_index = session.pending_question_for_index
            session.pending_question_for_index = None
            slide = await self._generate_question_slide(
                session=session,
                presentation=presentation,
                anchor_index=question_index,
            )
            session.slides.append(slide)
            session.awaiting_reply = True
            return slide

        remaining_indices = [
            index for index in range(len(presentation.sections))
            if index not in session.visited_main_indices
        ]
        if not remaining_indices:
            session.completed = True
            return None
        chosen_index = await self._choose_next_main_index(
            session=session,
            presentation=presentation,
            viewer_name=viewer_name,
            remaining_indices=remaining_indices,
        )
        next_index = chosen_index if chosen_index in remaining_indices else remaining_indices[0]
        slide = await self._generate_main_slide(
            session=session,
            presentation=presentation,
            viewer_name=viewer_name,
            section_index=next_index,
        )
        session.slides.append(slide)
        session.current_index = next_index
        session.awaiting_reply = False
        session.visited_main_indices.add(next_index)
        if self._should_insert_question(presentation, next_index):
            session.pending_question_for_index = next_index
        elif next_index >= len(presentation.sections) - 1:
            session.completed = True
        self.prefetch_likely_next(
            presentation=presentation,
            session_id=session_id,
            current_section_title=slide.section_title,
        )
        return slide

    async def _choose_next_main_index(
        self,
        *,
        session: AgentSession,
        presentation: Presentation,
        viewer_name: str,
        remaining_indices: list[int],
    ) -> int:
        if not _llm_available():
            return remaining_indices[0]
        last_slide = session.slides[-1] if session.slides else None
        remaining = [
            {
                "index": index,
                "title": presentation.sections[index].title,
                "body": shorten(_normalize_text(presentation.sections[index].body), width=240, placeholder="..."),
            }
            for index in remaining_indices
        ]
        try:
            result = await session.agent.ainvoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Choose the next main section for {viewer_name}. "
                                f"Current slide: {last_slide.heading if last_slide else presentation.title}. "
                                f"Remaining main sections: {remaining}. "
                                "Reply with only the integer index of the single best next section."
                            ),
                        }
                    ]
                },
                config=session.config,
            )
        except Exception:
            return remaining_indices[0]

        messages = result.get("messages", [])
        if not messages:
            return remaining_indices[0]
        content = getattr(messages[-1], "content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        try:
            selected = int(str(content).strip())
        except (TypeError, ValueError):
            return remaining_indices[0]
        return selected if selected in remaining_indices else remaining_indices[0]

    async def respond(
        self,
        *,
        presentation: Presentation,
        viewer_name: str,
        session_id: str,
        user_message: str,
    ) -> SlidePayload:
        session = self._get_or_create_session(
            presentation=presentation,
            viewer_name=viewer_name,
            session_id=session_id,
        )
        session.awaiting_reply = False
        prefetched = session.prefetched.pop(user_message.strip().lower(), None)
        if prefetched is not None:
            prefetched.flow_role = "detour"
            session.slides.append(prefetched)
            self.prefetch_likely_next(
                presentation=presentation,
                session_id=session_id,
                current_section_title=prefetched.section_title or prefetched.heading,
            )
            return prefetched
        session.config["last_slide_box"]["value"] = None
        result = await session.agent.ainvoke(
            {"messages": [{"role": "user", "content": user_message}]},
            config=session.config,
        )
        slide = self._finalize_session_slide(session, result)
        self.prefetch_likely_next(
            presentation=presentation,
            session_id=session_id,
            current_section_title=slide.section_title or slide.heading,
        )
        return slide

    def session_status(
        self,
        *,
        presentation: Presentation,
        viewer_name: str,
        session_id: str,
    ) -> dict[str, Any]:
        session = self._get_or_create_session(
            presentation=presentation,
            viewer_name=viewer_name,
            session_id=session_id,
        )
        return {
            "current_index": session.current_index,
            "awaiting_reply": session.awaiting_reply,
            "completed": session.completed,
            "has_started": session.current_index >= 0,
        }

    def dismiss_pause(
        self,
        *,
        presentation: Presentation,
        viewer_name: str,
        session_id: str,
    ) -> bool:
        session = self._get_or_create_session(
            presentation=presentation,
            viewer_name=viewer_name,
            session_id=session_id,
        )
        was_waiting = session.awaiting_reply
        session.awaiting_reply = False
        return was_waiting

    async def _generate_main_slide(
        self,
        *,
        session: AgentSession,
        presentation: Presentation,
        viewer_name: str,
        section_index: int,
    ) -> SlidePayload:
        section = presentation.sections[section_index]
        next_title = (
            presentation.sections[section_index + 1].title
            if section_index < len(presentation.sections) - 1
            else ""
        )
        came_from = presentation.title if section_index == 0 else presentation.sections[section_index - 1].title
        if not _llm_available():
            return self._build_main_slide(
                presentation=presentation,
                section_index=section_index,
                viewer_name=viewer_name,
            )
        session.config["last_slide_box"]["value"] = None
        try:
            result = await session.agent.ainvoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Advance the main presentation to section {section_index + 1}: '{section.title}'. "
                                f"Viewer name: {viewer_name}. "
                                f"Came from: {came_from}. Next likely direction: {next_title or 'end of presentation'}. "
                                f"Section source material: {section.body} "
                                f"Call create_slide exactly once with flow_role='main', expects_reply=False, "
                                f"section_title='{section.title}', came_from='{came_from}', going_to='{next_title}', "
                                f"media_ref='{section.media_hint or section.title}', and a concise list of suggested actions."
                            ),
                        }
                    ]
                },
                config=session.config,
            )
        except Exception:
            return self._build_main_slide(
                presentation=presentation,
                section_index=section_index,
                viewer_name=viewer_name,
            )
        slide = self._finalize_session_slide(session, result)
        if slide.heading == "Presentation Update":
            return self._build_main_slide(
                presentation=presentation,
                section_index=section_index,
                viewer_name=viewer_name,
            )
        return slide

    async def _generate_question_slide(
        self,
        *,
        session: AgentSession,
        presentation: Presentation,
        anchor_index: int,
    ) -> SlidePayload:
        section = presentation.sections[anchor_index]
        question, hint = _reflective_prompt_for_section(section.title)
        next_title = _next_section_title(presentation, section.title)
        options = _reflective_options_for_section(section.title)
        if not _llm_available():
            return self._build_question_slide(
                presentation=presentation,
                anchor_index=anchor_index,
            )
        session.config["last_slide_box"]["value"] = None
        try:
            result = await session.agent.ainvoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Create a reflective pause slide for the section '{section.title}'. "
                                f"The question should center on: {question}. "
                                f"The supporting hint is: {hint}. "
                                f"Call create_slide exactly once with flow_role='question', expects_reply=True, "
                                f"prompt_hint='{question}', heading='{question}', summary='{hint}', "
                                f"section_title='{section.title}', came_from='{section.title}', going_to='{next_title}', "
                                f"media_ref='{section.media_hint or section.title}', "
                                f"and suggested_actions={options!r}."
                            ),
                        }
                    ]
                },
                config=session.config,
            )
        except Exception:
            return self._build_question_slide(
                presentation=presentation,
                anchor_index=anchor_index,
            )
        slide = self._finalize_session_slide(session, result)
        if slide.heading == "Presentation Update":
            return self._build_question_slide(
                presentation=presentation,
                anchor_index=anchor_index,
            )
        return slide

    def prefetch_likely_next(
        self,
        *,
        presentation: Presentation,
        session_id: str,
        current_section_title: str,
    ) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        session.prefetched.clear()
        for action in _suggested_actions_for_section(presentation, current_section_title):
            section = _find_section_for_prompt(presentation, action)
            if section is None:
                continue
            media = _resolve_media(presentation.media, section.media_hint or section.title)
            slide = SlidePayload(
                heading=section.title,
                summary=shorten(_normalize_text(section.body), width=280, placeholder="..."),
                media_url=media.url if media else None,
                media_kind=media.kind if media else "image",
                speaker_notes=shorten(_normalize_text(section.body), width=220, placeholder="..."),
                section_title=section.title,
                came_from=current_section_title,
                going_to=_next_section_title(presentation, section.title),
                suggested_actions=_suggested_actions_for_section(presentation, section.title),
                flow_role="detour",
            )
            session.prefetched[action.strip().lower()] = slide

    def _get_or_create_session(
        self,
        *,
        presentation: Presentation,
        viewer_name: str,
        session_id: str,
    ) -> AgentSession:
        existing = self._sessions.get(session_id)
        if existing is not None:
            return existing

        presentation_dir = Path(presentation.config["presentation_dir"])
        memory_dir = presentation_dir / "memory"
        memory_dir.mkdir(parents=True, exist_ok=True)
        memory_file = memory_dir / "AGENTS.md"
        if not memory_file.exists():
            memory_file.write_text(_default_memory_seed(presentation), encoding="utf-8")
        learnings_file = memory_dir / "LEARNINGS.md"
        if not learnings_file.exists():
            learnings_file.write_text(_default_learnings_seed(), encoding="utf-8")
        style_file = memory_dir / "PRESENTER_STYLE.md"
        if not style_file.exists():
            style_file.write_text(_default_style_seed(), encoding="utf-8")

        last_slide_box: dict[str, SlidePayload | None] = {"value": None}

        @tool
        def presentation_context() -> str:
            """Return a concise summary of the presentation structure and constraints."""
            section_titles = [section.title for section in presentation.sections]
            return json.dumps(
                {
                    "title": presentation.title,
                    "subtitle": presentation.subtitle,
                    "viewer_name": viewer_name,
                    "sections": section_titles,
                    "rules": [
                        "Every answer should feel like a calm human presenter.",
                        "Each slide must fit one viewport.",
                        "Each slide must have one heading, one media block, and one summary paragraph.",
                    ],
                },
                ensure_ascii=True,
            )

        @tool
        def search_media(query: str) -> str:
            """Find media options by title, note, or tags. Use this before create_slide when needed."""
            normalized = query.lower().strip()
            scored: list[tuple[int, MediaItem]] = []
            for item in presentation.media:
                haystack = " ".join([item.title, item.notes, *item.tags]).lower()
                score = sum(1 for token in normalized.split() if token and token in haystack)
                if score > 0:
                    scored.append((score, item))
            scored.sort(key=lambda row: row[0], reverse=True)
            matches = [
                {
                    "title": item.title,
                    "url": item.url,
                    "type": item.kind,
                    "notes": item.notes,
                    "tags": item.tags,
                }
                for _, item in scored[:6]
            ]
            return json.dumps(matches, ensure_ascii=True)

        @tool
        async def create_slide(
            heading: str,
            summary: str,
            speaker_notes: str,
            media_ref: str = "",
            section_title: str = "",
            came_from: str = "",
            going_to: str = "",
            flow_role: str = "detour",
            expects_reply: bool = False,
            prompt_hint: str = "",
            suggested_actions: str = "",
        ) -> str:
            """Create and push a live slide to the viewer. Call this on every turn that should update the presentation."""
            selected_media = _resolve_media(presentation.media, media_ref)
            previous_title, next_title = _resolve_navigation(
                presentation,
                section_title=section_title,
                came_from=came_from,
                going_to=going_to,
            )
            slide = SlidePayload(
                heading=heading.strip(),
                summary=summary.strip(),
                media_url=selected_media.url if selected_media else None,
                media_kind=selected_media.kind if selected_media else "image",
                speaker_notes=speaker_notes.strip(),
                came_from=previous_title,
                going_to=next_title,
                section_title=section_title.strip() or heading.strip(),
                suggested_actions=_coerce_suggested_actions(
                    suggested_actions,
                    fallback=_suggested_actions_for_section(
                        presentation,
                        section_title.strip() or heading.strip(),
                    ),
                ),
                flow_role=flow_role.strip() or "detour",
                expects_reply=expects_reply,
                prompt_hint=prompt_hint.strip(),
            )
            last_slide_box["value"] = slide
            return f"Displayed slide '{slide.heading}'."

        @tool
        def remember_context(note: str) -> str:
            """Append a lasting preference or behavioral insight to persistent agent memory."""
            existing = memory_file.read_text(encoding="utf-8").rstrip()
            updated = existing + f"\n- {note.strip()}\n"
            memory_file.write_text(updated, encoding="utf-8")
            return "Saved note to memory."

        @tool
        def save_learning(category: str, insight: str, action: str) -> str:
            """Save a structured learning so the presenter improves over time."""
            existing = learnings_file.read_text(encoding="utf-8").rstrip()
            block = (
                f"\n## {category.strip()}\n"
                f"- Insight: {insight.strip()}\n"
                f"- Action: {action.strip()}\n"
            )
            learnings_file.write_text(existing + block + "\n", encoding="utf-8")
            return "Saved structured learning."

        model = ChatXAI(
            model=_resolve_model_name(),
            temperature=0.45,
            max_tokens=900,
        )

        system_prompt = (
            "You are the live presentation agent for Beforest. "
            "Sound like a thoughtful human guide with real taste, not a chatbot. "
            "Be simple, calm, precise, and quietly confident. "
            "Avoid bland exposition. Prefer crisp, memorable phrasing over generic explanation. "
            "Read local files when you need evidence. "
            "When the user asks a question, answer it through the slide itself. "
            "Every turn must end by calling create_slide, unless the user is asking for raw implementation details. "
            "Prefer exact media matches from media.json. "
            "Keep headings short, summaries between 70 and 110 words, and speaker notes natural enough for voice narration. "
            "The UI is locked: one heading, one summary, subtle came-from text on top, subtle next-step text on bottom. "
            "When the user teaches you a durable preference, correction, or better speaking pattern, immediately call save_learning or remember_context."
        )

        agent = create_deep_agent(
            model=model,
            tools=[presentation_context, search_media, create_slide, remember_context, save_learning],
            system_prompt=system_prompt,
            memory=["/AGENTS.md", "/memory/AGENTS.md", "/memory/LEARNINGS.md", "/memory/PRESENTER_STYLE.md"],
            subagents=[],
            checkpointer=InMemorySaver(),
            backend=FilesystemBackend(root_dir=presentation_dir, virtual_mode=True),
        )

        session = AgentSession(
            agent=agent,
            config={"configurable": {"thread_id": session_id}},
        )
        session.config["last_slide_box"] = last_slide_box
        self._sessions[session_id] = session
        return session

    def _finalize_session_slide(self, session: AgentSession, result: dict[str, Any]) -> SlidePayload:
        last_slide = session.config["last_slide_box"]["value"]
        if last_slide is not None:
            session.slides.append(last_slide)
            return last_slide

        messages = result.get("messages", [])
        fallback_text = "I could not generate the next slide."
        if messages:
            last_message = messages[-1]
            content = getattr(last_message, "content", "")
            if isinstance(content, str) and content.strip():
                fallback_text = content.strip()

        slide = SlidePayload(
            heading="Presentation Update",
            summary=fallback_text,
            media_url=None,
            media_kind="image",
            speaker_notes=fallback_text,
            came_from="",
            going_to="",
            section_title="",
            suggested_actions=[],
            flow_role="detour",
            expects_reply=False,
            prompt_hint="",
        )
        session.slides.append(slide)
        return slide

    def _build_main_slide(
        self,
        *,
        presentation: Presentation,
        section_index: int,
        viewer_name: str,
    ) -> SlidePayload:
        section = presentation.sections[section_index]
        media = _resolve_media(presentation.media, section.media_hint or section.title)
        next_title = (
            presentation.sections[section_index + 1].title
            if section_index < len(presentation.sections) - 1
            else ""
        )
        came_from = presentation.title if section_index == 0 else presentation.sections[section_index - 1].title
        return SlidePayload(
            heading=section.title,
            summary=shorten(_normalize_text(section.body), width=280, placeholder="..."),
            media_url=media.url if media else None,
            media_kind=media.kind if media else "image",
            speaker_notes=(
                f"{viewer_name}, here is the next part. "
                f"{shorten(_normalize_text(section.body), width=220, placeholder='...')}"
            ),
            came_from=came_from,
            going_to=next_title,
            section_title=section.title,
            suggested_actions=_suggested_actions_for_section(presentation, section.title),
            flow_role="main",
            expects_reply=False,
            prompt_hint="",
        )

    def _build_question_slide(
        self,
        *,
        presentation: Presentation,
        anchor_index: int,
    ) -> SlidePayload:
        section = presentation.sections[anchor_index]
        question, hint = _reflective_prompt_for_section(section.title)
        media = _resolve_media(presentation.media, section.media_hint or section.title)
        return SlidePayload(
            heading=question,
            summary=hint,
            media_url=media.url if media else None,
            media_kind=media.kind if media else "image",
            speaker_notes=f"Before we move on, consider this. {question} {hint}",
            came_from=section.title,
            going_to=_next_section_title(presentation, section.title),
            section_title=section.title,
            suggested_actions=_reflective_options_for_section(section.title),
            flow_role="question",
            expects_reply=True,
            prompt_hint=question,
        )

    def _should_insert_question(self, presentation: Presentation, section_index: int) -> bool:
        return section_index in {0, 2, 5, 7} and section_index < len(presentation.sections) - 1


def _resolve_media(media_items: list[MediaItem], media_ref: str) -> MediaItem | None:
    needle = media_ref.strip().lower()
    if not needle:
        return media_items[0] if media_items else None
    for item in media_items:
        if needle in {item.url.lower(), item.title.lower()}:
            return item
    for item in media_items:
        haystack = " ".join([item.url, item.title, item.notes, *item.tags]).lower()
        if needle in haystack:
            return item
    return media_items[0] if media_items else None


def _resolve_model_name() -> str:
    return os.getenv("XAI_MODEL", "grok-4")


def _llm_available() -> bool:
    api_key = (os.getenv("XAI_API_KEY") or "").strip()
    return bool(api_key) and api_key != "your_xai_api_key_here"


def _default_memory_seed(presentation: Presentation) -> str:
    return (
        f"# {presentation.title} Agent Memory\n\n"
        "## Permanent behavior\n"
        "- Speak like a calm human presenter.\n"
        "- Use one heading, one visual, and one summary paragraph per slide.\n"
        "- Keep everything within one viewport.\n"
        "- When the user asks a question, explain it plainly first and avoid hype.\n"
    )


def _default_learnings_seed() -> str:
    return (
        "# Learning Ledger\n\n"
        "Add structured learnings here when the user corrects tone, pacing, depth, or navigation.\n"
    )


def _default_style_seed() -> str:
    return (
        "# Presenter Style\n\n"
        "- Tone: human, reflective, precise.\n"
        "- Rhythm: short spoken sentences with occasional longer reflective lines.\n"
        "- Avoid: hype, buzzwords, robotic transitions, sales language.\n"
    )


def _resolve_navigation(
    presentation: Presentation,
    *,
    section_title: str,
    came_from: str,
    going_to: str,
) -> tuple[str, str]:
    if section_title:
        titles = [section.title for section in presentation.sections]
        lowered = section_title.strip().lower()
        for index, title in enumerate(titles):
            if lowered == title.lower():
                previous_title = titles[index - 1] if index > 0 else ""
                next_title = titles[index + 1] if index < len(titles) - 1 else ""
                return previous_title, next_title
    return came_from.strip(), going_to.strip()


def _normalize_text(value: str) -> str:
    return " ".join(value.split())


def _section_titles(presentation: Presentation) -> list[str]:
    return [section.title for section in presentation.sections]


def _next_section_title(presentation: Presentation, section_title: str) -> str:
    titles = _section_titles(presentation)
    for index, title in enumerate(titles):
        if title.lower() == section_title.lower():
            return titles[index + 1] if index < len(titles) - 1 else ""
    return ""


def _suggested_actions_for_section(presentation: Presentation, section_title: str) -> list[str]:
    normalized = section_title.lower()
    if "art of return" in normalized:
        return ["What is the great disconnect?", "How does the 10% model work?", "Show me the sanctuaries"]
    if "great disconnect" in normalized:
        return ["How does nature change the self?", "Tell me about the founder", "What happens next?"]
    if "founder" in normalized or "nature changes the self" in normalized:
        return ["How does the 10% solution work?", "Show me the sanctuaries", "Who is this for?"]
    if "10% solution" in normalized:
        return ["Show me the sanctuaries", "Describe the experience", "Who is this for?"]
    if "sanctuaries" in normalized:
        return ["Describe the experience", "Who is this for?", "How do I join?"]
    if "experience" in normalized or "tribe" in normalized:
        return ["Who is this not for?", "How do I join?", "Go back to sanctuaries"]
    if "invitation" in normalized:
        return ["Start again", "Who is this for?", "Show me the sanctuaries"]
    return ["What comes next?", "Show me the sanctuaries", "How do I join?"]


def _find_section_for_prompt(presentation: Presentation, prompt: str):
    lowered = prompt.lower()
    for section in presentation.sections:
        body = section.body.lower()
        title = section.title.lower()
        if "sanctuar" in lowered and "sanctuar" in title:
            return section
        if "founder" in lowered and "founder" in title:
            return section
        if "join" in lowered or "invitation" in lowered:
            if "invitation" in title:
                return section
        if "experience" in lowered and "experience" in title:
            return section
        if "tribe" in lowered or "who is this for" in lowered:
            if "tribe" in title:
                return section
        if "disconnect" in lowered and "disconnect" in title:
            return section
        if "10%" in lowered or "solution" in lowered:
            if "10% solution" in title:
                return section
        if "nature" in lowered and "nature changes the self" in title:
            return section
        if "start again" in lowered and "art of return" in title:
            return section
        if "what comes next" in lowered or "next" in lowered:
            return section
    return presentation.sections[0] if presentation.sections else None


def _reflective_prompt_for_section(section_title: str) -> tuple[str, str]:
    lowered = section_title.lower()
    if "art of return" in lowered:
        return (
            "When did silence last change your thinking?",
            "Take a second with that. If you want, answer briefly. If not, I will carry on.",
        )
    if "nature changes the self" in lowered or "founder" in lowered:
        return (
            "What part of your life feels most over-held right now?",
            "You do not need a perfect answer. Even one honest phrase is enough.",
        )
    if "sanctuaries" in lowered:
        return (
            "Would you want this close to home, or far enough to reset you?",
            "That difference matters more than most people realize.",
        )
    if "tribe" in lowered or "experience" in lowered:
        return (
            "Are you looking for escape, or for a different rhythm to return to?",
            "That answer usually decides whether this kind of place really fits.",
        )
    return (
        "What part of this is landing most strongly for you?",
        "You can answer now, or I can continue the story.",
    )


def _reflective_options_for_section(section_title: str) -> list[str]:
    lowered = section_title.lower()
    if "art of return" in lowered:
        return ["I want more quiet", "I feel disconnected", "I want a better rhythm", "Continue"]
    if "nature changes the self" in lowered or "founder" in lowered:
        return ["Work feels too full", "Life feels over-held", "I need perspective", "Continue"]
    if "sanctuaries" in lowered:
        return ["Close to home", "Far enough to reset", "I am not sure yet", "Continue"]
    if "tribe" in lowered or "experience" in lowered:
        return ["I want escape", "I want a new rhythm", "I want both", "Continue"]
    return ["That resonates", "Tell me more", "I am unsure", "Continue"]


def _coerce_suggested_actions(value: str | list[str], fallback: list[str]) -> list[str]:
    if isinstance(value, list):
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        return cleaned[:5] or fallback
    raw = (value or "").strip()
    if not raw:
        return fallback
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        parsed = [part.strip() for part in raw.split("|") if part.strip()]
    if isinstance(parsed, list):
        cleaned = [str(item).strip() for item in parsed if str(item).strip()]
        return cleaned[:5] or fallback
    return fallback
