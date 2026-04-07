from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class NarrativeSection:
    title: str
    body: str
    media_hint: str | None = None


@dataclass(slots=True)
class MediaItem:
    url: str
    kind: str
    title: str
    notes: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Presentation:
    presentation_id: str
    title: str
    subtitle: str
    prompt_style: str
    sections: list[NarrativeSection]
    media: list[MediaItem]
    raw_narrative: str
    config: dict[str, Any]


@dataclass(slots=True)
class SlidePayload:
    heading: str
    summary: str
    media_url: str | None
    media_kind: str
    speaker_notes: str
    came_from: str = ""
    going_to: str = ""
    section_title: str = ""
    suggested_actions: list[str] = field(default_factory=list)
    flow_role: str = "main"
    expects_reply: bool = False
    prompt_hint: str = ""
