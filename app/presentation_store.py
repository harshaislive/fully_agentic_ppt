from __future__ import annotations

import json
from pathlib import Path

from .models import MediaItem, NarrativeSection, Presentation


BASE_DIR = Path(__file__).resolve().parent.parent
PRESENTATIONS_DIR = BASE_DIR / "presentations"


def load_presentation(presentation_id: str) -> Presentation:
    folder = PRESENTATIONS_DIR / presentation_id
    if not folder.exists():
        raise FileNotFoundError(f"Presentation '{presentation_id}' was not found.")

    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    media_items = json.loads((folder / "media.json").read_text(encoding="utf-8"))
    raw_narrative = (folder / "narrative.md").read_text(encoding="utf-8")

    sections = _parse_narrative(raw_narrative)
    media = [
        MediaItem(
            url=item["url"],
            kind=item.get("type", "image"),
            title=item.get("title", "Untitled"),
            notes=item.get("notes", ""),
            tags=item.get("tags", []),
        )
        for item in media_items
    ]

    return Presentation(
        presentation_id=presentation_id,
        title=config.get("title", presentation_id),
        subtitle=config.get("subtitle", ""),
        prompt_style=config.get("prompt_style", ""),
        sections=sections,
        media=media,
        raw_narrative=raw_narrative,
        config={**config, "presentation_dir": str(folder)},
    )


def _parse_narrative(raw_narrative: str) -> list[NarrativeSection]:
    sections: list[NarrativeSection] = []
    current_title: str | None = None
    current_body: list[str] = []
    current_hint: str | None = None

    for line in raw_narrative.splitlines():
        if line.startswith("## "):
            if current_title:
                sections.append(
                    NarrativeSection(
                        title=current_title,
                        body="\n".join(current_body).strip(),
                        media_hint=current_hint,
                    )
                )
            current_title = line[3:].strip()
            current_body = []
            current_hint = None
            continue

        if line.startswith("Media hint:"):
            current_hint = line.split(":", 1)[1].strip()
            continue

        if current_title:
            current_body.append(line)

    if current_title:
        sections.append(
            NarrativeSection(
                title=current_title,
                body="\n".join(current_body).strip(),
                media_hint=current_hint,
            )
        )

    return sections
