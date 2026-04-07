# Simple Agentic PPT

A minimal presentation runtime that turns a `narrative.md` file and a `media.json` file into live, agent-generated slides.

This version is built around `langchain-ai/deepagents` and `ChatXAI`.

## What it does

- Uses a single full-screen viewer.
- Generates one calm slide at a time.
- Keeps each slide to one heading, one media block, and one summary paragraph.
- Supports live slide pushes over WebSocket.
- Uses Deep Agents for:
  - tool calling
  - planning and subagents
  - persistent on-disk memory via `AGENTS.md`
  - file-aware narrative and media reading

## Run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/?id=pres_10percent&name=Harsh
```

## Optional Grok setup

Set an xAI API key before starting the server:

```powershell
$env:XAI_API_KEY="your_key_here"
```

Or update the local `.env` file and start normally.

The app uses xAI's realtime voice endpoint at `wss://api.x.ai/v1/realtime` and requests ephemeral client secrets server-side before the browser connects.

Without a valid `XAI_API_KEY`, the agent start route will fail because the live runtime now depends on Deep Agents + xAI.
