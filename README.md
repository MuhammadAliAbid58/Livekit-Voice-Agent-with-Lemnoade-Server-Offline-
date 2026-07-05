# LiveKit Voice Agent

Local voice assistant using LiveKit Agents with a self-hosted OpenAI-compatible backend (Kokoro TTS, Whisper STT, LFM LLM).

## Requirements

- Python 3.10+
- A running local LLM inference server at `http://localhost:13305` exposing OpenAI-compatible endpoints
- LiveKit server (e.g., `lk-server` or LiveKit Cloud)

## Setup

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1   # PowerShell
pip install -r requirements.txt
```

## Configuration

Copy or edit `.env` with your LiveKit server credentials:

```
LIVEKIT_URL=ws://localhost:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret
```

## Running

```bash
python agents.py start
```

The agent connects to a LiveKit room, waits for a participant, and begins a voice conversation using the local inference pipeline.

## Architecture

- **STT**: Whisper-Tiny via local OpenAI-compatible server
- **LLM**: LFM2.5-1.2B-Instruct (GGUF) via local server
- **TTS**: Kokoro (raw PCM) via `LemonadeTTS` adapter
- **VAD**: Silero VAD with tuned thresholds for noise rejection
- **Filtering**: STT hallucination artifacts (e.g. `[BLANK_AUDIO]`) are discarded
