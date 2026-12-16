# AgentAPI

A lightweight, zero-dependency local AI gateway and control plane for **Claude Code** and Anthropic-compatible clients.

Route requests seamlessly across **Ollama (Local)**, **OpenRouter**, **Anthropic**, **OpenAI**, **Google Gemini**, **Groq**, **DeepSeek**, **Vercel v0**, or any custom OpenAI-compatible endpoint—with multi-key rotation, live model discovery, streaming playground, and automatic `~/.claude/settings.json` synchronization.

---

## Features

- **Zero External Dependencies**: Built entirely on the Python 3.10+ standard library (`ThreadingHTTPServer`, `urllib`, `hashlib`, `json`).
- **Automatic Claude Code Sync**: Updates `~/.claude/settings.json` on startup and whenever you switch models from the web UI, while preserving your existing non-gateway settings.
- **Ollama Local Manager**:
  - Detects local Ollama CLI installation, version, and daemon status (`127.0.0.1:11434`).
  - Lists downloaded GGUF models with parameter size, quantization, disk footprint, and context window.
  - Pull new models with live streaming progress (`POST /api/ollama/pull`) or delete unused models (`POST /api/ollama/delete`).
  - Switch Claude Code to any local Ollama model with one click.
- **Multi-Provider Routing & Key Rotation**:
  - Automatic key cooldowns and round-robin rotation on `401`/`403`/`429` quota limits.
  - Translates Anthropic `/v1/messages` (including SSE streaming and `tool_use` blocks) to OpenAI `/chat/completions` and Vercel v0 `/chats`.
- **Interactive Playground & Request Inspector**:
  - Live streaming chat tester with Markdown rendering and model picker.
  - Real-time request feed with latency metrics, routing trace, and full JSON payload inspection.
- **Local Workspace Security**:
  - PBKDF2-SHA256 password protection with optional persistent session toggle (`Stay unlocked`).

---

## Quick Start

```bash
git clone https://github.com/<your-username>/AgentAPI.git
cd AgentAPI
python3 server.py
```

Open **http://127.0.0.1:8787** in your browser.

On startup, `server.py` automatically links Claude Code by updating `~/.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8787",
    "ANTHROPIC_AUTH_TOKEN": "local-proxy",
    "ANTHROPIC_MODEL": "openrouter/free"
  }
}
```

Then simply run `claude` in any terminal.

---

## Architecture

```
Claude Code / API Client
        │  (Anthropic Messages API: /v1/messages)
        ▼
  server.py (127.0.0.1:8787)
   ├── storage.py    ──► ~/.claude/{gateway_data.json, settings.json}
   ├── providers.py  ──► Protocol translation, key rotation, model discovery
   └── static/       ──► Single-file web control plane
        │
        ├──► Ollama Local (http://127.0.0.1:11434)
        ├──► OpenRouter   (Free models)
        ├──► Google AI Studio (Gemini)
        ├──► Groq / DeepSeek / OpenAI / Anthropic / Vercel v0 / Custom
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

[MIT](LICENSE)
