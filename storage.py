#!/usr/bin/env python3
import os
import re
import json
import time
import uuid
import hashlib
import secrets
import threading

DATA_DIR = os.path.expanduser("~/.claude")
DATA_FILE = os.path.join(DATA_DIR, "gateway_data.json")
KEYS_TXT_FILE = os.path.join(DATA_DIR, "keys.txt")
SETTINGS_JSON_FILE = os.path.join(DATA_DIR, "settings.json")
SESSIONS_FILE = os.path.join(DATA_DIR, "gateway_sessions.json")
DEBUG_LOGS_FILE = os.path.join(DATA_DIR, "gateway_debug_logs.json")

LOCK = threading.Lock()

DEFAULT_PROVIDERS = {
    "openrouter": {
        "id": "openrouter",
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api",
        "enabled": True,
        "description": "Free models with automatic routing",
        "color": "#ffffff",
        "key_prefix": "sk-or-",
    },
    "anthropic": {
        "id": "anthropic",
        "name": "Anthropic",
        "base_url": "https://api.anthropic.com",
        "enabled": False,
        "description": "Direct Claude Sonnet, Opus & Haiku endpoints",
        "color": "#ffffff",
        "key_prefix": "sk-ant-",
    },
    "v0": {
        "id": "v0",
        "name": "Vercel v0",
        "base_url": "https://api.v0.dev/v1",
        "enabled": False,
        "description": "Vercel v0 UI & code generation models",
        "color": "#ffffff",
        "key_prefix": "v1:",
    },
    "openai": {
        "id": "openai",
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "enabled": False,
        "description": "GPT-4o, o3-mini, and GPT-4.1 models",
        "color": "#ffffff",
        "key_prefix": "sk-",
    },
    "gemini": {
        "id": "gemini",
        "name": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "enabled": False,
        "description": "All Google AI Studio models",
        "color": "#ffffff",
        "key_prefix": "AIza",
    },
    "groq": {
        "id": "groq",
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "enabled": False,
        "description": "Ultra-low latency inference",
        "color": "#ffffff",
        "key_prefix": "gsk_",
    },
    "deepseek": {
        "id": "deepseek",
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "base_url_alt": "https://api.deepseek.com",
        "enabled": False,
        "description": "DeepSeek V3 & R1 models",
        "color": "#ffffff",
        "key_prefix": "sk-",
    },
    "ollama": {
        "id": "ollama",
        "name": "Ollama Local",
        "base_url": "http://127.0.0.1:11434/v1",
        "enabled": True,
        "description": "Run local GGUF models privately with Ollama (no API key required)",
        "color": "#ffffff",
        "key_prefix": "",
    },
    "custom": {
        "id": "custom",
        "name": "Custom",
        "base_url": "http://127.0.0.1:11434/v1",
        "enabled": False,
        "description": "Ollama, LM Studio, or any OpenAI-compatible URL",
        "color": "#ffffff",
        "key_prefix": "",
    },
}

RUNTIME = {
    "models_cache": {},
    "dead_models": set(),
    "sessions": {},
    "debug_logs": [],
    "thought_signatures": {},
    "v0_chats": {},
}


def _atomic_write_json(path: str, payload: object):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def mask_key(k: str) -> str:
    if not k:
        return "—"
    if len(k) <= 12:
        return k[:4] + "•••"
    return f"{k[:9]}•••{k[-4:]}"


def slugify_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return cleaned or "local"


def hash_password(password: str, salt: str = None) -> tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return dk.hex(), salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    dk, _ = hash_password(password, salt)
    return secrets.compare_digest(dk, stored_hash)


def _default_data() -> dict:
    return {
        "account": None,
        "setup_completed": False,
        "auto_sync_claude": True,
        "keep_unlocked": False,
        "active_provider": "openrouter",
        "active_model": "openrouter/free",
        "providers": json.loads(json.dumps(DEFAULT_PROVIDERS)),
        "keys": {pid: [] for pid in DEFAULT_PROVIDERS},
        "key_indices": {pid: 0 for pid in DEFAULT_PROVIDERS},
        "total_requests": 0,
    }


def _import_legacy_keys(data: dict) -> bool:
    if not os.path.exists(KEYS_TXT_FILE):
        return False
    existing = {item["key"] for item in data["keys"].get("openrouter", [])}
    changed = False
    try:
        with open(KEYS_TXT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                k = line.strip()
                if k and not k.startswith("#") and k not in existing:
                    existing.add(k)
                    data["keys"].setdefault("openrouter", []).append({
                        "id": str(uuid.uuid4())[:8],
                        "key": k,
                        "label": f"Imported Key #{len(data['keys']['openrouter']) + 1}",
                        "enabled": True,
                        "cooldown_until": 0,
                        "requests_made": 0,
                        "status": "Ready",
                        "quota": "—",
                        "created_at": int(time.time()),
                    })
                    changed = True
    except Exception:
        pass
    return changed


def _sync_legacy_keys_txt(data: dict):
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        or_keys = [k["key"] for k in data["keys"].get("openrouter", []) if k.get("key")]
        tmp = KEYS_TXT_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for k in or_keys:
                f.write(k + "\n")
        os.replace(tmp, KEYS_TXT_FILE)
    except Exception:
        pass


def load_data() -> dict:
    with LOCK:
        os.makedirs(DATA_DIR, exist_ok=True)
        if os.path.exists(DATA_FILE):
            try:
                with open(DATA_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = _default_data()
        else:
            data = _default_data()

        if "auto_sync_claude" not in data:
            data["auto_sync_claude"] = True
        if "keep_unlocked" not in data:
            data["keep_unlocked"] = False

        for pid, pdef in DEFAULT_PROVIDERS.items():
            if pid not in data.setdefault("providers", {}):
                data["providers"][pid] = json.loads(json.dumps(pdef))
            data.setdefault("keys", {}).setdefault(pid, [])
            data.setdefault("key_indices", {}).setdefault(pid, 0)

        if _import_legacy_keys(data):
            _save_data_unlocked(data)
        return data


def _save_data_unlocked(data: dict):
    _atomic_write_json(DATA_FILE, data)
    _sync_legacy_keys_txt(data)


def save_data(data: dict):
    with LOCK:
        _save_data_unlocked(data)


def load_sessions():
    with LOCK:
        if not os.path.exists(SESSIONS_FILE):
            return
        try:
            with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            now = time.time()
            if isinstance(raw, dict):
                RUNTIME["sessions"] = {
                    tok: sess for tok, sess in raw.items()
                    if isinstance(sess, dict) and float(sess.get("expires", 0)) > now
                }
        except Exception:
            pass


def save_sessions():
    with LOCK:
        now = time.time()
        clean = {
            tok: sess for tok, sess in RUNTIME["sessions"].items()
            if float(sess.get("expires", 0)) > now
        }
        RUNTIME["sessions"] = clean
        try:
            _atomic_write_json(SESSIONS_FILE, clean)
        except Exception:
            pass


def load_debug_logs():
    with LOCK:
        if not os.path.exists(DEBUG_LOGS_FILE):
            return
        try:
            with open(DEBUG_LOGS_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                RUNTIME["debug_logs"] = raw[:150]
        except Exception:
            pass


def save_debug_logs():
    with LOCK:
        try:
            _atomic_write_json(DEBUG_LOGS_FILE, RUNTIME["debug_logs"][:100])
        except Exception:
            pass


def add_debug_log(
    provider: str,
    key_index: int,
    key_masked: str,
    model: str,
    status_code: int,
    latency_ms: int,
    stream: bool,
    request_payload: dict,
    response_payload: object,
    trace: list,
    error: str = "",
    source: str = "proxy",
):
    entry = {
        "id": str(uuid.uuid4())[:10],
        "time": time.strftime("%H:%M:%S"),
        "timestamp": int(time.time() * 1000),
        "source": source,
        "provider": provider,
        "key_index": key_index,
        "key_masked": key_masked,
        "model": model,
        "status_code": status_code,
        "ok": 200 <= status_code < 300,
        "latency_ms": latency_ms,
        "stream": stream,
        "request_payload": request_payload,
        "response_payload": response_payload,
        "trace": trace,
        "error": error,
    }
    with LOCK:
        RUNTIME["debug_logs"].insert(0, entry)
        if len(RUNTIME["debug_logs"]) > 150:
            RUNTIME["debug_logs"] = RUNTIME["debug_logs"][:150]
        snapshot = RUNTIME["debug_logs"][:100]
    try:
        _atomic_write_json(DEBUG_LOGS_FILE, snapshot)
    except Exception:
        pass
    return entry


def read_claude_settings() -> dict:
    if not os.path.exists(SETTINGS_JSON_FILE):
        return {}
    try:
        with open(SETTINGS_JSON_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def sync_claude_settings(port: int = 8787, model: str = "agentapi"):
    os.makedirs(DATA_DIR, exist_ok=True)
    settings = read_claude_settings()
    env = settings.get("env")
    if not isinstance(env, dict):
        env = {}
    env.update({
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_AUTH_TOKEN": "local-proxy",
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_MODEL": "agentapi",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    })
    for k in ("ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"):
        env.pop(k, None)
    settings["env"] = env
    _atomic_write_json(SETTINGS_JSON_FILE, settings)
    return SETTINGS_JSON_FILE
