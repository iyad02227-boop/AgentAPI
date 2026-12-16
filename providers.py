#!/usr/bin/env python3
import json
import shutil
import subprocess
import time
import urllib.request
import urllib.error
from storage import LOCK, RUNTIME, load_data, save_data, mask_key

DEFAULT_USER_AGENT = "OpenAI/Python 1.0"

ALLOWED_ANTHROPIC_KEYS = {
    "model", "messages", "system", "max_tokens", "temperature",
    "top_p", "top_k", "stop_sequences", "stream", "tools", "tool_choice"
}

CURATED_MODELS = {
    "anthropic": [
        {"id": "claude-sonnet-4-20250514", "display_name": "Claude Sonnet 4", "family": "claude", "badge": "200k ctx", "desc": "Balanced intelligence & speed", "free": False},
        {"id": "claude-3-7-sonnet-20250219", "display_name": "Claude 3.7 Sonnet", "family": "claude", "badge": "200k ctx", "desc": "Reasoning & coding", "free": False},
        {"id": "claude-3-5-haiku-20241022", "display_name": "Claude 3.5 Haiku", "family": "claude", "badge": "200k ctx", "desc": "Fast compact model", "free": False},
    ],
    "openai": [
        {"id": "gpt-4o", "display_name": "GPT-4o", "family": "openai", "badge": "128k ctx", "desc": "Flagship multimodal model", "free": False},
        {"id": "gpt-4o-mini", "display_name": "GPT-4o Mini", "family": "openai", "badge": "128k ctx", "desc": "Fast cost-efficient model", "free": False},
        {"id": "o3-mini", "display_name": "o3-mini", "family": "openai", "badge": "200k ctx", "desc": "Reasoning model", "free": False},
    ],
    "gemini": [
        {"id": "gemini-3-flash-preview", "display_name": "Gemini 3 Flash Preview", "family": "google", "badge": "1M ctx", "desc": "Add a Google AI Studio key to load all live models", "free": True},
        {"id": "gemini-3.1-flash-lite-preview", "display_name": "Gemini 3.1 Flash Lite", "family": "google", "badge": "1M ctx", "desc": "Lightweight Gemini model", "free": True},
        {"id": "gemini-3.1-pro-preview", "display_name": "Gemini 3.1 Pro Preview", "family": "google", "badge": "1M ctx", "desc": "High-capability Gemini model", "free": False},
    ],
    "groq": [
        {"id": "openai/gpt-oss-120b", "display_name": "GPT-OSS 120B", "family": "openai", "badge": "128k ctx", "desc": "Add a Groq key to load all live models", "free": True},
        {"id": "openai/gpt-oss-20b", "display_name": "GPT-OSS 20B", "family": "openai", "badge": "128k ctx", "desc": "Fast open-weights model on Groq", "free": True},
        {"id": "qwen/qwen3.8-27b", "display_name": "Qwen 3.8 27B", "family": "qwen", "badge": "128k ctx", "desc": "Qwen chat on Groq", "free": True},
    ],
    "deepseek": [
        {"id": "deepseek-chat", "display_name": "DeepSeek V3", "family": "deepseek", "badge": "64k ctx", "desc": "General & coding model", "free": False},
        {"id": "deepseek-reasoner", "display_name": "DeepSeek R1", "family": "deepseek", "badge": "64k ctx", "desc": "Chain-of-thought reasoning", "free": False},
    ],
    "v0": [
        {"id": "v0-pro", "display_name": "v0 Pro", "family": "v0", "badge": "128k ctx", "desc": "Vercel v0 flagship generation model", "free": False, "ctx": 128000},
        {"id": "v0-max", "display_name": "v0 Max", "family": "v0", "badge": "512k ctx", "desc": "Most capable v0 reasoning & code model", "free": False, "ctx": 512000},
        {"id": "v0-max-fast", "display_name": "v0 Max Fast", "family": "v0", "badge": "512k ctx", "desc": "Fast high-capability v0 model", "free": False, "ctx": 512000},
        {"id": "v0-mini", "display_name": "v0 Mini", "family": "v0", "badge": "128k ctx", "desc": "Lightweight fast v0 model", "free": False, "ctx": 128000},
    ],
    "custom": [
        {"id": "llama3.2", "display_name": "Local / Custom", "family": "other", "badge": "Local", "desc": "OpenAI-compatible endpoint", "free": True},
    ],
}


def format_claude_model_id(provider_id: str, model_id: str) -> str:
    if not model_id:
        return provider_id
    if provider_id == "openrouter" and model_id == "openrouter/free":
        return "openrouter/free"
    if model_id.startswith(f"{provider_id}/"):
        return model_id
    return f"{provider_id}/{model_id}"


def parse_claude_model_id(raw_model: str, known_providers: set) -> tuple[str | None, str]:
    if not raw_model:
        return None, ""
    if raw_model == "openrouter/free":
        return "openrouter", "openrouter/free"
    if "/" in raw_model:
        prefix, rest = raw_model.split("/", 1)
        if prefix in known_providers and rest:
            return prefix, rest
    return None, raw_model


def detect_family(mid: str) -> str:
    low = mid.lower()
    if low.startswith("v0"):
        return "v0"
    if mid == "openrouter/free":
        return "openrouter"
    if "claude" in low:
        return "claude"
    if "qwen" in low:
        return "qwen"
    if "deepseek" in low:
        return "deepseek"
    if "google" in low or "gemma" in low or "gemini" in low:
        return "google"
    if "llama" in low or "meta" in low:
        return "meta"
    if "mistral" in low or "devstral" in low:
        return "mistral"
    if "gpt" in low or low.startswith("o1") or low.startswith("o3") or low.startswith("o4"):
        return "openai"
    return "other"


def is_key_in_cooldown(key_obj: dict) -> bool:
    if not key_obj.get("enabled", True):
        return True
    until = float(key_obj.get("cooldown_until") or 0)
    if until and time.time() >= until:
        key_obj["cooldown_until"] = 0
        return False
    return until > time.time()


def get_active_key_for_provider(data: dict, provider_id: str):
    keys = data.get("keys", {}).get(provider_id, [])
    if not keys:
        return None, -1, 0
    idx = int(data.get("key_indices", {}).get(provider_id, 0)) % len(keys)
    if is_key_in_cooldown(keys[idx]):
        for step in range(1, len(keys)):
            cand = (idx + step) % len(keys)
            if not is_key_in_cooldown(keys[cand]):
                idx = cand
                data["key_indices"][provider_id] = idx
                break
    return keys[idx], idx, len(keys)


def rotate_provider_key(provider_id: str, cooldown_seconds: int = 0):
    data = load_data()
    keys = data.get("keys", {}).get(provider_id, [])
    if not keys:
        return 0, 0, 0
    old_idx = int(data.get("key_indices", {}).get(provider_id, 0)) % len(keys)
    if cooldown_seconds > 0:
        keys[old_idx]["cooldown_until"] = time.time() + cooldown_seconds
        keys[old_idx]["status"] = "Cooldown"
    next_idx = (old_idx + 1) % len(keys)
    for step in range(1, len(keys) + 1):
        cand = (old_idx + step) % len(keys)
        if not is_key_in_cooldown(keys[cand]):
            next_idx = cand
            break
    data["key_indices"][provider_id] = next_idx
    save_data(data)
    return old_idx + 1, next_idx + 1, len(keys)


def inspect_key(provider_id: str, base_url: str, idx: int, key_obj: dict) -> dict:
    key = key_obj.get("key", "")
    req_cnt = key_obj.get("requests_made", 0)
    base_res = {
        "id": key_obj.get("id"),
        "index": idx + 1,
        "label": key_obj.get("label") or f"Key #{idx + 1}",
        "masked": mask_key(key),
        "enabled": key_obj.get("enabled", True),
        "session_reqs": req_cnt,
        "cooldown_until": key_obj.get("cooldown_until", 0),
    }

    if not key_obj.get("enabled", True):
        return {**base_res, "ok": False, "status": "Disabled", "quota": "Paused"}

    if provider_id == "openrouter":
        url = f"{base_url.rstrip('/')}/v1/key"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "User-Agent": DEFAULT_USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                d = json.loads(resp.read().decode("utf-8")).get("data", {})
                limit = d.get("limit")
                rem = d.get("limit_remaining")
                is_free = d.get("is_free_tier", True)
                if limit is not None and rem is not None and float(rem) <= 0:
                    return {**base_res, "ok": False, "status": "Exhausted", "quota": "$0.000 left"}
                q_txt = f"${rem:.3f} left" if (limit is not None and rem is not None) else ("Free Tier" if is_free else "Unlimited")
                return {**base_res, "ok": True, "status": "Active", "quota": q_txt}
        except urllib.error.HTTPError as e:
            st = "Exhausted" if e.code in (402, 429) else ("Invalid" if e.code in (401, 403) else f"HTTP {e.code}")
            return {**base_res, "ok": False, "status": st, "quota": "Error"}
        except Exception:
            return {**base_res, "ok": False, "status": "Offline", "quota": "—"}

    if provider_id == "anthropic":
        url = f"{base_url.rstrip('/')}/v1/models"
        req = urllib.request.Request(url, headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "User-Agent": DEFAULT_USER_AGENT,
        })
        try:
            with urllib.request.urlopen(req, timeout=8):
                return {**base_res, "ok": True, "status": "Active", "quota": "Verified"}
        except urllib.error.HTTPError as e:
            st = "Invalid" if e.code in (401, 403) else ("Rate Limit" if e.code == 429 else f"HTTP {e.code}")
            return {**base_res, "ok": e.code not in (401, 403), "status": st, "quota": "—"}
        except Exception:
            return {**base_res, "ok": False, "status": "Offline", "quota": "—"}

    if provider_id == "v0":
        url = f"{base_url.rstrip('/')}/chats?limit=1"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "User-Agent": DEFAULT_USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=8):
                return {**base_res, "ok": True, "status": "Active", "quota": "Verified"}
        except urllib.error.HTTPError as e:
            st = "Invalid" if e.code in (401, 403) else ("Quota/429" if e.code in (402, 429) else f"HTTP {e.code}")
            return {**base_res, "ok": False, "status": st, "quota": "Error"}
        except Exception:
            return {**base_res, "ok": False, "status": "Offline", "quota": "—"}

    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "User-Agent": DEFAULT_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=8):
            return {**base_res, "ok": True, "status": "Active", "quota": "Verified"}
    except urllib.error.HTTPError as e:
        st = "Invalid" if e.code in (401, 403) else ("Quota/429" if e.code in (402, 429) else f"HTTP {e.code}")
        return {**base_res, "ok": False, "status": st, "quota": "Error"}
    except Exception:
        return {**base_res, "ok": False, "status": "Offline", "quota": "—"}


def _format_ctx(ctx: int) -> str:
    if not ctx:
        return "Live"
    if ctx >= 1_000_000:
        return f"{ctx // 1_000_000}M ctx"
    if ctx >= 1000:
        return f"{ctx // 1000}k ctx"
    return f"{ctx} ctx"


def _fetch_gemini_live_models(key: str, base_url: str) -> list:
    items = []
    seen = set()

    next_token = ""
    for _ in range(10):
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}&pageSize=100"
        if next_token:
            url += f"&pageToken={next_token}"
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                for m in raw.get("models", []):
                    raw_name = m.get("name", "")
                    mid = raw_name[7:] if raw_name.startswith("models/") else raw_name
                    if not mid or mid in seen:
                        continue
                    seen.add(mid)
                    methods = m.get("supportedGenerationMethods") or []
                    is_chat = "generateContent" in methods
                    ctx = int(m.get("inputTokenLimit") or 0)
                    desc = (m.get("description") or "Google AI Studio model").strip()
                    if len(desc) > 105:
                        desc = desc[:102].rstrip() + "..."
                    items.append({
                        "id": mid,
                        "display_name": m.get("displayName") or mid,
                        "family": detect_family(mid),
                        "badge": _format_ctx(ctx) if is_chat else (methods[0] if methods else "Other"),
                        "desc": desc,
                        "free": True,
                        "ctx": ctx or 128000,
                        "_chat": is_chat,
                    })
                next_token = raw.get("nextPageToken") or ""
                if not next_token:
                    break
        except Exception:
            break

    if base_url:
        try:
            req = urllib.request.Request(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {key}", "Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                for m in raw.get("data", []):
                    raw_id = m.get("id", "")
                    mid = raw_id[7:] if raw_id.startswith("models/") else raw_id
                    if not mid or mid in seen:
                        continue
                    seen.add(mid)
                    items.append({
                        "id": mid,
                        "display_name": m.get("display_name") or mid,
                        "family": detect_family(mid),
                        "badge": "Live",
                        "desc": "Google AI Studio model",
                        "free": True,
                        "ctx": 128000,
                        "_chat": True,
                    })
        except Exception:
            pass

    items.sort(key=lambda x: (0 if x.get("_chat") else 1))
    for it in items:
        it.pop("_chat", None)
    return items


def fetch_models_for_provider(provider_id: str, force: bool = False) -> list:
    data = load_data()
    prov = data["providers"].get(provider_id, {})
    keys = data.get("keys", {}).get(provider_id, [])
    has_enabled_key = any(k.get("enabled", True) and k.get("key") for k in keys)

    if provider_id == "custom":
        if not prov.get("enabled") and not has_enabled_key:
            return []
    elif not has_enabled_key:
        return []

    now = time.time()
    with LOCK:
        cached = RUNTIME["models_cache"].get(provider_id)
        if not force and cached and (now - cached["ts"] < 300):
            return [m for m in cached["data"] if f"{provider_id}:{m['id']}" not in RUNTIME["dead_models"]]

    base_url = prov.get("base_url", "").rstrip("/")
    key_obj, _, _ = get_active_key_for_provider(data, provider_id)
    key = key_obj["key"] if key_obj else ""

    items = []
    if provider_id == "openrouter":
        items.append({
            "id": "openrouter/free",
            "display_name": "OpenRouter Auto Free",
            "family": "openrouter",
            "badge": "Auto Free",
            "desc": "Routes automatically to healthy zero-cost models",
            "free": True,
            "ctx": 128000,
        })
        seen = {"openrouter/free"}
        headers = {"Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            req = urllib.request.Request(f"{base_url}/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                live_free = []
                live_paid = []
                for m in raw.get("data", []):
                    mid = m.get("id", "")
                    if not mid or mid in seen:
                        continue
                    seen.add(mid)
                    pricing = m.get("pricing") or {}
                    try:
                        is_free = float(pricing.get("prompt", 1)) == 0.0 and float(pricing.get("completion", 1)) == 0.0
                    except Exception:
                        is_free = False
                    ctx = int(m.get("context_length") or 32768)
                    clean_name = (m.get("name") or mid).replace(" (free)", "").replace(":free", "").strip()
                    entry = {
                        "id": mid,
                        "display_name": clean_name,
                        "family": detect_family(mid),
                        "badge": ("Free · " + _format_ctx(ctx)) if is_free else _format_ctx(ctx),
                        "desc": "",
                        "free": is_free,
                        "ctx": ctx,
                    }
                    if is_free:
                        live_free.append(entry)
                    else:
                        live_paid.append(entry)
                live_free.sort(key=lambda x: (-x["ctx"], x["display_name"]))
                live_paid.sort(key=lambda x: (-x["ctx"], x["display_name"]))
                items.extend(live_free)
                items.extend(live_paid)
        except Exception:
            pass
    elif provider_id == "gemini":
        items = _fetch_gemini_live_models(key, base_url)
        if not items:
            items = list(CURATED_MODELS.get("gemini", []))
    elif provider_id == "v0":
        for cm in CURATED_MODELS.get("v0", []):
            items.append(dict(cm))
        seen = {m["id"] for m in items}
        try:
            req = urllib.request.Request(
                "https://ai-gateway.vercel.sh/v1/models",
                headers={"Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                for m in raw.get("data", []):
                    mid = m.get("id", "")
                    if not mid or mid in seen or mid.endswith("-batch"):
                        continue
                    mtype = (m.get("type") or "").lower()
                    if mtype and mtype not in ("language", "chat", "text"):
                        continue
                    seen.add(mid)
                    ctx = int(m.get("context_window") or m.get("max_tokens") or 128000)
                    items.append({
                        "id": mid,
                        "display_name": m.get("name") or mid,
                        "family": detect_family(mid),
                        "badge": _format_ctx(ctx) if ctx else "Live",
                        "desc": (m.get("description") or "")[:100],
                        "free": False,
                        "ctx": ctx,
                    })
        except Exception:
            pass
        def _v0_sort_key(m):
            mid = m["id"]
            if mid.startswith("v0-"):
                return (0, mid)
            if mid.startswith("anthropic/"):
                return (1, mid)
            if mid.startswith("google/"):
                return (2, mid)
            if mid.startswith("openai/"):
                return (3, mid)
            return (4, mid)
        items.sort(key=_v0_sort_key)
    elif provider_id == "groq":
        if base_url:
            try:
                req = urllib.request.Request(
                    f"{base_url}/models",
                    headers={"Authorization": f"Bearer {key}", "Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                    seen = set()
                    for m in raw.get("data", []):
                        mid = m.get("id", "")
                        if not mid or mid in seen:
                            continue
                        seen.add(mid)
                        ctx = int(m.get("context_window") or 0)
                        items.append({
                            "id": mid,
                            "display_name": mid,
                            "family": detect_family(mid),
                            "badge": _format_ctx(ctx) if ctx else "Live",
                            "desc": "",
                            "free": True,
                            "ctx": ctx or 128000,
                        })
            except Exception:
                pass
        if not items:
            items = list(CURATED_MODELS.get("groq", []))
    elif provider_id == "ollama":
        st = get_ollama_status(base_url)
        for m in st.get("models", []):
            mid = m["name"]
            param = m.get("parameter_size") or ""
            size_h = m.get("size_human") or ""
            badge = f"{param} · {size_h}".strip(" ·") or "Local"
            items.append({
                "id": mid,
                "display_name": mid,
                "family": detect_family(mid),
                "badge": badge,
                "desc": f"{m.get('family') or 'GGUF'} · {m.get('quantization') or 'Local'}",
                "free": True,
                "ctx": int(m.get("ctx") or 32768),
            })
    else:
        seen = set()
        if (key or provider_id == "custom") and base_url:
            try:
                if provider_id == "anthropic":
                    req = urllib.request.Request(
                        f"{base_url}/v1/models",
                        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "User-Agent": DEFAULT_USER_AGENT},
                    )
                else:
                    hdrs = {"Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT}
                    if key:
                        hdrs["Authorization"] = f"Bearer {key}"
                    req = urllib.request.Request(f"{base_url}/models", headers=hdrs)
                with urllib.request.urlopen(req, timeout=8) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                    for m in raw.get("data", []):
                        mid = m.get("id", "")
                        if not mid or mid in seen:
                            continue
                        seen.add(mid)
                        items.append({
                            "id": mid,
                            "display_name": m.get("display_name") or mid,
                            "family": detect_family(mid),
                            "badge": "Live",
                            "desc": "",
                            "free": provider_id in ("groq", "gemini", "custom"),
                            "ctx": int(m.get("context_window") or m.get("context_length") or 128000),
                        })
            except Exception:
                pass
        if not items or provider_id == "v0":
            for cm in CURATED_MODELS.get(provider_id, []):
                if cm["id"] not in seen:
                    seen.add(cm["id"])
                    items.append(dict(cm))

    with LOCK:
        RUNTIME["models_cache"][provider_id] = {"ts": now, "data": items}
    return [m for m in items if f"{provider_id}:{m['id']}" not in RUNTIME["dead_models"]]


def get_ollama_root(base_url: str = "") -> str:
    url = (base_url or "http://127.0.0.1:11434/v1").strip().rstrip("/")
    for suffix in ("/v1", "/api"):
        if url.endswith(suffix):
            url = url[:-len(suffix)]
    return url or "http://127.0.0.1:11434"


def _human_bytes(num: int) -> str:
    if not num or num <= 0:
        return "—"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num < 1024.0:
            return f"{num:.1f} {unit}" if unit in ("GB", "TB") else f"{int(num)} {unit}"
        num /= 1024.0
    return f"{num:.1f} PB"


def get_ollama_status(base_url: str = "") -> dict:
    root = get_ollama_root(base_url)
    cli_path = shutil.which("ollama")
    installed = bool(cli_path)
    version = ""
    if installed:
        try:
            out = subprocess.check_output([cli_path, "--version"], stderr=subprocess.STDOUT, timeout=2, text=True).strip()
            version = out.replace("ollama version is ", "").strip()
        except Exception:
            pass

    running = False
    models = []
    try:
        req = urllib.request.Request(f"{root}/api/tags", headers={"Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
            running = True
            for m in raw.get("models", []):
                details = m.get("details") or {}
                size_b = int(m.get("size") or 0)
                models.append({
                    "name": m.get("name") or m.get("model") or "",
                    "size": size_b,
                    "size_human": _human_bytes(size_b),
                    "parameter_size": details.get("parameter_size") or "",
                    "quantization": details.get("quantization_level") or "",
                    "family": details.get("family") or "",
                    "ctx": int(details.get("context_length") or 32768),
                    "modified_at": (m.get("modified_at") or "")[:10],
                })
    except Exception:
        pass

    return {
        "installed": installed,
        "cli_path": cli_path or "",
        "version": version,
        "running": running,
        "root_url": root,
        "models": models,
    }


def delete_ollama_model(model_name: str, base_url: str = "") -> tuple[bool, str]:
    root = get_ollama_root(base_url)
    body = json.dumps({"name": model_name}).encode("utf-8")
    req = urllib.request.Request(
        f"{root}/api/delete",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": DEFAULT_USER_AGENT},
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            with LOCK:
                RUNTIME["models_cache"].pop("ollama", None)
            return True, "Deleted"
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", "ignore") if e.fp else e.reason
        return False, f"HTTP {e.code}: {err}"
    except Exception as ex:
        return False, str(ex)


def strip_unsupported_fields(obj):
    if isinstance(obj, dict):
        return {k: strip_unsupported_fields(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [strip_unsupported_fields(item) for item in obj]
    return obj


def sanitize_anthropic_payload(raw_payload: dict, target_model: str) -> dict:
    clean = {}
    for k, v in raw_payload.items():
        if k in ALLOWED_ANTHROPIC_KEYS:
            clean[k] = strip_unsupported_fields(v)
    clean["model"] = target_model
    if not clean.get("max_tokens"):
        clean["max_tokens"] = 4096
    if isinstance(clean.get("messages"), list):
        sanitized_msgs = []
        for msg in clean["messages"]:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                filtered = [
                    b for b in content
                    if isinstance(b, dict) and b.get("type") not in ("thinking", "redacted_thinking")
                ]
                if not filtered:
                    filtered = [{"type": "text", "text": " "}]
                msg = dict(msg, content=filtered)
            sanitized_msgs.append(msg)
        clean["messages"] = sanitized_msgs
    return clean


def anthropic_to_openai_payload(raw_payload: dict, target_model: str, provider_id: str = None) -> dict:
    clean = sanitize_anthropic_payload(raw_payload, target_model)
    is_gemini_like = (provider_id == "gemini") or ("gemini" in target_model.lower())
    oai_msgs = []
    sys_prompt = clean.get("system")
    if isinstance(sys_prompt, str) and sys_prompt.strip():
        oai_msgs.append({"role": "system", "content": sys_prompt})
    elif isinstance(sys_prompt, list):
        txt = "\n".join(b.get("text", "") for b in sys_prompt if isinstance(b, dict) and b.get("type") == "text")
        if txt.strip():
            oai_msgs.append({"role": "system", "content": txt})

    for msg in clean.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = []
            tool_calls = []
            tool_results = []
            for b in content:
                if not isinstance(b, dict):
                    continue
                btype = b.get("type")
                if btype == "text":
                    text_parts.append(b.get("text", ""))
                elif btype == "tool_use":
                    tc_id = b.get("id") or f"call_{int(time.time() * 1000)}"
                    tc_obj = {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": b.get("name", ""),
                            "arguments": json.dumps(b.get("input", {}), ensure_ascii=False),
                        },
                    }
                    if is_gemini_like:
                        with LOCK:
                            sig = RUNTIME.get("thought_signatures", {}).get(tc_id)
                        tc_obj["extra_content"] = {
                            "google": {"thought_signature": sig or "skip_thought_signature_validator"}
                        }
                    tool_calls.append(tc_obj)
                elif btype == "tool_result":
                    tc = b.get("content", "")
                    if isinstance(tc, list):
                        tc = "\n".join(x.get("text", "") for x in tc if isinstance(x, dict))
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": b.get("tool_use_id") or "",
                        "content": str(tc) if tc is not None else "",
                    })
            if tool_results:
                oai_msgs.extend(tool_results)
                if text_parts:
                    oai_msgs.append({"role": role, "content": "\n".join(p for p in text_parts if p)})
            elif tool_calls:
                m_obj = {"role": "assistant", "content": "\n".join(p for p in text_parts if p) or None, "tool_calls": tool_calls}
                oai_msgs.append(m_obj)
            else:
                oai_msgs.append({"role": role, "content": "\n".join(p for p in text_parts if p) or " "})
        else:
            content_str = str(content) if content else " "
            oai_msgs.append({"role": role, "content": content_str})

    oai_req = {
        "model": target_model,
        "messages": oai_msgs,
        "max_tokens": clean.get("max_tokens", 4096),
        "stream": bool(clean.get("stream", False)),
    }
    if isinstance(clean.get("tools"), list) and clean["tools"]:
        oai_tools = []
        for t in clean["tools"]:
            if isinstance(t, dict) and t.get("name"):
                oai_tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                })
        if oai_tools:
            oai_req["tools"] = oai_tools
            tc = clean.get("tool_choice")
            if isinstance(tc, dict):
                tctype = tc.get("type")
                if tctype == "auto":
                    oai_req["tool_choice"] = "auto"
                elif tctype == "any":
                    oai_req["tool_choice"] = "required"
                elif tctype == "tool" and tc.get("name"):
                    oai_req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
    if "temperature" in clean:
        oai_req["temperature"] = clean["temperature"]
    if "top_p" in clean:
        oai_req["top_p"] = clean["top_p"]
    if clean.get("stop_sequences"):
        oai_req["stop"] = clean["stop_sequences"]
    return oai_req


def openai_to_anthropic_response(oai_json: dict, model_id: str) -> dict:
    choices = oai_json.get("choices") or [{}]
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    text = msg.get("content") or msg.get("reasoning_content") or ""
    content_blocks = []
    if text:
        content_blocks.append({"type": "text", "text": text})
    for tc in (msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        tc_id = tc.get("id") or f"toolu_{int(time.time() * 1000)}"
        sig = (tc.get("extra_content") or {}).get("google", {}).get("thought_signature")
        if sig:
            with LOCK:
                RUNTIME.setdefault("thought_signatures", {})[tc_id] = sig
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            parsed_args = {"raw": raw_args}
        content_blocks.append({
            "type": "tool_use",
            "id": tc_id,
            "name": fn.get("name", ""),
            "input": parsed_args,
        })
    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})
    finish = choice.get("finish_reason")
    if finish == "tool_calls" or msg.get("tool_calls"):
        stop_reason = "tool_use"
    elif finish == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    usage = oai_json.get("usage") or {}
    return {
        "id": oai_json.get("id") or f"msg_{int(time.time())}",
        "type": "message",
        "role": "assistant",
        "model": model_id,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
        },
    }


def _extract_last_user_text(clean: dict) -> str:
    msgs = clean.get("messages", [])
    for msg in reversed(msgs):
        if msg.get("role") == "user":
            c = msg.get("content", "")
            if isinstance(c, list):
                txt = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text").strip()
            else:
                txt = str(c).strip()
            if txt:
                return txt
    return "Hello"


def anthropic_to_v0_payload(raw_payload: dict, target_model: str, existing_chat_id: str = None) -> dict:
    clean = sanitize_anthropic_payload(raw_payload, target_model)
    v0_model = target_model or "v0-pro"

    if existing_chat_id:
        payload = {
            "message": _extract_last_user_text(clean),
            "modelConfiguration": {"modelId": v0_model},
            "responseMode": "sync",
        }
        sys_prompt = clean.get("system")
        if isinstance(sys_prompt, str) and sys_prompt.strip():
            payload["system"] = sys_prompt.strip()
        return payload

    parts = []
    sys_prompt = clean.get("system")
    if isinstance(sys_prompt, str) and sys_prompt.strip():
        parts.append(f"[System]\n{sys_prompt.strip()}")
    elif isinstance(sys_prompt, list):
        txt = "\n".join(b.get("text", "") for b in sys_prompt if isinstance(b, dict) and b.get("type") == "text")
        if txt.strip():
            parts.append(f"[System]\n{txt.strip()}")

    msgs = clean.get("messages", [])
    if len(msgs) == 1 and not parts:
        prompt = _extract_last_user_text(clean)
    else:
        for msg in msgs:
            role = msg.get("role", "user")
            c = msg.get("content", "")
            if isinstance(c, list):
                txt = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text").strip()
            else:
                txt = str(c).strip()
            if txt:
                parts.append(f"[{role}]\n{txt}")
        prompt = "\n\n".join(parts)

    return {
        "message": prompt or "Hello",
        "modelId": v0_model,
        "responseMode": "sync",
    }


def v0_to_anthropic_response(v0_json: dict, model_id: str) -> dict:
    chunks = []
    msgs = v0_json.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("content"):
            chunks.append(str(m["content"]))
            break
    if not chunks and v0_json.get("content"):
        chunks.append(str(v0_json["content"]))
    if not chunks and v0_json.get("text"):
        chunks.append(str(v0_json["text"]))
    latest = v0_json.get("latestVersion") or {}
    files = latest.get("files") or []
    if files:
        file_blocks = []
        for f in files:
            if isinstance(f, dict) and f.get("content"):
                name = f.get("name") or "file"
                file_blocks.append(f"```{name}\n{f['content']}\n```")
        if file_blocks:
            chunks.append("\n\n".join(file_blocks))
        demo_url = latest.get("demoUrl") or v0_json.get("webUrl") or ""
        if demo_url:
            chunks.append(f"Preview: {demo_url}")
    final_text = "\n\n".join(c for c in chunks if c).strip() or json.dumps(v0_json, ensure_ascii=False)
    return {
        "id": v0_json.get("id") or f"msg_v0_{int(time.time())}",
        "type": "message",
        "role": "assistant",
        "model": model_id,
        "content": [{"type": "text", "text": final_text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def build_anthropic_notice(text: str, model_id: str, stream: bool):
    if not stream:
        body = json.dumps({
            "id": f"msg_proxy_{int(time.time())}",
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 8, "output_tokens": 24},
        }, ensure_ascii=False).encode("utf-8")
        return 200, "application/json", body

    events = [
        ("message_start", {
            "type": "message_start",
            "message": {
                "id": f"msg_proxy_{int(time.time())}",
                "type": "message",
                "role": "assistant",
                "model": model_id,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 8, "output_tokens": 1},
            },
        }),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 24}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    sse = "".join(f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for ev, data in events).encode("utf-8")
    return 200, "text/event-stream; charset=utf-8", sse


def classify_error(code: int, err_text: str) -> str:
    low = err_text.lower()
    if "error code: 1010" in low or "cloudflare" in low:
        return "model_busy"
    if code in (401, 403):
        return "invalid_key"
    if code == 402 or any(w in low for w in ("insufficient credit", "negative balance", "quota exceeded", "daily limit")):
        return "quota_exhausted"
    if code == 429:
        if any(w in low for w in ("free-models-per-day", "daily", "quota", "credits")):
            return "quota_exhausted"
        return "temp_rate_limit"
    if code == 404 or any(w in low for w in ("unavailable for free", "not a valid model", "paid version is available", "no endpoints found")):
        return "model_dead"
    if code in (400, 422, 500, 502, 503, 504) or any(w in low for w in ("overloaded", "provider returned error", "capacity")):
        return "model_busy"
    return "other"
