#!/usr/bin/env python3
import os
import json
import time
import uuid
import shutil
import secrets
import mimetypes
import subprocess
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

from storage import (
    LOCK, RUNTIME, SETTINGS_JSON_FILE,
    load_data, save_data, mask_key, slugify_name,
    hash_password, verify_password, add_debug_log,
    sync_claude_settings, read_claude_settings,
    load_sessions, save_sessions, load_debug_logs, save_debug_logs,
)
from providers import (
    DEFAULT_USER_AGENT,
    get_active_key_for_provider, rotate_provider_key, inspect_key,
    fetch_models_for_provider, sanitize_anthropic_payload,
    anthropic_to_openai_payload, openai_to_anthropic_response,
    anthropic_to_v0_payload, v0_to_anthropic_response,
    build_anthropic_notice, classify_error,
    format_claude_model_id, parse_claude_model_id,
    get_ollama_root, get_ollama_status, delete_ollama_model,
)

HOST = "127.0.0.1"
PORT = 8787
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
SESSION_TTL = 7 * 24 * 3600


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _get_session_user(self):
        token = self.headers.get("X-Gateway-Token", "").strip()
        if not token:
            return None
        expired = False
        with LOCK:
            sess = RUNTIME["sessions"].get(token)
            if not sess:
                return None
            if time.time() > float(sess.get("expires", 0)):
                RUNTIME["sessions"].pop(token, None)
                expired = True
            else:
                return sess.get("username") or sess.get("display_name") or "local"
        if expired:
            save_sessions()
        return None

    def _send_bytes(self, code, content_type, data, extra_headers=None):
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_json(self, code, obj, extra_headers=None):
        self._send_bytes(
            code,
            "application/json; charset=utf-8",
            json.dumps(obj, ensure_ascii=False).encode("utf-8"),
            extra_headers,
        )

    def _require_auth(self):
        user = self._get_session_user()
        if not user:
            self._send_json(401, {"error": "unauthorized"})
            return None
        return user

    def _claude_model_str(self, data: dict) -> str:
        return format_claude_model_id(
            data.get("active_provider", "openrouter"),
            data.get("active_model", "openrouter/free"),
        )

    def _maybe_sync_claude(self, data: dict):
        if data.get("auto_sync_claude", True):
            try:
                sync_claude_settings(PORT, self._claude_model_str(data))
                return True
            except Exception:
                return False
        return False

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Gateway-Token, x-api-key, anthropic-version")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        query = self.path.split("?")[1] if "?" in self.path else ""

        if path in ("/", "/dashboard", "/ui", "/setup", "/debug", "/chat", "/providers"):
            index_path = os.path.join(STATIC_DIR, "index.html")
            if os.path.exists(index_path):
                with open(index_path, "rb") as f:
                    self._send_bytes(200, "text/html; charset=utf-8", f.read())
                return
            self._send_bytes(404, "text/plain", b"UI not found")
            return

        if path.startswith("/logos/") or path.startswith("/static/"):
            rel = path[1:] if path.startswith("/logos/") else path[len("/static/"):]
            safe_root = os.path.abspath(STATIC_DIR)
            target = os.path.abspath(os.path.join(safe_root, rel))
            if target.startswith(safe_root + os.sep) and os.path.isfile(target):
                ctype, _ = mimetypes.guess_type(target)
                if target.endswith(".svg"):
                    ctype = "image/svg+xml"
                elif target.endswith(".png"):
                    ctype = "image/png"
                elif target.endswith(".webp"):
                    ctype = "image/webp"
                elif target.endswith(".jpg") or target.endswith(".jpeg"):
                    ctype = "image/jpeg"
                with open(target, "rb") as f:
                    self._send_bytes(200, ctype or "application/octet-stream", f.read())
                return
            self._send_bytes(404, "text/plain", b"Asset not found")
            return

        if path == "/health":
            data = load_data()
            ap = data.get("active_provider", "openrouter")
            _, idx, total = get_active_key_for_provider(data, ap)
            self._send_json(200, {
                "status": "ok",
                "active_provider": ap,
                "active_model": data.get("active_model"),
                "active_key": idx + 1 if idx >= 0 else 0,
                "total_keys": total,
                "claude_linked": os.path.exists(SETTINGS_JSON_FILE),
            })
            return

        if path == "/api/auth/status":
            data = load_data()
            acct = data.get("account")
            user = self._get_session_user()
            self._send_json(200, {
                "has_account": acct is not None,
                "authenticated": user is not None,
                "setup_completed": bool(data.get("setup_completed", False)),
                "keep_unlocked": bool(data.get("keep_unlocked", False)),
                "account": {
                    "display_name": acct.get("display_name") or acct.get("username") or "Workspace",
                } if acct else None,
            })
            return

        if path in ("/v1/models", "/models"):
            data = load_data()
            force = "refresh=1" in query
            aggregated = []
            for pid in data.get("providers", {}):
                for m in fetch_models_for_provider(pid, force=force):
                    aggregated.append({
                        **m,
                        "id": format_claude_model_id(pid, m["id"]),
                        "raw_id": m["id"],
                        "provider": pid,
                    })
            self._send_json(200, {"object": "list", "data": aggregated, "has_more": False})
            return

        if path == "/api/models/all":
            if not self._require_auth():
                return
            force = "refresh=1" in query
            data = load_data()
            items = []
            for pid, p in data.get("providers", {}).items():
                for m in fetch_models_for_provider(pid, force=force):
                    items.append({
                        **m,
                        "provider": pid,
                        "provider_name": p.get("name", pid),
                        "claude_id": format_claude_model_id(pid, m["id"]),
                    })
            self._send_json(200, {"models": items})
            return

        if path == "/api/models":
            if not self._require_auth():
                return
            params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            data = load_data()
            pid = params.get("provider") or data.get("active_provider", "openrouter")
            force = params.get("refresh") == "1"
            keys = data.get("keys", {}).get(pid, [])
            has_enabled_key = any(k.get("enabled", True) and k.get("key") for k in keys)
            models = [
                {**m, "claude_id": format_claude_model_id(pid, m["id"])}
                for m in fetch_models_for_provider(pid, force=force)
            ]
            self._send_json(200, {
                "provider": pid,
                "has_key": has_enabled_key,
                "models": models,
            })
            return

        if path == "/api/providers":
            if not self._require_auth():
                return
            data = load_data()
            provs = []
            for pid, p in data["providers"].items():
                keys = data["keys"].get(pid, [])
                provs.append({
                    **p,
                    "key_count": len(keys),
                    "active_key_index": (data["key_indices"].get(pid, 0) % len(keys)) if keys else 0,
                })
            self._send_json(200, {
                "providers": provs,
                "active_provider": data.get("active_provider"),
                "active_model": data.get("active_model"),
                "auto_sync_claude": bool(data.get("auto_sync_claude", True)),
                "total_requests": data.get("total_requests", 0),
                "dead_count": len(RUNTIME["dead_models"]),
            })
            return

        if path == "/api/claude-settings":
            if not self._require_auth():
                return
            data = load_data()
            settings = read_claude_settings()
            env = settings.get("env") if isinstance(settings.get("env"), dict) else {}
            expected_url = f"http://127.0.0.1:{PORT}"
            linked = env.get("ANTHROPIC_BASE_URL") == expected_url
            self._send_json(200, {
                "path": SETTINGS_JSON_FILE,
                "linked": linked,
                "auto_sync": bool(data.get("auto_sync_claude", True)),
                "active_provider": data.get("active_provider"),
                "active_model": data.get("active_model"),
                "settings": settings,
            })
            return

        if path == "/api/keys":
            if not self._require_auth():
                return
            params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            data = load_data()
            pid = params.get("provider") or data.get("active_provider", "openrouter")
            deep = params.get("check") == "1"
            keys = data["keys"].get(pid, [])
            base_url = data["providers"].get(pid, {}).get("base_url", "")

            if deep and keys:
                with ThreadPoolExecutor(max_workers=min(10, len(keys))) as ex:
                    info = list(ex.map(lambda args: inspect_key(pid, base_url, args[0], args[1]), enumerate(keys)))
                for idx, item in enumerate(info):
                    keys[idx]["status"] = item["status"]
                    keys[idx]["quota"] = item["quota"]
                    if not item["ok"] and keys[idx].get("enabled", True):
                        keys[idx]["cooldown_until"] = time.time() + 1800
                save_data(data)
            else:
                info = []
                for idx, k in enumerate(keys):
                    cd = float(k.get("cooldown_until") or 0)
                    in_cd = cd > time.time()
                    enabled = k.get("enabled", True)
                    st = "Disabled" if not enabled else ("Cooldown" if in_cd else (k.get("status") or "Ready"))
                    info.append({
                        "id": k.get("id"),
                        "index": idx + 1,
                        "label": k.get("label") or f"Key #{idx + 1}",
                        "masked": mask_key(k.get("key", "")),
                        "full_key": k.get("key", ""),
                        "enabled": enabled,
                        "ok": enabled and not in_cd and st not in ("Invalid", "Exhausted"),
                        "status": st,
                        "quota": k.get("quota") or "—",
                        "session_reqs": k.get("requests_made", 0),
                    })

            cur_idx = (data["key_indices"].get(pid, 0) % len(keys)) if keys else 0
            self._send_json(200, {
                "provider": pid,
                "active_index": cur_idx,
                "keys": info,
            })
            return

        if path == "/api/ollama/status":
            if not self._require_auth():
                return
            data = load_data()
            base_url = data.get("providers", {}).get("ollama", {}).get("base_url", "")
            self._send_json(200, get_ollama_status(base_url))
            return

        if path == "/api/debug":
            if not self._require_auth():
                return
            with LOCK:
                logs = list(RUNTIME["debug_logs"])
            self._send_json(200, {"logs": logs})
            return

        self._send_json(404, {"error": "not_found"})

    def _safe_write(self, chunk: bytes) -> bool:
        try:
            self.wfile.write(chunk)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _execute_provider_request(
        self,
        raw_payload: dict,
        stream: bool,
        override_provider: str = None,
        override_model: str = None,
        source: str = "proxy",
    ):
        data = load_data()
        pid = override_provider or data.get("active_provider", "openrouter")
        preferred_model = override_model or data.get("active_model", "openrouter/free")
        prov = data["providers"].get(pid, {})
        base_url = prov.get("base_url", "").rstrip("/")
        keys = data["keys"].get(pid, [])

        if not keys and pid not in ("custom", "ollama"):
            notice = f"No API keys configured for {prov.get('name', pid)}. Open http://127.0.0.1:{PORT} to add keys."
            add_debug_log(pid, 0, "None", preferred_model, 400, 0, stream, raw_payload, {"notice": notice}, ["No API keys"], "Missing API key", source=source)
            return build_anthropic_notice(notice, preferred_model, stream)

        candidates = [preferred_model]
        if pid == "openrouter" and not override_model:
            catalog = fetch_models_for_provider(pid, force=False)
            free_ids = [m["id"] for m in catalog if m.get("free") and f"{pid}:{m['id']}" not in RUNTIME["dead_models"]]
            for mid in ["openrouter/free"] + free_ids[:5]:
                if mid not in candidates and f"{pid}:{mid}" not in RUNTIME["dead_models"]:
                    candidates.append(mid)

        model_cursor = 0
        key_pool_len = max(1, len(keys))
        max_steps = max(4, key_pool_len + len(candidates))
        trace = []
        last_err = "Upstream busy"
        is_native_anthropic = pid in ("openrouter", "anthropic")

        for _ in range(max_steps):
            data = load_data()
            if keys:
                key_obj, k_idx, _ = get_active_key_for_provider(data, pid)
                if not key_obj:
                    break
                api_key = key_obj["key"]
                k_masked = mask_key(api_key)
            else:
                k_idx = 0
                api_key = "local"
                k_masked = "local"

            try_model = candidates[min(model_cursor, len(candidates) - 1)]

            if is_native_anthropic:
                target_url = f"{base_url}/v1/messages"
                forward_payload = sanitize_anthropic_payload(raw_payload, try_model)
                headers = {
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                    "User-Agent": DEFAULT_USER_AGENT,
                }
                if pid == "openrouter":
                    headers["Authorization"] = f"Bearer {api_key}"
                    headers["HTTP-Referer"] = f"http://127.0.0.1:{PORT}"
                    headers["X-Title"] = "AgentAPI Studio"
                else:
                    headers["x-api-key"] = api_key
            elif pid == "v0":
                msgs_list = raw_payload.get("messages") or []
                v0_session_key = raw_payload.get("_v0_session_id")
                if not v0_session_key:
                    first_txt = str((msgs_list[0] if msgs_list else {}).get("content", ""))[:120]
                    v0_session_key = f"{source}:{hash(first_txt)}"
                with LOCK:
                    existing_chat_id = RUNTIME.get("v0_chats", {}).get(v0_session_key) if len(msgs_list) > 1 else None
                if existing_chat_id:
                    target_url = f"{base_url}/chats/{existing_chat_id}/messages"
                else:
                    target_url = f"{base_url}/chats"
                forward_payload = anthropic_to_v0_payload(raw_payload, try_model, existing_chat_id=existing_chat_id)
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": DEFAULT_USER_AGENT,
                }
            else:
                target_url = f"{base_url}/chat/completions"
                forward_payload = anthropic_to_openai_payload(raw_payload, try_model, provider_id=pid)
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": DEFAULT_USER_AGENT,
                }

            forward_body = json.dumps(forward_payload).encode("utf-8")
            t0 = time.time()

            try:
                req = urllib.request.Request(target_url, data=forward_body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=180) as resp:
                    if pid == "v0":
                        resp_bytes = resp.read()
                        ms = int((time.time() - t0) * 1000)
                        resp_json = json.loads(resp_bytes.decode("utf-8", errors="ignore"))
                        chat_id_out = resp_json.get("chatId") or resp_json.get("id")
                        if not existing_chat_id and chat_id_out and v0_session_key:
                            with LOCK:
                                RUNTIME.setdefault("v0_chats", {})[v0_session_key] = chat_id_out
                        ant_json = v0_to_anthropic_response(resp_json, try_model)
                        txt = "".join(b.get("text", "") for b in ant_json.get("content", []) if b.get("type") == "text")
                        if keys and 0 <= k_idx < len(data["keys"][pid]):
                            data["keys"][pid][k_idx]["requests_made"] = data["keys"][pid][k_idx].get("requests_made", 0) + 1
                            data["keys"][pid][k_idx]["status"] = "Active"
                        data["total_requests"] = data.get("total_requests", 0) + 1
                        save_data(data)
                        trace.append(f"200 OK · {prov.get('name', pid)} Key #{k_idx+1} · {try_model} ({ms}ms)")
                        add_debug_log(
                            pid, k_idx + 1, k_masked, try_model, 200, ms, stream,
                            forward_payload, ant_json, trace, source=source,
                        )
                        return build_anthropic_notice(txt, try_model, stream)

                    if stream:
                        ms = int((time.time() - t0) * 1000)
                        if keys and 0 <= k_idx < len(data["keys"][pid]):
                            data["keys"][pid][k_idx]["requests_made"] = data["keys"][pid][k_idx].get("requests_made", 0) + 1
                            data["keys"][pid][k_idx]["status"] = "Active"
                        data["total_requests"] = data.get("total_requests", 0) + 1
                        save_data(data)

                        trace.append(f"200 OK · {prov.get('name', pid)} Key #{k_idx+1} · {try_model} ({ms}ms)")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("X-AgentAPI-Key", str(k_idx + 1))
                        self.send_header("X-AgentAPI-Model", try_model)
                        self.send_header("Connection", "close")
                        self.end_headers()

                        streamed_preview = []
                        if is_native_anthropic:
                            while True:
                                chunk = resp.read(2048)
                                if not chunk:
                                    break
                                if not self._safe_write(chunk):
                                    break
                                if len(streamed_preview) < 16:
                                    streamed_preview.append(chunk.decode("utf-8", errors="ignore"))
                        else:
                            msg_id = f"msg_{int(time.time())}"
                            start_ev = f'event: message_start\ndata: {json.dumps({"type": "message_start", "message": {"id": msg_id, "type": "message", "role": "assistant", "model": try_model, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})}\n\n'
                            self._safe_write(start_ev.encode("utf-8"))

                            text_block_open = False
                            next_block_idx = 0
                            tool_blocks = {}
                            tool_ids = {}
                            saw_tool_calls = False

                            for raw_line in resp:
                                line = raw_line.decode("utf-8", errors="ignore").strip()
                                if not line.startswith("data:"):
                                    continue
                                payload_str = line[5:].strip()
                                if payload_str == "[DONE]":
                                    break
                                try:
                                    chunk_json = json.loads(payload_str)
                                    delta = (chunk_json.get("choices") or [{}])[0].get("delta") or {}
                                    txt = delta.get("content") or delta.get("reasoning_content") or ""
                                    if txt:
                                        if not text_block_open:
                                            blk_start = f'event: content_block_start\ndata: {json.dumps({"type": "content_block_start", "index": next_block_idx, "content_block": {"type": "text", "text": ""}})}\n\n'
                                            self._safe_write(blk_start.encode("utf-8"))
                                            text_block_open = True
                                            text_block_idx = next_block_idx
                                            next_block_idx += 1
                                        streamed_preview.append(txt)
                                        ev = f'event: content_block_delta\ndata: {json.dumps({"type": "content_block_delta", "index": text_block_idx, "delta": {"type": "text_delta", "text": txt}}, ensure_ascii=False)}\n\n'
                                        if not self._safe_write(ev.encode("utf-8")):
                                            break
                                    for tc in (delta.get("tool_calls") or []):
                                        saw_tool_calls = True
                                        if text_block_open:
                                            self._safe_write(f'event: content_block_stop\ndata: {json.dumps({"type": "content_block_stop", "index": text_block_idx})}\n\n'.encode("utf-8"))
                                            text_block_open = False
                                        tc_idx = tc.get("index", 0)
                                        fn = tc.get("function") or {}
                                        if tc_idx not in tool_blocks:
                                            blk_idx = next_block_idx
                                            next_block_idx += 1
                                            tool_blocks[tc_idx] = blk_idx
                                            tc_id = tc.get("id") or f"toolu_{int(time.time() * 1000)}_{tc_idx}"
                                            tool_ids[tc_idx] = tc_id
                                            tb_start = {
                                                "type": "content_block_start",
                                                "index": blk_idx,
                                                "content_block": {
                                                    "type": "tool_use",
                                                    "id": tc_id,
                                                    "name": fn.get("name", ""),
                                                    "input": {},
                                                },
                                            }
                                            self._safe_write(f'event: content_block_start\ndata: {json.dumps(tb_start)}\n\n'.encode("utf-8"))
                                        sig = (tc.get("extra_content") or {}).get("google", {}).get("thought_signature")
                                        if sig and tc_idx in tool_ids:
                                            with LOCK:
                                                RUNTIME.setdefault("thought_signatures", {})[tool_ids[tc_idx]] = sig
                                        args_part = fn.get("arguments") or ""
                                        if args_part:
                                            tb_delta = {
                                                "type": "content_block_delta",
                                                "index": tool_blocks[tc_idx],
                                                "delta": {"type": "input_json_delta", "partial_json": args_part},
                                            }
                                            self._safe_write(f'event: content_block_delta\ndata: {json.dumps(tb_delta, ensure_ascii=False)}\n\n'.encode("utf-8"))
                                except Exception:
                                    pass

                            if text_block_open:
                                self._safe_write(f'event: content_block_stop\ndata: {json.dumps({"type": "content_block_stop", "index": text_block_idx})}\n\n'.encode("utf-8"))
                            for blk_idx in tool_blocks.values():
                                self._safe_write(f'event: content_block_stop\ndata: {json.dumps({"type": "content_block_stop", "index": blk_idx})}\n\n'.encode("utf-8"))
                            if not text_block_open and not tool_blocks and next_block_idx == 0:
                                self._safe_write(f'event: content_block_start\ndata: {json.dumps({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})}\n\n'.encode("utf-8"))
                                self._safe_write(f'event: content_block_stop\ndata: {json.dumps({"type": "content_block_stop", "index": 0})}\n\n'.encode("utf-8"))

                            final_stop = "tool_use" if saw_tool_calls else "end_turn"
                            end_evs = (
                                f'event: message_delta\ndata: {json.dumps({"type": "message_delta", "delta": {"stop_reason": final_stop, "stop_sequence": None}, "usage": {"output_tokens": 0}})}\n\n'
                                f'event: message_stop\ndata: {json.dumps({"type": "message_stop"})}\n\n'
                            )
                            self._safe_write(end_evs.encode("utf-8"))

                        add_debug_log(
                            pid, k_idx + 1, k_masked, try_model, 200, ms, True,
                            forward_payload, {"stream_preview": "".join(streamed_preview)[:1400]}, trace,
                            source=source,
                        )
                        return None
                    else:
                        resp_bytes = resp.read()
                        ms = int((time.time() - t0) * 1000)
                        resp_json = json.loads(resp_bytes.decode("utf-8", errors="ignore"))
                        if not is_native_anthropic:
                            resp_json = openai_to_anthropic_response(resp_json, try_model)
                            resp_bytes = json.dumps(resp_json, ensure_ascii=False).encode("utf-8")

                        if keys and 0 <= k_idx < len(data["keys"][pid]):
                            data["keys"][pid][k_idx]["requests_made"] = data["keys"][pid][k_idx].get("requests_made", 0) + 1
                            data["keys"][pid][k_idx]["status"] = "Active"
                        data["total_requests"] = data.get("total_requests", 0) + 1
                        save_data(data)

                        trace.append(f"200 OK · {prov.get('name', pid)} Key #{k_idx+1} · {try_model} ({ms}ms)")
                        add_debug_log(
                            pid, k_idx + 1, k_masked, try_model, 200, ms, False,
                            forward_payload, resp_json, trace, source=source,
                        )
                        return (200, "application/json", resp_bytes)

            except urllib.error.HTTPError as e:
                ms = int((time.time() - t0) * 1000)
                err_text = e.reason or ""
                try:
                    if e.fp:
                        err_text = e.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                kind = classify_error(e.code, err_text)
                last_err = f"HTTP {e.code}: {err_text[:180]}"
                trace.append(f"HTTP {e.code} ({kind}) · Key #{k_idx+1} · {try_model} ({ms}ms)")

                if kind == "model_dead":
                    with LOCK:
                        RUNTIME["dead_models"].add(f"{pid}:{try_model}")
                    model_cursor += 1
                    if model_cursor >= len(candidates):
                        break
                    continue
                if kind in ("invalid_key", "quota_exhausted") and keys:
                    rotate_provider_key(pid, cooldown_seconds=3600)
                    continue
                if kind == "temp_rate_limit" and keys:
                    rotate_provider_key(pid, cooldown_seconds=15)
                    model_cursor += 1
                    continue
                if kind == "model_busy":
                    model_cursor += 1
                    if model_cursor >= len(candidates) and len(keys) <= 1:
                        break
                    continue

                add_debug_log(
                    pid, k_idx + 1, k_masked, try_model, e.code, ms, stream,
                    forward_payload, {"error": err_text[:1000]}, trace, last_err, source=source,
                )
                break
            except Exception as ex:
                ms = int((time.time() - t0) * 1000)
                last_err = str(ex)
                trace.append(f"Network Error · Key #{k_idx+1} · {try_model}: {last_err}")
                model_cursor += 1

        add_debug_log(
            pid, 0, "—", preferred_model, 502, 0, stream,
            raw_payload, {"error": last_err}, trace, last_err, source=source,
        )
        notice = f"Gateway error ({last_err}). Check Requests Inspector at http://127.0.0.1:{PORT}."
        return build_anthropic_notice(notice, preferred_model, stream)

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            content_len = int(self.headers.get("Content-Length", 0))
        except ValueError:
            content_len = 0
        raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            payload = {}

        if path == "/api/auth/register":
            data = load_data()
            if data.get("account") is not None:
                self._send_json(400, {"error": "Account already exists"})
                return
            display_name = str(payload.get("display_name", "")).strip()
            password = str(payload.get("password", ""))
            if len(display_name) < 2 or len(password) < 3:
                self._send_json(400, {"error": "Name (min 2) and password (min 3) required"})
                return
            internal_user = slugify_name(display_name)
            pw_hash, salt = hash_password(password)
            data["account"] = {
                "username": internal_user,
                "display_name": display_name,
                "avatar": "",
                "password_hash": pw_hash,
                "salt": salt,
                "created_at": int(time.time()),
            }
            if "remember" in payload:
                data["keep_unlocked"] = bool(payload["remember"])
            save_data(data)
            token = secrets.token_urlsafe(32)
            with LOCK:
                RUNTIME["sessions"][token] = {
                    "username": internal_user,
                    "display_name": display_name,
                    "expires": time.time() + SESSION_TTL,
                }
            save_sessions()
            self._send_json(200, {"ok": True, "token": token, "keep_unlocked": bool(data.get("keep_unlocked", False))}, {"Set-Cookie": "ag_session=; Path=/; Max-Age=0"})
            return

        if path == "/api/auth/login":
            data = load_data()
            acct = data.get("account")
            if not acct:
                self._send_json(400, {"error": "No account exists"})
                return
            password = str(payload.get("password", ""))
            if not verify_password(password, acct["password_hash"], acct["salt"]):
                self._send_json(401, {"error": "Incorrect password"})
                return
            if "remember" in payload:
                data["keep_unlocked"] = bool(payload["remember"])
                save_data(data)
            token = secrets.token_urlsafe(32)
            with LOCK:
                RUNTIME["sessions"][token] = {
                    "username": acct.get("username") or "local",
                    "display_name": acct.get("display_name") or "Workspace",
                    "expires": time.time() + SESSION_TTL,
                }
            save_sessions()
            self._send_json(200, {"ok": True, "token": token, "keep_unlocked": bool(data.get("keep_unlocked", False))}, {"Set-Cookie": "ag_session=; Path=/; Max-Age=0"})
            return

        if path == "/api/auth/remember":
            if not self._require_auth():
                return
            data = load_data()
            data["keep_unlocked"] = bool(payload.get("keep_unlocked", False))
            save_data(data)
            self._send_json(200, {"ok": True, "keep_unlocked": data["keep_unlocked"]})
            return

        if path == "/api/auth/logout":
            tok = self.headers.get("X-Gateway-Token", "").strip()
            if tok:
                with LOCK:
                    RUNTIME["sessions"].pop(tok, None)
                save_sessions()
            self._send_json(200, {"ok": True}, {"Set-Cookie": "ag_session=; Path=/; Max-Age=0"})
            return

        if path.startswith("/api/"):
            if not self._require_auth():
                return
            data = load_data()

            if path == "/api/setup/complete":
                data["setup_completed"] = True
                if payload.get("active_provider"):
                    data["active_provider"] = payload["active_provider"]
                if payload.get("active_model"):
                    data["active_model"] = payload["active_model"]
                save_data(data)
                synced = self._maybe_sync_claude(data)
                self._send_json(200, {"ok": True, "claude_synced": synced})
                return

            if path == "/api/providers":
                pid = payload.get("provider_id")
                if pid in data["providers"]:
                    if "enabled" in payload:
                        data["providers"][pid]["enabled"] = bool(payload["enabled"])
                    if "base_url" in payload and str(payload["base_url"]).strip():
                        data["providers"][pid]["base_url"] = str(payload["base_url"]).strip()
                    save_data(data)
                self._send_json(200, {"ok": True})
                return

            if path == "/api/state":
                if payload.get("active_provider") in data["providers"]:
                    data["active_provider"] = payload["active_provider"]
                    data["providers"][data["active_provider"]]["enabled"] = True
                if payload.get("active_model"):
                    m = str(payload["active_model"])
                    data["active_model"] = m
                    with LOCK:
                        RUNTIME["dead_models"].discard(f"{data['active_provider']}:{m}")
                save_data(data)
                synced = self._maybe_sync_claude(data)
                self._send_json(200, {
                    "ok": True,
                    "active_provider": data["active_provider"],
                    "active_model": data["active_model"],
                    "claude_synced": synced,
                    "settings_path": SETTINGS_JSON_FILE,
                })
                return

            if path == "/api/claude-settings":
                if "auto_sync" in payload:
                    data["auto_sync_claude"] = bool(payload["auto_sync"])
                    save_data(data)
                if payload.get("sync_now", True):
                    p = sync_claude_settings(PORT, self._claude_model_str(data))
                else:
                    p = SETTINGS_JSON_FILE
                self._send_json(200, {
                    "ok": True,
                    "path": p,
                    "auto_sync": bool(data.get("auto_sync_claude", True)),
                    "settings": read_claude_settings(),
                })
                return

            if path == "/api/claude-sync":
                p = sync_claude_settings(PORT, self._claude_model_str(data))
                self._send_json(200, {"ok": True, "path": p, "settings": read_claude_settings()})
                return

            if path == "/api/chat":
                pid = payload.get("provider") or data.get("active_provider", "openrouter")
                mid = payload.get("model") or data.get("active_model", "openrouter/free")
                messages = payload.get("messages") or []
                if not messages:
                    self._send_json(400, {"error": "Messages cannot be empty"})
                    return
                stream = bool(payload.get("stream", True))
                chat_req = {
                    "model": mid,
                    "messages": messages,
                    "max_tokens": int(payload.get("max_tokens") or 2048),
                    "stream": stream,
                }
                if payload.get("system"):
                    chat_req["system"] = str(payload["system"])
                if payload.get("temperature") is not None:
                    chat_req["temperature"] = float(payload["temperature"])
                if payload.get("session_id"):
                    chat_req["_v0_session_id"] = str(payload["session_id"])

                res = self._execute_provider_request(
                    chat_req,
                    stream=stream,
                    override_provider=pid,
                    override_model=mid,
                    source="playground",
                )
                if res is not None:
                    code, ctype, bdata = res
                    self._send_bytes(code, ctype, bdata)
                return

            if path == "/api/keys":
                pid = payload.get("provider") or data.get("active_provider", "openrouter")
                action = payload.get("action")
                keys = data["keys"].setdefault(pid, [])
                with LOCK:
                    RUNTIME["models_cache"].pop(pid, None)

                if action == "add":
                    new_items = payload.get("keys") or []
                    label_prefix = payload.get("label", "").strip()
                    existing = {k["key"] for k in keys}
                    added = 0
                    for raw_k in new_items:
                        k_str = str(raw_k).strip()
                        if k_str and k_str not in existing:
                            existing.add(k_str)
                            keys.append({
                                "id": str(uuid.uuid4())[:8],
                                "key": k_str,
                                "label": label_prefix or f"Key #{len(keys) + 1}",
                                "enabled": True,
                                "cooldown_until": 0,
                                "requests_made": 0,
                                "status": "Ready",
                                "quota": "—",
                                "created_at": int(time.time()),
                            })
                            added += 1
                    data["providers"][pid]["enabled"] = True
                    save_data(data)
                    self._send_json(200, {"ok": True, "added": added, "count": len(keys)})
                    return

                if action == "edit":
                    idx = int(payload.get("index", -1))
                    if 0 <= idx < len(keys):
                        if payload.get("new_key", "").strip():
                            keys[idx]["key"] = payload["new_key"].strip()
                            keys[idx]["cooldown_until"] = 0
                            keys[idx]["status"] = "Ready"
                        if "label" in payload:
                            keys[idx]["label"] = str(payload["label"]).strip() or keys[idx]["label"]
                        save_data(data)
                    self._send_json(200, {"ok": True})
                    return

                if action == "toggle":
                    idx = int(payload.get("index", -1))
                    if 0 <= idx < len(keys):
                        keys[idx]["enabled"] = not keys[idx].get("enabled", True)
                        save_data(data)
                    self._send_json(200, {"ok": True})
                    return

                if action == "delete":
                    idx = int(payload.get("index", -1))
                    if 0 <= idx < len(keys):
                        keys.pop(idx)
                        if keys:
                            data["key_indices"][pid] = data["key_indices"].get(pid, 0) % len(keys)
                        else:
                            data["key_indices"][pid] = 0
                        save_data(data)
                    self._send_json(200, {"ok": True})
                    return

                if action == "activate":
                    idx = int(payload.get("index", 0))
                    if 0 <= idx < len(keys):
                        keys[0], keys[idx] = keys[idx], keys[0]
                        data["key_indices"][pid] = 0
                        keys[0]["cooldown_until"] = 0
                        keys[0]["enabled"] = True
                        save_data(data)
                    self._send_json(200, {"ok": True})
                    return

                if action == "rotate":
                    rotate_provider_key(pid, cooldown_seconds=0)
                    self._send_json(200, {"ok": True})
                    return

                if action == "reset_cooldowns":
                    for k in keys:
                        k["cooldown_until"] = 0
                        if k.get("enabled", True):
                            k["status"] = "Ready"
                    with LOCK:
                        RUNTIME["dead_models"].clear()
                    save_data(data)
                    self._send_json(200, {"ok": True})
                    return

                self._send_json(400, {"error": "unknown_action"})
                return

            if path == "/api/ping":
                if payload.get("provider"):
                    data["active_provider"] = payload["provider"]
                if payload.get("model"):
                    data["active_model"] = payload["model"]
                save_data(data)
                self._maybe_sync_claude(data)
                test_req = {
                    "model": data["active_model"],
                    "max_tokens": 32,
                    "stream": False,
                    "messages": [{"role": "user", "content": "Reply with 'Gateway OK' in 2 words."}],
                }
                t0 = time.time()
                res = self._execute_provider_request(test_req, stream=False, source="ping")
                ms = int((time.time() - t0) * 1000)
                if res:
                    _, _, bdata = res
                    rjson = json.loads(bdata.decode("utf-8"))
                    txt = "".join(b.get("text", "") for b in rjson.get("content", []) if b.get("type") == "text").strip()
                    self._send_json(200, {"ok": True, "ms": ms, "reply": txt, "model": data["active_model"]})
                    return
                self._send_json(500, {"ok": False, "error": "No response"})
                return

            if path == "/api/ollama/serve":
                cli = shutil.which("ollama")
                if not cli:
                    self._send_json(400, {"ok": False, "error": "Ollama CLI not found in PATH"})
                    return
                base_url = data.get("providers", {}).get("ollama", {}).get("base_url", "")
                st = get_ollama_status(base_url)
                if not st.get("running"):
                    try:
                        subprocess.Popen(
                            [cli, "serve"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            start_new_session=True,
                        )
                        for _ in range(10):
                            time.sleep(0.35)
                            st = get_ollama_status(base_url)
                            if st.get("running"):
                                break
                    except Exception as ex:
                        self._send_json(500, {"ok": False, "error": str(ex)})
                        return
                self._send_json(200, {"ok": True, **st})
                return

            if path == "/api/ollama/delete":
                model_name = str(payload.get("name", "")).strip()
                if not model_name:
                    self._send_json(400, {"ok": False, "error": "Model name required"})
                    return
                base_url = data.get("providers", {}).get("ollama", {}).get("base_url", "")
                ok, msg = delete_ollama_model(model_name, base_url)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if path == "/api/ollama/pull":
                model_name = str(payload.get("name", "")).strip()
                if not model_name:
                    self._send_json(400, {"ok": False, "error": "Model name required"})
                    return
                base_url = data.get("providers", {}).get("ollama", {}).get("base_url", "")
                root = get_ollama_root(base_url)
                req_body = json.dumps({"name": model_name, "stream": True}).encode("utf-8")
                req = urllib.request.Request(
                    f"{root}/api/pull",
                    data=req_body,
                    headers={"Content-Type": "application/json", "User-Agent": DEFAULT_USER_AGENT},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for line in resp:
                            if not self._safe_write(line):
                                break
                    with LOCK:
                        RUNTIME["models_cache"].pop("ollama", None)
                except urllib.error.HTTPError as e:
                    err = e.read().decode("utf-8", "ignore") if e.fp else str(e.reason)
                    self._send_json(e.code, {"ok": False, "error": err})
                except Exception as ex:
                    self._send_json(502, {"ok": False, "error": str(ex)})
                return

            if path == "/api/debug/clear":
                with LOCK:
                    RUNTIME["debug_logs"].clear()
                save_debug_logs()
                self._send_json(200, {"ok": True})
                return

            self._send_json(404, {"error": "not_found"})
            return

        if "count_tokens" in path:
            self._send_json(200, {"input_tokens": max(1, len(raw_body) // 4)})
            return

        stream = bool(payload.get("stream", False))
        data = load_data()
        known_provs = set(data.get("providers", {}).keys())
        ov_prov, ov_model = parse_claude_model_id(str(payload.get("model", "")), known_provs)
        result = self._execute_provider_request(
            payload,
            stream=stream,
            override_provider=ov_prov,
            override_model=ov_model if ov_prov else None,
            source="claude",
        )
        if result is not None:
            code, ctype, bdata = result
            self._send_bytes(code, ctype, bdata)


if __name__ == "__main__":
    os.makedirs(STATIC_DIR, exist_ok=True)
    load_sessions()
    load_debug_logs()
    startup_data = load_data()
    if startup_data.get("auto_sync_claude", True):
        synced_model = format_claude_model_id(
            startup_data.get("active_provider", "openrouter"),
            startup_data.get("active_model", "openrouter/free"),
        )
        synced_path = sync_claude_settings(PORT, synced_model)
        print(f"[AgentAPI] Linked Claude Code settings at {synced_path} -> {synced_model}", flush=True)
    server = ReusableThreadingHTTPServer((HOST, PORT), GatewayHandler)
    print(f"[AgentAPI] Gateway Studio running at http://{HOST}:{PORT}", flush=True)
    server.serve_forever()
