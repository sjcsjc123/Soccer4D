#!/usr/bin/env python3
"""Mode 2: Programmatic Multimodal LLM API Pipeline for Monocular 3D Soccer Reconstruction.

One visual plan per window (four compact sheets and one numeric brief).
The shared solver checks fit quality, rejected flights and conflicting roll heights.
At most one optional review request includes the relevant event crops and curves.
The optional --visual-review stage compares actual rendered frames with the
source after fitting. --review-bundle replays a validated fit without network access.

Supported API providers (zero extra SDK needed; pure `requests`):
  - `--provider openai`    : OpenAI GPT-4o / GPT-4.1 / GPT-5 / o4-mini AND any OpenAI-compatible
                             endpoint (Qwen-VL, DeepSeek, vLLM, SiliconFlow, OpenRouter, Azure) via `--base-url`
  - `--provider gemini`    : Google Gemini REST API (`gemini-2.5-pro`, `gemini-2.5-flash`, etc.)
  - `--provider anthropic` : Anthropic Claude Messages API (`claude-sonnet-4-20250514`, etc.)
  - `--provider mock`      : Deterministic local heuristic dry-run (0 API cost; for CI / offline testing)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import yaml

from soccer_recon.reconstruction.prompts import (
    REFLECTION_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    apply_reflection,
    needs_review,
    build_reflection_prompt,
    build_user_prompt,
    extract_json_object,
    merge_chunk_plans,
    validate_and_normalize_plan,
)
from soccer_recon.reconstruction.stage_preprocess import run_stage_preprocess
from soccer_recon.calibration.camera_ball_refiner import CAMERA_REFINEMENT_VERSION, camera_cache_is_current
from soccer_recon.reconstruction.stage_reconstruct import (
    run_fitg_from_plan,
    run_stage_reconstruct,
)

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_API_CONFIG = WORKSPACE / "configs/vlm_api_config.yaml"


def _expand_env_value(val: Optional[str]) -> str:
    """Expand `${ENV_VAR}` placeholders in config values while keeping literal keys intact."""
    if not val:
        return ""
    s = str(val).strip()

    def _repl(m: re.Match) -> str:
        return os.environ.get(m.group(1), "")

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", _repl, s)


def _mask_secret(key: str) -> str:
    if not key:
        return "<unset>"
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


def load_api_config_file(config_path: Path) -> Dict[str, Any]:
    """Load YAML or JSON multi-model API config file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"API config file not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in (".yaml", ".yml"):
        obj = yaml.safe_load(text)
    else:
        obj = json.loads(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("models"), dict):
        raise ValueError(f"Invalid API config format in {config_path}: expected top-level 'models' mapping")
    return obj


def _normalize_reasoning_effort(val: Any) -> Optional[str]:
    """Normalize optional reasoning_effort string; empty / None means omit from request."""
    if val is None:
        return None
    s = str(val).strip().lower()
    return s if s else None


def resolve_model_profile(
    *,
    config_path: Optional[Path],
    model_name: Optional[str],
    provider_override: Optional[str],
    model_override: Optional[str],
    base_url_override: Optional[str],
    api_key_override: Optional[str],
    overview_detail_override: Optional[str],
    zoom_detail_override: Optional[str],
    reasoning_effort_override: Optional[str] = None,
    stream_override: Optional[bool] = None,
    timeout_s_override: Optional[int] = None,
    api_mode_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve final `(profile_name, provider, model, base_url, api_key, ...)` from config + optional CLI overrides."""
    profile_name = model_name or ""
    prof: Dict[str, Any] = {}

    if config_path is not None and config_path.is_file():
        cfg = load_api_config_file(config_path)
        models_map: Dict[str, Any] = cfg["models"]
        chosen = model_name or cfg.get("default_model")
        if chosen and chosen in models_map:
            profile_name = str(chosen)
            prof = dict(models_map[chosen] or {})
        elif model_name:
            # Allow matching directly by the inner `model` field too (e.g. `--model-name qwen-vl-max-latest`)
            matched = [k for k, v in models_map.items() if isinstance(v, dict) and v.get("model") == model_name]
            if matched:
                profile_name = matched[0]
                prof = dict(models_map[profile_name] or {})
            else:
                avail = ", ".join(sorted(models_map.keys()))
                raise KeyError(f"Model profile '{model_name}' not found in {config_path}. Available: {avail}")
    elif model_name and not (provider_override and model_override):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    provider = str(provider_override or prof.get("provider") or "openai").lower().strip()
    api_mode = str(api_mode_override or prof.get("api_mode") or "chat").lower().strip()
    if provider in ("openai-responses", "openai_responses", "responses"):
        provider = "openai"
        if not api_mode_override:
            api_mode = "responses"
    model = str(model_override or prof.get("model") or model_name or "gpt-4.1")
    base_url = _expand_env_value(base_url_override if base_url_override is not None else prof.get("base_url")) or None
    api_key = _expand_env_value(api_key_override if api_key_override is not None else prof.get("api_key")) or None
    overview_detail = str(overview_detail_override or prof.get("overview_detail") or "low")
    zoom_detail = str(zoom_detail_override or prof.get("zoom_detail") or "high")
    raw_effort = (
        reasoning_effort_override
        if reasoning_effort_override is not None
        else prof.get("reasoning_effort")
    )
    reasoning_effort = _normalize_reasoning_effort(raw_effort)
    if stream_override is not None:
        stream = bool(stream_override)
    elif "stream" in prof and prof.get("stream") is not None:
        stream = bool(prof.get("stream"))
    else:
        # Auto-enable SSE streaming on OpenAI-compatible reasoning models to prevent idle/read timeouts.
        stream = (provider == "openai" and reasoning_effort is not None)
    max_tokens = int(prof.get("max_tokens", 1400))
    if (profile_name == "local-vllm") or (base_url and ("127.0.0.1" in base_url or "localhost" in base_url)):
        max_tokens = max(max_tokens, 6144)
    temperature = float(prof.get("temperature", 0.1))
    timeout_s = int(timeout_s_override if timeout_s_override is not None else prof.get("timeout_s", 120))

    return {
        "profile_name": profile_name or model,
        "config_path": str(config_path) if config_path else None,
        "provider": provider,
        "api_mode": api_mode,
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
        "overview_detail": overview_detail,
        "zoom_detail": zoom_detail,
        "reasoning_effort": reasoning_effort,
        "stream": stream,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "timeout_s": timeout_s,
    }


def _b64_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def call_multimodal_api(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    user_text: str,
    image_paths: List[Tuple[Path, str]],  # (path, detail: 'low'|'high'|'auto')
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_tokens: int = 1400,
    temperature: float = 0.1,
    timeout_s: int = 120,
    reasoning_effort: Optional[str] = None,
    stream: bool = False,
    api_mode: str = "chat",
) -> Tuple[str, Dict[str, Any]]:
    """Send a single compact multimodal request to OpenAI-compatible, Gemini, or Anthropic API."""
    t0 = time.perf_counter()
    prov = provider.lower().strip()
    mode = (api_mode or "chat").lower().strip()
    if prov in ("openai-responses", "openai_responses", "responses"):
        prov = "openai"
        mode = "responses"
    effort = _normalize_reasoning_effort(reasoning_effort)

    if prov == "openai" and mode == "responses":
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("Missing API key: set OPENAI_API_KEY or pass --api-key")
        url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/") + "/responses"
        input_text = user_text if "json" in user_text.lower() else (user_text + "\nReturn valid JSON.")
        r_content: List[Dict[str, Any]] = [{"type": "input_text", "text": input_text}]
        for p, detail in image_paths:
            r_content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{_b64_image(p)}",
                    "detail": detail,
                }
            )
        payload = {
            "model": model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": r_content}],
            "max_output_tokens": max_tokens,
            "temperature": temperature,
            "text": {"format": {"type": "json_object"}},
        }
        if effort is not None:
            payload["reasoning"] = {"effort": effort, "summary": "auto"}
        if stream:
            payload["stream"] = True
        req_headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        usage: Dict[str, Any] = {}
        text = ""
        _max_attempts = 5
        for _attempt in range(1, _max_attempts + 1):
            try:
                resp = requests.post(url, headers=req_headers, json=payload, timeout=timeout_s, stream=stream)
                if resp.status_code in (500, 502, 503, 504, 520, 521, 522, 523, 524, 530) and _attempt < _max_attempts:
                    _wait_s = min(60, 5 * (2 ** (_attempt - 1)))
                    print(
                        f"[API Pipeline]   transient HTTP {resp.status_code} on attempt {_attempt}/{_max_attempts}, "
                        f"retrying in {_wait_s}s ...",
                        flush=True,
                    )
                    resp.close()
                    time.sleep(_wait_s)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"OpenAI Responses API error {resp.status_code}: {resp.text[:500]}")

                ctype = (resp.headers.get("content-type") or "").lower()
                usage = {}
                if stream and "text/event-stream" in ctype:
                    content_parts: List[str] = []
                    reasoning_chars = 0
                    last_log_t = t0
                    for raw_bytes in resp.iter_lines(decode_unicode=False):
                        if not raw_bytes:
                            continue
                        line = raw_bytes.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        et = str(ev.get("type") or "")
                        if et in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                            d = ev.get("delta")
                            if isinstance(d, str):
                                reasoning_chars += len(d)
                        elif et == "response.output_text.delta":
                            d = ev.get("delta")
                            if isinstance(d, str):
                                content_parts.append(d)
                        elif et == "response.completed":
                            robj = ev.get("response") or {}
                            if isinstance(robj.get("usage"), dict):
                                usage = robj["usage"]
                            if not content_parts:
                                for item in robj.get("output") or []:
                                    for c in item.get("content") or []:
                                        if c.get("type") in ("output_text", "text") and c.get("text"):
                                            content_parts.append(str(c["text"]))
                        elif et in ("response.failed", "error"):
                            raise RuntimeError(
                                f"OpenAI Responses stream error ({et}): {json.dumps(ev, ensure_ascii=False)[:500]}"
                            )
                        now = time.perf_counter()
                        if now - last_log_t >= 15.0:
                            print(
                                f"[API Pipeline]   streaming(/responses)... {now - t0:.0f}s "
                                f"(reasoning_chars={reasoning_chars}, content_chars={sum(len(x) for x in content_parts)})",
                                flush=True,
                            )
                            last_log_t = now
                    text = "".join(content_parts)
                else:
                    data = resp.json()
                    text = data.get("output_text") or ""
                    if not text:
                        parts_out: List[str] = []
                        for item in data.get("output") or []:
                            for c in item.get("content") or []:
                                if c.get("type") in ("output_text", "text") and c.get("text"):
                                    parts_out.append(str(c["text"]))
                        text = "".join(parts_out)
                    usage = data.get("usage") or {}
                break
            except requests.RequestException as exc:
                if _attempt < _max_attempts:
                    _wait_s = min(60, 5 * (2 ** (_attempt - 1)))
                    print(
                        f"[API Pipeline]   transient network error ({type(exc).__name__}) on attempt "
                        f"{_attempt}/{_max_attempts}, retrying in {_wait_s}s ...",
                        flush=True,
                    )
                    time.sleep(_wait_s)
                    continue
                raise
        out_details = usage.get("output_tokens_details") or {}
        meta = {
            "provider": prov,
            "api_mode": "responses",
            "model": model,
            "reasoning_effort": effort,
            "stream": stream,
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "reasoning_tokens": out_details.get("reasoning_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return text, meta

    if prov == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("Missing API key: set OPENAI_API_KEY or pass --api-key")
        url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        for p, detail in image_paths:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{_b64_image(p)}", "detail": detail},
                }
            )
        payload: Dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        if effort is not None:
            payload["reasoning_effort"] = effort
        req_headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        _max_attempts = 6
        text = ""
        usage: Dict[str, Any] = {}
        for _attempt in range(1, _max_attempts + 1):
            try:
                resp = requests.post(url, headers=req_headers, json=payload, timeout=timeout_s, stream=stream)
                if stream and resp.status_code == 400 and "stream_options" in resp.text:
                    payload.pop("stream_options", None)
                    resp.close()
                    resp = requests.post(url, headers=req_headers, json=payload, timeout=timeout_s, stream=True)
                if resp.status_code in (429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 530) and _attempt < _max_attempts:
                    _wait_s = min(60, 5 * (2 ** (_attempt - 1)))
                    print(
                        f"[API Pipeline]   transient OpenAI-chat HTTP {resp.status_code} on attempt {_attempt}/{_max_attempts}, "
                        f"retrying in {_wait_s}s ...",
                        flush=True,
                    )
                    resp.close()
                    time.sleep(_wait_s)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"OpenAI-compatible API error {resp.status_code}: {resp.text[:500]}")

                ctype = (resp.headers.get("content-type") or "").lower()
                if stream and "text/event-stream" in ctype:
                    content_parts: List[str] = []
                    reasoning_chars = 0
                    usage = {}
                    last_log_t = t0
                    for raw_bytes in resp.iter_lines(decode_unicode=False):
                        if not raw_bytes:
                            continue
                        line = raw_bytes.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                            usage = chunk["usage"]
                        for ch in chunk.get("choices") or []:
                            delta = ch.get("delta") or {}
                            rc = delta.get("reasoning_content") or delta.get("reasoning")
                            if isinstance(rc, str) and rc:
                                reasoning_chars += len(rc)
                            ct_part = delta.get("content")
                            if isinstance(ct_part, str) and ct_part:
                                content_parts.append(ct_part)
                        now = time.perf_counter()
                        if now - last_log_t >= 15.0:
                            print(
                                f"[API Pipeline]   streaming... {now - t0:.0f}s "
                                f"(reasoning_chars={reasoning_chars}, content_chars={sum(len(x) for x in content_parts)})",
                                flush=True,
                            )
                            last_log_t = now
                    text = "".join(content_parts)
                else:
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"]
                    usage = data.get("usage") or {}
                break
            except requests.RequestException as exc:
                if _attempt < _max_attempts:
                    _wait_s = min(60, 5 * (2 ** (_attempt - 1)))
                    print(
                        f"[API Pipeline]   transient OpenAI-chat network error ({type(exc).__name__}) on attempt "
                        f"{_attempt}/{_max_attempts}, retrying in {_wait_s}s ...",
                        flush=True,
                    )
                    time.sleep(_wait_s)
                    continue
                raise
        comp_details = usage.get("completion_tokens_details") or {}
        meta = {
            "provider": prov,
            "model": model,
            "reasoning_effort": effort,
            "stream": stream,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": comp_details.get("reasoning_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return text, meta

    if prov == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        if not key:
            raise RuntimeError("Missing API key: set GEMINI_API_KEY or pass --api-key")
        root_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{root_url}/models/{model}:generateContent"
        parts: List[Dict[str, Any]] = [{"text": user_text}]
        for p, _ in image_paths:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": _b64_image(p)}})
        eff_max_out = max_tokens
        if any(tok in model.lower() for tok in ("gemini-3", "gemini-4")):
            eff_max_out = max(eff_max_out, 16384)
        gen_cfg: Dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": eff_max_out,
            "responseMimeType": "application/json",
        }
        if effort is not None:
            if effort.isdigit():
                budget = int(effort)
                gen_cfg["thinkingConfig"] = {"thinkingBudget": budget}
                if budget > 0:
                    gen_cfg["maxOutputTokens"] = max(eff_max_out, budget + 4096)
            elif any(tok in model.lower() for tok in ("gemini-3", "gemini-4")):
                lvl_map = {
                    "none": "minimal",
                    "minimal": "minimal",
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                    "xhigh": "high",
                }
                gen_cfg["thinkingConfig"] = {"thinkingLevel": lvl_map.get(effort, effort)}
                gen_cfg["maxOutputTokens"] = max(eff_max_out, 16384)
            else:
                budget_map = {
                    "none": 0,
                    "minimal": 512,
                    "low": 1024,
                    "medium": 4096,
                    "high": 8192,
                    "xhigh": 16384,
                }
                if effort in budget_map:
                    budget = budget_map[effort]
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": budget}
                    if budget > 0:
                        gen_cfg["maxOutputTokens"] = max(eff_max_out, budget + 4096)
                else:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": effort}
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        req_headers = {"Content-Type": "application/json", "x-goog-api-key": key}
        _max_attempts = 8
        resp = None
        for _attempt in range(1, _max_attempts + 1):
            try:
                resp = requests.post(url, headers=req_headers, json=payload, timeout=timeout_s)
                if resp.status_code == 429:
                    body_txt = resp.text or ""
                    # Fail fast on zero-limit (Paid-tier only) or daily-exhausted quotas
                    if "limit: 0" in body_txt or "PerDay" in body_txt or _attempt >= _max_attempts:
                        raise RuntimeError(f"Gemini API error 429: {body_txt[:500]}")
                    m_delay = re.search(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', body_txt)
                    _wait_s = min(75.0, float(m_delay.group(1)) + 2.0) if m_delay else min(45.0, 8.0 * _attempt)
                    print(
                        f"[API Pipeline]   Gemini 429 RPM throttle on attempt {_attempt}/{_max_attempts}, "
                        f"sleeping {_wait_s:.1f}s ...",
                        flush=True,
                    )
                    resp.close()
                    time.sleep(_wait_s)
                    continue
                if resp.status_code in (500, 502, 503, 504, 520, 521, 522, 523, 524, 530) and _attempt < _max_attempts:
                    _wait_s = min(45, 5 * (2 ** (_attempt - 1)))
                    print(
                        f"[API Pipeline]   transient Gemini HTTP {resp.status_code} on attempt {_attempt}/{_max_attempts}, "
                        f"retrying in {_wait_s}s ...",
                        flush=True,
                    )
                    resp.close()
                    time.sleep(_wait_s)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:500]}")
                break
            except requests.RequestException as exc:
                if _attempt < _max_attempts:
                    _wait_s = min(60, 5 * (2 ** (_attempt - 1)))
                    print(
                        f"[API Pipeline]   transient Gemini network error ({type(exc).__name__}) on attempt "
                        f"{_attempt}/{_max_attempts}, retrying in {_wait_s}s ...",
                        flush=True,
                    )
                    time.sleep(_wait_s)
                    continue
                raise
        assert resp is not None
        data = resp.json()
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini API returned no candidates: {json.dumps(data, ensure_ascii=False)[:500]}")
        parts_out = ((cands[0].get("content") or {}).get("parts") or [])
        non_thought = [str(p.get("text", "")) for p in parts_out if not p.get("thought") and p.get("text")]
        text = "".join(non_thought) if non_thought else "".join(str(p.get("text", "")) for p in parts_out if p.get("text"))
        um = data.get("usageMetadata") or {}
        meta = {
            "provider": prov,
            "model": model,
            "reasoning_effort": effort,
            "prompt_tokens": um.get("promptTokenCount"),
            "completion_tokens": um.get("candidatesTokenCount"),
            "reasoning_tokens": um.get("thoughtsTokenCount"),
            "total_tokens": um.get("totalTokenCount"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return text, meta

    if prov == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("Missing API key: set ANTHROPIC_API_KEY or pass --api-key")
        url = (base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages"
        content_a: List[Dict[str, Any]] = []
        for p, _ in image_paths:
            content_a.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64_image(p)},
                }
            )
        content_a.append({"type": "text", "text": user_text})
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": content_a}],
        }
        if effort is not None and effort != "none":
            budget_map = {
                "minimal": 1024,
                "low": 2048,
                "medium": 4096,
                "high": 8192,
                "xhigh": 16384,
            }
            budget = max(1024, int(effort) if effort.isdigit() else budget_map.get(effort, 4096))
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            payload["max_tokens"] = max(max_tokens, budget + 1400)
            payload.pop("temperature", None)  # Anthropic requires temperature unset/1 when thinking is enabled
        resp = requests.post(
            url,
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=timeout_s,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic API error {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        text = "".join(blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text")
        usage = data.get("usage") or {}
        pt = usage.get("input_tokens")
        ct = usage.get("output_tokens")
        meta = {
            "provider": prov,
            "model": model,
            "reasoning_effort": effort,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": (pt + ct) if (pt is not None and ct is not None) else None,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return text, meta

    raise ValueError(f"Unsupported provider: {provider} (choose openai | gemini | anthropic | mock)")


def build_mock_plan_from_brief(brief: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic zero-API fallback plan derived purely from `llm_brief.json` (for offline testing/CI)."""
    f0, f1 = int(brief["frame_range"][0]), int(brief["frame_range"][1])
    fps = float(brief["fps"])
    bounces = list(brief.get("candidate_bounces") or [])
    kicks = list(brief.get("candidate_kicks") or [])
    missed = list(brief.get("missed_ball_ranges") or [])

    # Build passive segments between detected pivots (`first_det`, kicks, bounces, `f1`)
    first_det = next((int(r[0]) for r in brief["rows"] if r[1] is not None), f0)
    pivots = sorted({first_det, f1, *kicks, *bounces})
    fitg_segs = []
    skipped = []
    roll_ranges = []
    if first_det > f0:
        skipped.append({"start": f0, "end": first_det - 1, "reason": "initial_missed_or_active"})

    for a, b in zip(pivots[:-1], pivots[1:]):
        n_f = b - a + 1
        dur = (b - a) / max(fps, 1.0)
        if n_f < 8 or dur < 0.36:
            skipped.append({"start": a, "end": b, "reason": f"short_rapid_motion ({dur:.2f}s < 0.36s)"})
            continue
        # Heuristic: if segment is after last bounce and >= 0.8s, treat as straight ground roll; else arc
        is_tail_roll = bool(bounces) and a >= bounces[-1] and dur >= 0.80
        mtype = "straight" if is_tail_roll else "arc"
        if is_tail_roll:
            roll_ranges.append([a, b])
        fitg_segs.append({"start": a, "end": b, "motion_type": mtype, "reason": f"auto_mock_{mtype} ({dur:.2f}s)"})

    return {
        "clip_summary": f"自动离线测试重建 ({f0}–{f1}, {round((f1-f0)/fps, 2)}s)",
        "kick_frames": [{"frame_id": k, "z_est_m": 0.8, "note": "候选触球"} for k in kicks] or ([{"frame_id": max(f0, first_det - 1), "z_est_m": 0.9, "note": "起脚传球"}] if first_det > f0 else []),
        "bounce_frames": bounces,
        "ground_roll_ranges": roll_ranges,
        "fitg_segments": fitg_segs,
        "skipped_segments": skipped,
        "missed_ball_obs": [],
        "kits": {
            "home": {"label": "主队", "shirt_rgb": [244, 246, 248], "stripe_style": "vertical", "stripe_rgb": [32, 34, 38], "shorts_rgb": [244, 246, 248], "socks_rgb": [244, 246, 248]},
            "away": {"label": "客队", "shirt_rgb": [28, 46, 112], "stripe_style": "chest_band", "stripe_rgb": [238, 198, 36], "shorts_rgb": [24, 38, 92], "socks_rgb": [24, 38, 92]},
            "gk": {"label": "门将", "shirt_rgb": [42, 46, 52], "stripe_style": "shoulders", "stripe_rgb": [165, 172, 180], "shorts_rgb": [32, 34, 38], "socks_rgb": [36, 38, 44]},
            "referee": {"label": "裁判", "shirt_rgb": [208, 36, 34], "stripe_style": "none", "stripe_rgb": [28, 30, 34], "shorts_rgb": [28, 30, 34], "socks_rgb": [28, 30, 34]},
        },
        "player_pose_overrides": {
            a["id"]: {
                "mesh_trust": min(0.25, float(a.get("auto_trust", 0.25))),
                "action": "linesman_flag" if a.get("role") == "referee" else ("gk_ready" if a.get("role") == "gk" else "auto"),
                "facing": "velocity",
                "upper_body": "upright_arm_right" if a.get("role") == "referee" else "upright",
                "note": f"auto-audit mock override (anom={a.get('anom')}, issues={a.get('issues')})",
            }
            for a in (brief.get("player_pose_audit") or [])
            if float(a.get("anom", 0.0)) >= 0.35 or a.get("role") == "referee"
        },
        "keyframes": [{"frame_id": p, "label": "关键事件", "note": "自动定位关键帧"} for p in pivots[:6]],
    }


def _reuse_allowed(meta, args, work_dir: Path) -> bool:
    if args.force_refine or not args.reuse_preprocess:
        return False
    camera = (meta.get("refine_summary") or {}).get("method1") or {}
    cfg = meta.get("chunk_config") or {}
    if (not camera.get("enabled") or not camera.get("refine_distortion")
            or camera.get("cache_version") != CAMERA_REFINEMENT_VERSION
            or meta.get("fps") != args.fps or not meta.get("chunks")
            or cfg.get("max_chunk_s") != args.max_chunk_s
            or cfg.get("overlap_s") != args.chunk_overlap_s
            or cfg.get("enable_chunking") != (not args.no_chunking)
            or cfg.get("fixed_chunks") != args.fixed_chunks):
        return False
    start, end = meta["frame_range"]
    for requested, saved in ((args.frame_start, start), (args.frame_end, end)):
        if requested is not None and requested != saved:
            return False
    source = args.raw_dir or args.images_dir or args.video
    if source and meta.get("input_source") != str(source.resolve()):
        return False
    for chunk in meta["chunks"]:
        pack = chunk["vlm_pack"]
        for key in ("llm_brief", "sheet_overview", "sheet_ball_curve", "sheet_events_zoom", "sheet_players_pose"):
            if not pack.get(key) or not Path(pack[key]).is_file():
                return False
    return camera_cache_is_current(work_dir / "raw_jsons", camera.get("cache_key"))


def _review_images(chunks, reports, profile):
    """Bound review to four images, covering distinct flagged windows first."""
    flagged = sorted((r for r in reports if needs_review(r)), key=lambda r: (
        not r.get("flag_rejected"), not r.get("flag_roll_height_conflict"),
        r["frames"][0] - r["frames"][1],
    ))
    selected = []
    for report in flagged:
        for run in report.get("height_evidence") or [report]:
            a, b = run["frames"]
            for chunk in chunks:
                lo, hi = chunk.get("core_frame_range") or chunk["frame_range"]
                if lo <= (a + b) // 2 <= hi and chunk not in selected:
                    selected.append(chunk)
                    break
    images = []
    for key, detail in (("sheet_events_zoom", "zoom_detail"), ("sheet_ball_curve", "overview_detail")):
        for chunk in selected:
            path = chunk["vlm_pack"].get(key)
            if path and Path(path).is_file():
                images.append((Path(path), profile[detail]))
                if len(images) == 4:
                    return images
    return images


def _visual_pass(args, profile, usage):
    """Use the same prompts and image packs that the Chat reviewer reads."""
    from soccer_recon.reconstruction.run_visual_review import _save, run_review

    usage.update(profile=profile["profile_name"], provider=profile["provider"], model=profile["model"])
    path = args.work_dir / "api_usage.json"

    def save():
        _save(path, usage)

    def request(system, text, images, tag):
        if profile["provider"] == "mock":
            reply, meta = "{}", {"provider": "mock", "prompt_tokens": 0, "completion_tokens": 0}
        else:
            params = {
                k: profile[k]
                for k in (
                    "provider",
                    "model",
                    "api_key",
                    "base_url",
                    "timeout_s",
                    "reasoning_effort",
                    "stream",
                    "api_mode",
                    "temperature",
                    "max_tokens",
                )
            }
            reply, meta = call_multimodal_api(
                system_prompt=system,
                user_text=text,
                image_paths=[(p, profile["zoom_detail"]) for p in images],
                **params,
            )
        usage["api_calls"].append(
            dict(meta, stage="visual_review", request=tag, profile=profile["profile_name"])
        )
        save()
        return reply

    if not path.exists():
        save()
    usage["visual_review"] = run_review(args, request=request, mock=profile["provider"] == "mock")
    usage["reconstruct_summary"] = json.loads((args.work_dir / "reconstruct_summary.json").read_text())
    save()


def main() -> None:
    ap = argparse.ArgumentParser(description="Mode 2: Headless Multimodal LLM API 3D Soccer Reconstruction Pipeline.")
    ap.add_argument("--config", type=Path, default=DEFAULT_API_CONFIG, help="Multi-model YAML/JSON config file (url, api_key, model).")
    ap.add_argument("--model-name", "--profile", dest="model_name", type=str, default=None, help="Named model profile in --config (e.g. gpt-4.1, qwen-vl-max, gemini-2.5-pro, claude-sonnet-4, local-vllm, mock).")
    ap.add_argument("--list-models", action="store_true", help="List all configured model profiles in --config and exit.")

    ap.add_argument("--work-dir", type=Path, default=None, help="Output working directory.")
    ap.add_argument("--raw-dir", type=Path, default=None, help="Existing folder with .jpg + .json from infer_unified.")
    ap.add_argument("--images-dir", type=Path, default=None, help="Folder of raw .jpg/.png frames.")
    ap.add_argument("--video", type=Path, default=None, help="Input video file (.mp4/.avi).")
    ap.add_argument("--frame-start", type=int, default=None)
    ap.add_argument("--frame-end", type=int, default=None)
    ap.add_argument(
        "--fps", type=float, default=None, help="25 by default for new inputs, inferred for review replay"
    )
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--issia-ball-height-dir", type=Path, default=None)

    # Optional CLI overrides on top of --config profile
    ap.add_argument("--provider", choices=["openai", "openai-responses", "gemini", "anthropic", "mock"], default=None, help="Override provider from config.")
    ap.add_argument("--api-mode", choices=["chat", "responses"], default=None, help="Override OpenAI API mode: chat (/chat/completions) or responses (/responses).")
    ap.add_argument("--model", type=str, default=None, help="Override API model ID from config.")
    ap.add_argument("--base-url", type=str, default=None, help="Override base URL from config.")
    ap.add_argument("--api-key", type=str, default=None, help="Override API key from config.")
    ap.add_argument("--overview-detail", choices=["low", "high", "auto"], default=None, help="Override OpenAI vision detail for overview/curve sheets.")
    ap.add_argument("--zoom-detail", choices=["low", "high", "auto"], default=None, help="Override OpenAI vision detail for zoomed event crops.")
    ap.add_argument("--reasoning-effort", type=str, default=None, help="Override reasoning effort from config (e.g. none, minimal, low, medium, high, xhigh, max; empty string to omit).")
    ap.add_argument("--stream", dest="stream", action="store_true", default=None, help="Force SSE streaming for OpenAI-compatible calls.")
    ap.add_argument("--no-stream", dest="stream", action="store_false", help="Disable SSE streaming for OpenAI-compatible calls.")
    ap.add_argument("--timeout-s", type=int, default=None, help="Override HTTP read timeout (seconds) from config.")
    ap.add_argument("--no-reflection", action="store_true", help="Disable conditional 2nd Fit-g reflection call.")
    ap.add_argument("--reuse-preprocess", action="store_true", help="Reuse matching Stage 0 packs only with a current camera cache. --force-refine takes precedence.")
    ap.add_argument("--force-refine", action="store_true", help="Force re-running Method 1 (1px ridge + radial k1) and Method 2 even if already present.")
    ap.add_argument("--max-chunk-s", type=float, default=4.5, help="Max duration (s) per VLM visual chunk before auto-chunking (default 4.5s).")
    ap.add_argument("--chunk-overlap-s", type=float, default=1.0, help="Overlap (s) between adjacent chunks for seamless boundary stitching (default 1.0s).")
    ap.add_argument("--fixed-chunks", action="store_true", help="Use fixed frame windows, trimming only the last window.")
    ap.add_argument("--no-chunking", action="store_true", help="Force single-window VLM pack even for clips > max-chunk-s.")
    ap.add_argument("--no-glb", action="store_true", help="Skip exporting glTF 2.0 web/scene.glb.")
    ap.add_argument("--export-offline-html", action="store_true", help="Also build self-contained zero-server web/offline_replay.html.")
    ap.add_argument("--render-videos", action="store_true", help="Also render web/orig_cam.mp4 and web/follow.mp4 via ffmpeg.")
    from soccer_recon.reconstruction.run_visual_review import (
        add_review_arguments,
        reproduce,
    )

    add_review_arguments(ap)
    ap.add_argument(
        "--visual-review",
        action="store_true",
        help="Compare the initial render with source frames and refine it, with additional vision calls",
    )
    args = ap.parse_args()

    if args.list_models:
        cfg = load_api_config_file(args.config)
        dflt = cfg.get("default_model")
        print(f"Config: {args.config} (default_model={dflt})\n")
        print(f"{'profile':18s} | {'provider':9s} | {'model':32s} | {'effort':8s} | {'key':12s} | base_url")
        print("-" * 122)
        for k, v in cfg["models"].items():
            mark = "*" if k == dflt else " "
            exp_key = _expand_env_value(v.get("api_key"))
            eff = _normalize_reasoning_effort(v.get("reasoning_effort")) or "-"
            print(f"{mark}{k:17s} | {str(v.get('provider','')):9s} | {str(v.get('model','')):32s} | {eff:8s} | {_mask_secret(exp_key):12s} | {v.get('base_url','')}")
        return

    if args.work_dir is None:
        ap.error("--work-dir is required unless --list-models is set")

    if args.review_bundle:
        # Even a missing API config or expired provider key must not affect replay.
        result = reproduce(args)
        usage = {
            "provider": "frozen_review",
            "api_calls": [],
            "visual_review": result,
            "reconstruct_summary": json.loads((args.work_dir / "reconstruct_summary.json").read_text()),
        }
        (args.work_dir / "api_usage.json").write_text(json.dumps(usage, ensure_ascii=False, indent=2))
        return
    if args.refit_review:
        ap.error("--refit-review requires --review-bundle")
    if args.refresh_pitch:
        ap.error("--refresh-pitch requires --review-bundle")
    if args.review_base and any([args.raw_dir, args.images_dir, args.video]):
        ap.error("--review-base supplies the initial images and estimates")
    if (args.work_dir / "prediction_lock.sha256").exists():
        ap.error("Choose a new --work-dir to keep the frozen prediction")
    if args.review_base and args.work_dir.resolve() == args.review_base.resolve():
        ap.error("Keep the initial solve in a separate directory from the review")
    if args.visual_review and not args.review_base:
        if (args.work_dir / "review_requests/config.json").exists() or (
            args.work_dir / "initial/web/data.json"
        ).exists():
            ap.error(
                "Resume with --review-base WORK_DIR/initial and the same --work-dir, without raw inputs"
            )
        if (args.work_dir / "web/data.json").exists():
            ap.error("Review this existing reconstruction with --review-base and a fresh --work-dir")
    if args.fps is None and not args.review_base:
        args.fps = 25.0

    prof = resolve_model_profile(
        config_path=args.config,
        model_name=args.model_name,
        provider_override=args.provider,
        model_override=args.model,
        base_url_override=args.base_url,
        api_key_override=args.api_key,
        overview_detail_override=args.overview_detail,
        zoom_detail_override=args.zoom_detail,
        reasoning_effort_override=args.reasoning_effort,
        stream_override=args.stream,
        timeout_s_override=args.timeout_s,
        api_mode_override=args.api_mode,
    )
    print(
        f"[API Pipeline] Profile='{prof['profile_name']}' | provider={prof['provider']}({prof['api_mode']}) | model={prof['model']} "
        f"| reasoning_effort={prof['reasoning_effort'] or 'default'} | stream={prof['stream']} | timeout_s={prof['timeout_s']} "
        f"| base_url={prof['base_url'] or 'default'} | key={_mask_secret(prof['api_key'] or '')}",
        flush=True,
    )

    work_dir = args.work_dir.resolve()
    if args.review_base:
        prior_usage = work_dir / "api_usage.json"
        usage = json.loads(prior_usage.read_text()) if prior_usage.exists() else {"api_calls": []}
        _visual_pass(args, prof, usage)
        return

    pack_meta_p = work_dir / "vlm_pack/pack_meta.json"
    pack_meta = {}
    if args.reuse_preprocess and pack_meta_p.is_file() and not args.force_refine:
        pack_meta = json.loads(pack_meta_p.read_text(encoding="utf-8"))
    reused = _reuse_allowed(pack_meta, args, work_dir)
    if reused:
        print(f"[API Pipeline] Reusing Stage 0 vlm_pack from {work_dir / 'vlm_pack'}", flush=True)
    else:
        print("[API Pipeline] Running Stage 0 (Upfront Perception + Method 1 + Method 2 + Compact VLM Packager)...", flush=True)
        source_raw = args.raw_dir
        if args.reuse_preprocess and not (source_raw or args.images_dir or args.video):
            source_raw = work_dir / "raw_jsons"
            if args.frame_start is not None or args.frame_end is not None:
                if not pack_meta and pack_meta_p.is_file():
                    pack_meta = json.loads(pack_meta_p.read_text(encoding="utf-8"))
                start, end = pack_meta.get("frame_range", [None, None])
                if args.frame_start not in (None, start) or args.frame_end not in (None, end):
                    ap.error("A changed frame range requires the original --raw-dir, --video or --images-dir")
        pack_meta = run_stage_preprocess(
            work_dir=work_dir,
            raw_dir=source_raw,
            images_dir=args.images_dir,
            video_path=args.video,
            frame_start=args.frame_start,
            frame_end=args.frame_end,
            fps=args.fps,
            device=args.device,
            issia_ball_height_dir=args.issia_ball_height_dir,
            force_refine=args.force_refine,
            max_chunk_s=args.max_chunk_s,
            overlap_s=args.chunk_overlap_s,
            enable_chunking=not args.no_chunking,
            fixed_chunks=args.fixed_chunks,
        )

    chunks_meta = pack_meta.get("chunks") or [
        {
            "chunk_id": 1,
            "frame_range": json.loads(Path(pack_meta["vlm_pack"]["llm_brief"]).read_text(encoding="utf-8"))["frame_range"],
            "vlm_pack": pack_meta["vlm_pack"],
            "token_estimate": pack_meta["token_estimate"],
        }
    ]
    is_chunked = bool(pack_meta.get("chunked")) and len(chunks_meta) > 1
    f_start = int(pack_meta.get("frame_range", chunks_meta[0]["frame_range"])[0])
    f_end = int(pack_meta.get("frame_range", chunks_meta[-1]["frame_range"])[1])
    api_calls_log: List[Dict[str, Any]] = []

    # One planning request per visual window.
    chunk_plans: List[Dict[str, Any]] = []
    for ch in chunks_meta:
        cid = int(ch.get("chunk_id", 1))
        vp_c = ch["vlm_pack"]
        brief_c = json.loads(Path(vp_c["llm_brief"]).read_text(encoding="utf-8"))
        user_text_c = build_user_prompt(brief_c)
        stage_tag = f"plan_chunk_{cid:02d}" if is_chunked else "plan"

        if prof["provider"] == "mock":
            print(f"[API Pipeline] Provider=mock ({stage_tag}, frames {brief_c['frame_range']}) -> generating local heuristic plan (0 API tokens)...", flush=True)
            plan_c_raw = build_mock_plan_from_brief(brief_c)
            api_calls_log.append(
                {
                    "stage": stage_tag,
                    "chunk_id": cid,
                    "frame_range": brief_c["frame_range"],
                    "profile": prof["profile_name"],
                    "provider": "mock",
                    "model": prof["model"],
                    "est_api_input_tokens_if_live": ch["token_estimate"]["est_total_input_tokens"],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                }
            )
        else:
            img_list = [
                (Path(vp_c["sheet_overview"]), prof["overview_detail"]),
                (Path(vp_c["sheet_ball_curve"]), prof["overview_detail"]),
                (Path(vp_c["sheet_events_zoom"]), prof["zoom_detail"]),
            ]
            if vp_c.get("sheet_players_pose") and Path(vp_c["sheet_players_pose"]).is_file():
                img_list.append((Path(vp_c["sheet_players_pose"]), prof["zoom_detail"]))
            print(
                f"[API Pipeline] Stage 1 ({stage_tag}, frames {brief_c['frame_range']}): Calling {prof['provider']}/{prof['model']} "
                f"({len(img_list)} compact sheets + {len(user_text_c)}B text)...",
                flush=True,
            )
            raw_reply_name = f"vlm_raw_reply_chunk_{cid:02d}.txt" if is_chunked else "vlm_raw_reply.txt"
            cached_chunk_path = work_dir / f"vlm_plan_chunk_{cid:02d}.json"
            if is_chunked and reused and os.environ.get("SOCCER_REUSE_CHUNK_PLANS") == "1" and cached_chunk_path.is_file():
                try:
                    cached_obj = json.loads(cached_chunk_path.read_text(encoding="utf-8"))
                    if isinstance(cached_obj, dict) and ("fitg_segments" in cached_obj or "skipped_segments" in cached_obj):
                        print(f"[API Pipeline] Reusing cached {cached_chunk_path.name}", flush=True)
                        chunk_plans.append(cached_obj)
                        continue
                except Exception:
                    pass
            plan_c_raw = None
            last_parse_err: Optional[Exception] = None
            for _attempt in range(2):
                eff_temp = prof["temperature"] if _attempt == 0 else max(0.35, float(prof["temperature"] or 0.0))
                raw_reply, call_meta = call_multimodal_api(
                    provider=prof["provider"],
                    model=prof["model"],
                    system_prompt=SYSTEM_PROMPT,
                    user_text=user_text_c,
                    image_paths=img_list,
                    api_key=prof["api_key"],
                    base_url=prof["base_url"],
                    max_tokens=prof["max_tokens"],
                    temperature=eff_temp,
                    timeout_s=prof["timeout_s"],
                    reasoning_effort=prof["reasoning_effort"],
                    stream=prof["stream"],
                    api_mode=prof["api_mode"],
                )
                call_meta["stage"] = stage_tag
                call_meta["chunk_id"] = cid
                call_meta["attempt"] = _attempt + 1
                call_meta["frame_range"] = brief_c["frame_range"]
                call_meta["profile"] = prof["profile_name"]
                api_calls_log.append(call_meta)
                (work_dir / raw_reply_name).write_text(raw_reply, encoding="utf-8")
                try:
                    plan_c_raw = extract_json_object(raw_reply)
                    break
                except Exception as parse_err:
                    last_parse_err = parse_err
                    print(
                        f"[API Pipeline WARN] {stage_tag} attempt {_attempt+1} JSON parse failed ({parse_err}); "
                        + ("retrying with temperature=0.35..." if _attempt == 0 else "no retries left."),
                        flush=True,
                    )
            if plan_c_raw is None:
                assert last_parse_err is not None
                raise last_parse_err

        if is_chunked:
            (work_dir / f"vlm_plan_chunk_{cid:02d}.json").write_text(
                json.dumps(plan_c_raw, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        chunk_plans.append(plan_c_raw)

    if is_chunked:
        plan = merge_chunk_plans(
            chunk_plans, chunks_meta, frame_start=f_start, frame_end=f_end, fps=args.fps
        )
        print(f"[API Pipeline] Merged {len(chunk_plans)} overlapping chunk plans into unified vlm_plan.json", flush=True)
    else:
        plan = validate_and_normalize_plan(chunk_plans[0], frame_start=f_start, frame_end=f_end, fps=args.fps)

    plan_path = work_dir / "vlm_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[API Pipeline] Saved vlm_plan.json | fitg_segments={len(plan['fitg_segments'])}, skipped={len(plan['skipped_segments'])}, bounces={plan['bounce_frames']}", flush=True)

    # Shared physics and conditional review.
    fitg_res = run_fitg_from_plan(work_dir, plan, fps=args.fps)
    print(f"[API Pipeline] Stage 2 Fit-g done | needs_reflection={fitg_res['needs_reflection']} | segs={fitg_res['segment_reports']}", flush=True)

    if fitg_res["needs_reflection"] and not args.no_reflection and prof["provider"] != "mock":
        ref_images = _review_images(chunks_meta, fitg_res["segment_reports"], prof)
        print(f"[API Pipeline] Stage 2.5: one motion/depth review request with {len(ref_images)} sheets", flush=True)
        ref_text = build_reflection_prompt(plan, fitg_res["segment_reports"])
        if ref_images:
            ref_text += "\nAttached sheets in order: " + ", ".join(f"{p.parent.name}/{p.name}" for p, _ in ref_images)
        try:
            ref_reply, ref_meta = call_multimodal_api(
                provider=prof["provider"],
                model=prof["model"],
                system_prompt=REFLECTION_SYSTEM_PROMPT,
                user_text=ref_text,
                image_paths=ref_images,
                api_key=prof["api_key"],
                base_url=prof["base_url"],
                max_tokens=max(1200, prof["max_tokens"]),
                temperature=prof["temperature"],
                timeout_s=prof["timeout_s"],
                reasoning_effort=prof["reasoning_effort"],
                stream=prof["stream"],
                api_mode=prof["api_mode"],
            )
        except (requests.RequestException, RuntimeError, ValueError, KeyError, IndexError) as exc:
            print(f"[API Pipeline WARN] Optional review failed ({type(exc).__name__}), keeping original plan.", flush=True)
            ref_reply, ref_meta = "{}", {"error": type(exc).__name__}
        ref_meta["stage"] = "reflection"
        ref_meta["review_sheets"] = [os.path.relpath(path, work_dir) for path, _ in ref_images]
        (work_dir / "reflection_reply.txt").write_text(ref_reply, encoding="utf-8")
        ref_meta["profile"] = prof["profile_name"]
        api_calls_log.append(ref_meta)
        try:
            ref_obj = extract_json_object(ref_reply)
        except Exception as ref_err:
            print(f"[API Pipeline WARN] Reflection JSON parse failed ({ref_err}); keeping Stage-1 plan.", flush=True)
            ref_obj = {}
        revised = apply_reflection(
            plan, ref_obj, fitg_res["segment_reports"], frame_start=f_start, frame_end=f_end, fps=args.fps
        )
        if revised != plan:
            (work_dir / "vlm_plan_before_review.json").write_text(plan_path.read_text(encoding="utf-8"), encoding="utf-8")
            plan = revised
            plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
            fitg_res = run_fitg_from_plan(work_dir, plan, fps=args.fps)

    # ---- Stage 3-4: Dual-Ref 3D Ball + Solution 2 PBR Clothed 3D WebGL2 Builder ----
    print("[API Pipeline] Stage 3-4: Running Dual-Ref 3D solver + Solution 2 PBR WebGL2 builder...", flush=True)
    initial = work_dir
    if args.visual_review:
        # Keep the original camera, animation and raw track IDs available to all rounds.
        initial = work_dir / "initial"
        initial.mkdir(exist_ok=True)
        for name in ("raw_jsons", "vlm_pack"):
            link = initial / name
            if not link.exists():
                link.symlink_to(Path("..") / name, target_is_directory=True)
        for name in ("vlm_plan.json", "fitg_review.json"):
            if (work_dir / name).is_file():
                (initial / name).write_bytes((work_dir / name).read_bytes())
    recon_summary = run_stage_reconstruct(
        work_dir=initial,
        plan=plan,
        fps=args.fps,
        run_fitg=False,
        precomputed_fitg_reports=fitg_res["segment_reports"],
        export_glb=not (args.no_glb or args.visual_review),
        export_offline_html=args.export_offline_html and not args.visual_review,
        render_videos=args.render_videos and not args.visual_review,
    )

    usage_report = {
        "profile": prof["profile_name"],
        "provider": prof["provider"],
        "model": prof["model"],
        "reasoning_effort": prof["reasoning_effort"],
        "base_url": prof["base_url"],
        "api_calls": api_calls_log,
        "token_estimate": pack_meta["token_estimate"],
        "reconstruct_summary": recon_summary,
    }
    if args.visual_review:
        args.review_base = initial
        usage_report["initial_summary"] = usage_report.pop("reconstruct_summary")
        _visual_pass(args, prof, usage_report)
        return
    (work_dir / "api_usage.json").write_text(json.dumps(usage_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DONE! API Reconstruction Complete ===", flush=True)
    print(json.dumps(usage_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
