"""The AI part: an LLM reads the notebook, the dataset summary and the rule-based
findings, then (1) confirms or rejects each finding, (2) looks for leaks the
rules could not see, (3) writes a plain-language summary and (4) produces a
corrected version of the code.

Works with Groq (free tier), OpenAI, Anthropic (Claude) or Google Gemini, using
plain HTTPS requests so no vendor SDK is needed.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import requests

from .models import Finding, Severity

PROVIDERS = {
    "Groq (free tier)": {"env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b"},
    "OpenAI": {"env": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
    "Anthropic (Claude)": {"env": "ANTHROPIC_API_KEY", "model": "claude-sonnet-4-5"},
    "Google Gemini": {"env": "GEMINI_API_KEY", "model": "gemini-2.5-flash"},
}

SYSTEM_PROMPT = """You are a senior machine-learning reviewer who specialises in DATA LEAKAGE:
any way information that would not be available at prediction time, or information
from the test set, reaches model training and makes the score look better than it is.

You receive a Jupyter notebook (cells are numbered, lines are numbered), a summary of its
dataset, and findings from an automatic rule-based checker. Your jobs:
1. For every rule finding decide: "confirmed", "false_positive" or "uncertain", with a short reason.
2. Find ADDITIONAL leakage the rules missed (e.g. features created after the outcome, leakage
   through feature engineering, hyper-parameter tuning on the test set, test data used to choose
   the model, train/test files concatenated before preprocessing, look-ahead in rolling/shift
   features, label information in text columns...). Do NOT repeat the rule findings.
   Only report real problems you can point to; no generic advice.
3. Write a short summary (3-5 sentences) in very simple English for a student.
4. Write the complete corrected Python code for the notebook (one script, with comments marking
   every change). Keep the author's intent and libraries.

Reply with ONE JSON object only, no markdown fences:
{
 "summary": "...",
 "verdicts": [{"index": 0, "verdict": "confirmed", "reason": "..."}],
 "additional": [{"title": "...", "severity": "High|Medium|Low", "cell": 3, "line": 2,
                 "columns": ["..."], "explanation": "...", "fix": "...", "fix_code": "..."}],
 "fixed_code": "..."
}"""


@dataclass
class AIReview:
    ok: bool
    summary: str = ""
    verdicts: dict[int, tuple[str, str]] = field(default_factory=dict)
    additional: list[Finding] = field(default_factory=list)
    fixed_code: str = ""
    error: str = ""
    provider: str = ""
    model: str = ""


def default_key(provider: str) -> str:
    env = PROVIDERS[provider]["env"]
    key = os.environ.get(env, "")
    if not key:
        try:                                   # Streamlit secrets, if available
            import streamlit as st
            key = st.secrets.get(env, "")
        except Exception:
            key = ""
    return key


# Preferred models, best first. The first one that the API key can use is chosen automatically.
PREFERRED = {
    "Groq (free tier)": ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "qwen/qwen3.8-27b",
                         "openai/gpt-oss-20b", "llama-3.1-8b-instant"],
    "OpenAI": ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"],
    "Anthropic (Claude)": ["claude-sonnet-4-5", "claude-haiku-4-5"],
    "Google Gemini": ["gemini-2.5-flash", "gemini-2.0-flash"],
}
_SKIP = re.compile(r"whisper|tts|guard|embed|audio|image|dall|vision-only|moderation|transcri|speech|realtime", re.I)


def list_models(provider: str, api_key: str, timeout: int = 20) -> list[str]:
    """Chat models this API key can use (empty list if the request fails)."""
    try:
        if provider in ("Groq (free tier)", "OpenAI"):
            url = ("https://api.groq.com/openai/v1/models" if provider.startswith("Groq")
                   else "https://api.openai.com/v1/models")
            r = requests.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
            r.raise_for_status()
            ids = [m["id"] for m in r.json().get("data", []) if m.get("active", True)]
        elif provider == "Anthropic (Claude)":
            r = requests.get("https://api.anthropic.com/v1/models", timeout=timeout,
                             headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"})
            r.raise_for_status()
            ids = [m["id"] for m in r.json().get("data", [])]
        else:
            r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                             params={"key": api_key}, timeout=timeout)
            r.raise_for_status()
            ids = [m["name"].split("/")[-1] for m in r.json().get("models", [])
                   if "generateContent" in m.get("supportedGenerationMethods", [])]
    except Exception:
        return []
    ids = [i for i in ids if not _SKIP.search(i)]
    pref = PREFERRED.get(provider, [])
    return sorted(set(ids), key=lambda i: (pref.index(i) if i in pref else len(pref), i))


def best_model(provider: str, available: list[str]) -> Optional[str]:
    for m in PREFERRED.get(provider, []):
        if m in available:
            return m
    return available[0] if available else None


def friendly_error(exc: Exception) -> str:
    """Turn an API error into one readable sentence."""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        try:
            body = exc.response.json()
            err = body.get("error", body)
            msg = err.get("message", "") if isinstance(err, dict) else str(err)
        except ValueError:
            msg = exc.response.text[:200]
        if code in (401, 403):
            return "The API key was rejected. Check that it is copied correctly and is still active."
        if code == 429:
            return "The AI provider's rate limit was reached. Wait a minute and run the audit again."
        return f"The AI provider returned an error ({code}): {msg}"
    if isinstance(exc, requests.ConnectionError):
        return "Could not reach the AI provider. Check your internet connection."
    if isinstance(exc, requests.Timeout):
        return "The AI provider took too long to answer. Try again or pick a smaller model."
    return f"AI review failed: {exc}"


def _is_model_error(exc: Exception) -> bool:
    if not isinstance(exc, requests.HTTPError) or exc.response is None:
        return False
    text = exc.response.text.lower()
    return exc.response.status_code == 404 or "model_not_found" in text or "does not exist" in text \
        or "decommissioned" in text or "not found" in text


def _call(provider: str, model: str, api_key: str, system: str, user: str, timeout: int = 180) -> str:
    if provider in ("Groq (free tier)", "OpenAI"):
        url = ("https://api.groq.com/openai/v1/chat/completions" if provider.startswith("Groq")
               else "https://api.openai.com/v1/chat/completions")
        body = {"model": model, "temperature": 0.1, "max_tokens": 8000,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}}
        headers = {"Authorization": f"Bearer {api_key}"}
        r = requests.post(url, json=body, timeout=timeout, headers=headers)
        if r.status_code == 400 and ("response_format" in r.text or "json" in r.text.lower()):
            body.pop("response_format")            # some models do not support JSON mode
            r = requests.post(url, json=body, timeout=timeout, headers=headers)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    if provider == "Anthropic (Claude)":
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=timeout,
                          headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                          json={"model": model, "max_tokens": 8000, "temperature": 0.1,
                                "system": system, "messages": [{"role": "user", "content": user}]})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])

    if provider == "Google Gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        r = requests.post(url, params={"key": api_key}, timeout=timeout, json={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json",
                                 "maxOutputTokens": 8000}})
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]

    raise ValueError(f"Unknown provider: {provider}")


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def build_prompt(notebook_text: str, dataset_summary: str, findings: list[Finding]) -> str:
    rule_list = "\n".join(
        f"[{i}] ({f.severity.value}) {f.title} | {f.location or 'dataset'} | evidence: {f.evidence}"
        for i, f in enumerate(findings)) or "(none)"
    covered = sorted({c for f in findings for c in f.columns})
    note = (f"\nColumns already covered by the rule findings (do NOT report them again in 'additional'): "
            f"{', '.join(covered)}" if covered else "")
    return (f"## NOTEBOOK\n{notebook_text}\n\n## DATASET SUMMARY\n{dataset_summary}\n\n"
            f"## RULE-BASED FINDINGS\n{rule_list}{note}\n\nReturn the JSON now.")


def run_ai_review(provider: str, api_key: str, notebook_text: str, dataset_summary: str,
                  findings: list[Finding], model: Optional[str] = None) -> AIReview:
    model = model or PROVIDERS[provider]["model"]
    if not api_key:
        return AIReview(ok=False, error="No API key given.", provider=provider, model=model)
    prompt = build_prompt(notebook_text, dataset_summary, findings)
    try:
        try:
            raw = _call(provider, model, api_key, SYSTEM_PROMPT, prompt)
        except requests.HTTPError as exc:
            if not _is_model_error(exc):
                raise
            # the chosen model is unavailable for this key -> switch to one that is
            fallback = best_model(provider, [m for m in list_models(provider, api_key) if m != model])
            if not fallback:
                raise
            model = fallback
            raw = _call(provider, model, api_key, SYSTEM_PROMPT, prompt)
        data = _extract_json(raw)
    except json.JSONDecodeError:
        return AIReview(ok=False, provider=provider, model=model,
                        error=f"The model {model} did not return a readable answer. Pick another model in AI settings.")
    except Exception as exc:
        return AIReview(ok=False, error=friendly_error(exc), provider=provider, model=model)

    review = AIReview(ok=True, provider=provider, model=model,
                      summary=str(data.get("summary", "")).strip(),
                      fixed_code=str(data.get("fixed_code", "")).strip())
    for v in data.get("verdicts", []) or []:
        try:
            review.verdicts[int(v["index"])] = (str(v.get("verdict", "uncertain")), str(v.get("reason", "")))
        except (KeyError, ValueError, TypeError):
            continue
    for a in data.get("additional", []) or []:
        try:
            sev = Severity(str(a.get("severity", "Medium")).capitalize())
        except ValueError:
            sev = Severity.MEDIUM
        cell = a.get("cell")
        line = a.get("line")
        review.additional.append(Finding(
            check_id="ai_" + re.sub(r"\W+", "_", str(a.get("title", "issue")).lower())[:40],
            title=str(a.get("title", "Possible leakage")), severity=sev, category="AI review",
            explanation=str(a.get("explanation", "")), fix=str(a.get("fix", "")),
            fix_code=str(a.get("fix_code", "")),
            cell=int(cell) if isinstance(cell, (int, float)) else None,
            line=int(line) if isinstance(line, (int, float)) else None,
            columns=[str(c) for c in (a.get("columns") or [])], source="llm"))
    return review


# ============================================================================ chat with the audit
CHAT_SYSTEM = """You are the assistant inside LeakLens, a data leakage and model-trust auditor.
You answer questions about ONE audit, described below (notebook, dataset summary, findings and model checks).
Rules:
- Base every answer on the audit evidence. Name the cell/line or column when relevant.
- Use simple English for a student. Short paragraphs; a small code snippet when it helps.
- If the user asks for code, write correct scikit-learn code that avoids leakage (split first, Pipeline).
- If something is not in the audit, say so instead of guessing.
- Politely decline questions unrelated to this project or data science.

=== AUDIT ===
{context}"""


def _chat_call(provider: str, model: str, api_key: str, system: str, history: list[dict], timeout: int = 120) -> str:
    if provider in ("Groq (free tier)", "OpenAI"):
        url = ("https://api.groq.com/openai/v1/chat/completions" if provider.startswith("Groq")
               else "https://api.openai.com/v1/chat/completions")
        r = requests.post(url, timeout=timeout, headers={"Authorization": f"Bearer {api_key}"},
                          json={"model": model, "temperature": 0.3, "max_tokens": 1500,
                                "messages": [{"role": "system", "content": system}] + history})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    if provider == "Anthropic (Claude)":
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=timeout,
                          headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                          json={"model": model, "max_tokens": 1500, "temperature": 0.3, "system": system,
                                "messages": history})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])
    if provider == "Google Gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in history]
        r = requests.post(url, params={"key": api_key}, timeout=timeout, json={
            "systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1500}})
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise ValueError(f"Unknown provider: {provider}")


def chat_reply(provider: str, api_key: str, model: str, context: str, history: list[dict]) -> tuple[bool, str]:
    """history: [{'role': 'user'|'assistant', 'content': str}, ...] ending with the user's question.
    Returns (ok, text)."""
    if not api_key:
        return False, "Add an API key in AI settings to chat about your audit."
    system = CHAT_SYSTEM.format(context=context[:30000])
    try:
        try:
            return True, _chat_call(provider, model, api_key, system, history[-12:]).strip()
        except requests.HTTPError as exc:
            if not _is_model_error(exc):
                raise
            fallback = best_model(provider, [m for m in list_models(provider, api_key) if m != model])
            if not fallback:
                raise
            return True, _chat_call(provider, fallback, api_key, system, history[-12:]).strip()
    except Exception as exc:
        return False, friendly_error(exc)
