from __future__ import annotations

import json
import os
import re
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.core.config import Settings
from app.models.video import TranscriptChunk


class LLMNotConfiguredError(RuntimeError):
    pass


def summarize_transcript(
    *,
    settings: Settings,
    chunks: list[TranscriptChunk],
    language: str,
    detail_level: str,
    provider: str | None,
    temperature: float,
    model_name: str | None,
) -> tuple[str, str]:
    # Code ở đây
    return result, model


def generate_study_artifact(
    *,
    settings: Settings,
    chunks: list[TranscriptChunk],
    artifact_type: str,
    language: str,
    provider: str | None,
    temperature: float,
    model_name: str | None,
) -> tuple[dict[str, Any], str]:
    # Code ở đây
    return _parse_json_object(raw), model


def _build_llm(*, settings: Settings, provider: str, model: str, temperature: float):
    if provider == "openai":
        if not settings.openai_api_key:
            raise LLMNotConfiguredError("OPENAI_API_KEY is not configured.")
        from langchain_openai import ChatOpenAI

        os.environ["OPENAI_API_KEY"] = settings.openai_api_key
        return ChatOpenAI(model=model, temperature=temperature)

    if not settings.groq_api_key:
        raise LLMNotConfiguredError("GROQ_API_KEY is not configured.")
    os.environ["GROQ_API_KEY"] = settings.groq_api_key
    return ChatGroq(model=model, temperature=temperature)


def _normalize_provider(provider: str) -> str:
    normalized = provider.lower().strip()
    if normalized not in {"groq", "openai"}:
        raise LLMNotConfiguredError(f"Unsupported AI provider: {provider}")
    return normalized


def _summary_format(*, language: str, detail_level: str) -> str:
    if language == "en":
        formats = {
            "brief": "Output:\n1. TL;DR (2-3 sentences)\n2. 5 key points\n3. One study takeaway",
            "standard": "Output:\n1. TL;DR (3-4 sentences)\n2. Main points (8-12 bullets)\n3. Key terms\n4. Study questions",
            "deep": "Output:\n1. Executive summary\n2. Structured outline\n3. Key terms and concepts\n4. Timeline if available\n5. Open research or study questions",
        }
    else:
        formats = {
            "brief": "Đầu ra:\n1. TL;DR (2-3 câu)\n2. 5 ý chính\n3. Một takeaway học tập",
            "standard": "Đầu ra:\n1. TL;DR (3-4 câu)\n2. Ý chính (8-12 bullet)\n3. Thuật ngữ quan trọng\n4. Câu hỏi ôn tập",
            "deep": "Đầu ra:\n1. Tóm tắt điều hành\n2. Dàn ý có cấu trúc\n3. Thuật ngữ/khái niệm chính\n4. Timeline nếu có\n5. Câu hỏi nghiên cứu hoặc học sâu",
        }
    return formats[detail_level]


def _parse_json_object(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return {"type": "raw", "items": [], "raw": raw}
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"type": "raw", "items": [], "raw": raw}

    if isinstance(parsed, dict):
        return parsed
    return {"type": "list", "items": parsed if isinstance(parsed, list) else [parsed]}
