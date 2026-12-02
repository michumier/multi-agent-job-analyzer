"""Model factory. Swap providers with LLM_PROVIDER without touching the graph."""

from __future__ import annotations

import json
import os
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "nvidia").lower()

    if provider == "nvidia":
        from langchain_openai import ChatOpenAI  # NVIDIA NIM is OpenAI-compatible

        key = os.getenv("NVIDIA_API_KEY")
        if not key:
            raise RuntimeError("NVIDIA_API_KEY is missing (see .env.example)")
        return ChatOpenAI(
            model=os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            api_key=key,
            temperature=0,
            max_tokens=4000,
            timeout=110,
            max_retries=0,  # retries live in resilience.py, where they are visible
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # pip install langchain-anthropic

        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            temperature=0, max_tokens=4000, max_retries=0,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama  # pip install langchain-ollama

        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.1"), temperature=0)

    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def call_llm(llm, system: str, user: str) -> str:
    reply = llm.invoke([SystemMessage(system), HumanMessage(user)])
    content = reply.content
    if isinstance(content, list):  # some providers return content blocks
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content


def json_instructions(schema: type[BaseModel]) -> str:
    return (
        "\n\nReply with ONE JSON object and nothing else, matching this JSON Schema:\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )


def parse_json(text: str, schema: type[BaseModel]) -> BaseModel:
    """Strict: anything that isn't a valid object of `schema` raises."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in model reply: {text[:80]!r}")
    return schema.model_validate_json(match.group())
