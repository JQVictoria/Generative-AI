# utils/clients.py
import os
from collections.abc import Generator
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


def _load_env() -> None:
    load_dotenv()
    if not os.environ.get("OPENROUTER_API_KEY"):
        for parent in Path(__file__).resolve().parents:
            env_file = parent / ".env"
            if env_file.is_file():
                load_dotenv(env_file)
                break


_load_env()


def _get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


@st.cache_resource
def get_openrouter_client() -> OpenAI:
    api_key = _get_secret("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY belum disetel di .streamlit/secrets.toml atau .env."
        )
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def get_chat_model() -> str:
    return _get_secret("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini").strip()


def get_embed_model() -> str:
    return _get_secret(
        "OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small"
    ).strip()


def stream_text(stream) -> Generator[str, None, None]:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
