"""Exercise 1: /v1/embed endpoint with Pydantic validation (max 100 items)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from openai import AsyncOpenAI
from pydantic import BaseModel, Field


def _load_env() -> None:
    load_dotenv()
    if not os.environ.get("OPENROUTER_API_KEY"):
        for parent in Path(__file__).resolve().parents:
            env_file = parent / ".env"
            if env_file.is_file():
                load_dotenv(env_file)
                break


_load_env()


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    model: str = Field(
        default=os.environ.get(
            "OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small"
        )
    )


class EmbedResponse(BaseModel):
    model: str
    count: int
    dimensions: int
    embeddings: list[list[float]]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.openrouter = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", "missing-key"),
    )
    yield
    await app.state.openrouter.close()


app = FastAPI(title="Embed Endpoint Exercise", lifespan=lifespan)


@app.post("/v1/embed", response_model=EmbedResponse)
async def create_embeddings(body: EmbedRequest, req: Request) -> EmbedResponse:
    resp = await req.app.state.openrouter.embeddings.create(
        model=body.model,
        input=body.texts,
    )
    ordered = sorted(resp.data, key=lambda item: item.index)
    vectors = [item.embedding for item in ordered]
    dims = len(vectors[0]) if vectors else 0
    return EmbedResponse(
        model=body.model,
        count=len(vectors),
        dimensions=dims,
        embeddings=vectors,
    )


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        # Verify validation error when > 100 items are sent
        too_many = client.post("/v1/embed", json={"texts": ["x"] * 101})
        print("Validation status for 101 texts:", too_many.status_code)

        if os.environ.get("OPENROUTER_API_KEY"):
            ok = client.post(
                "/v1/embed", json={"texts": ["FastAPI GenAI", "OpenRouter embeddings"]}
            )
            print("Embed status:", ok.status_code)
            if ok.status_code == 200:
                data = ok.json()
                print(
                    f"Embedded {data['count']} texts -> dims={data['dimensions']} (model={data['model']})"
                )
