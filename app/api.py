"""
api.py - a small REST API with FastAPI.

Run:   uvicorn app.api:app --reload
Docs:  http://localhost:8000/docs   (FastAPI generates an interactive page for free)
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.agent import ask
from app.config import MAX_QUESTION_CHARS

app = FastAPI(title="Ask the Premier League", version="0.1.0",
              description="Questions about the 2024/25 Premier League, answered by a LangGraph agent.")


# Pydantic models describe and VALIDATE the JSON going in and out.
# A request with an empty or too-long question is rejected with HTTP 422 automatically.
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS,
                          examples=["How many points did Arsenal finish with?"])


class AskResponse(BaseModel):
    request_id: str
    answer: str
    route: str
    sql: str | None
    sources: list[str]
    latency_ms: int


@app.get("/health")
def health() -> dict:
    """Used by Docker / cloud platforms to check the service is alive."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(body: AskRequest) -> dict:
    # A plain "def" (not "async def"): FastAPI runs it in a thread pool,
    # which is right because ask() makes blocking network calls to the LLM.
    return ask(body.question)
