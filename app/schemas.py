from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    document_name: str
    text: str
    chapter: str = ""
    clause: str = ""
    page: int = 1
    effective_date: str = ""
    parent_text: str = ""


class Hit(BaseModel):
    chunk: Chunk
    score: float


class Turn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    doc_id: str | None = None
    document_name: str | None = None
    chapter: str | None = None
    effective_date_from: str | None = Field(default=None, max_length=32)
    summary: str = Field(default="", max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=3)


class ModelAnswer(BaseModel):
    answer: str = Field(default="", max_length=12000)
    citations: list[str] = Field(default_factory=list, max_length=20)
    insufficient: bool = False


class Answer(BaseModel):
    request_id: str
    answer: str
    citations: list[Chunk] = Field(default_factory=list)
    confidence: float = 0
    refused: bool = False
    reason: str = ""
    mode: str
    usage: dict[str, int] = Field(default_factory=dict)


class Feedback(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=2000)
