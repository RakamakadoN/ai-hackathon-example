"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

import os

import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()
LLAMA_URL = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") if os.getenv("TUTOR_BACKEND") == "llamacpp" else None


class TutorRequest(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True)

    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/health")
def health():
    """Сервис готов, только когда готова модель."""
    if LLAMA_URL:
        try:
            ready = requests.get(LLAMA_URL + "/health", timeout=3).ok
        except Exception:  # noqa: BLE001
            ready = False
        if not ready:
            return JSONResponse({"status": "model is not ready"}, status_code=503)
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()
