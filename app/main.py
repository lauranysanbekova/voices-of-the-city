"""Stage 4 - routing API.

GET  /health   -> liveness + which model version is loaded
POST /predict  -> topic for one or more citizen messages (Pydantic-validated)
GET  /         -> tiny HTML page for the demo video

Model location: $MODEL_DIR (default ./models); the live version is named in $MODEL_DIR/CURRENT.
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from voices.router import DISCLAIMER, Router, current_model_path

STATE: dict = {"router": None, "error": None, "loaded_at": None}
SUPPORTED_LANGS = Literal["en", "ru", "tr", "ar", "sw", "kk", "de", "es", "fr"]


def load_model() -> None:
    try:
        path = current_model_path(os.getenv("MODEL_DIR", "models"))
        STATE.update(router=Router.load(path), error=None, loaded_at=time.time(), path=str(path))
    except Exception as e:  # keep the service up; /health reports the problem
        STATE.update(router=None, error=f"{type(e).__name__}: {e}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(title="Voices of the City - message router", version="1.0.0", lifespan=lifespan)


class Message(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="citizen message, any language")
    lang: Optional[SUPPORTED_LANGS] = Field(None, description="optional ISO code; detected if omitted")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain non-whitespace characters")
        return v.strip()


class PredictRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=64)


class TopicScore(BaseModel):
    topic: str
    p: float


class Prediction(BaseModel):
    topic: str
    confidence: float = Field(..., ge=0, le=1)
    top_k: list[TopicScore]
    language: str
    needs_human_review: bool


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]
    disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    r = STATE["router"]
    if r is None:
        raise HTTPException(status_code=503, detail={"status": "model_not_loaded", "error": STATE["error"]})
    return {"status": "ok", "model_version": r.version, "encoder": r.encoder_name,
            "n_topics": len(r.topics), "alpha": r.alpha}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    r: Router | None = STATE["router"]
    if r is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    preds = r.predict_texts([m.text for m in req.messages], [m.lang for m in req.messages])
    return PredictResponse(model_version=r.version, predictions=preds)


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html><meta charset=utf-8><title>Voices of the City</title>
<style>body{font:16px system-ui;max-width:640px;margin:40px auto}textarea{width:100%;height:90px}
pre{background:#f4f4f4;padding:12px;white-space:pre-wrap}</style>
<h2>Voices of the City - message router</h2><p>Write a request in any language.</p>
<textarea id=t>разбуди меня завтра в семь утра</textarea><br><button onclick=go()>Route</button><pre id=o></pre>
<script>async function go(){const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({messages:[{text:document.getElementById('t').value}]})});
document.getElementById('o').textContent=JSON.stringify(await r.json(),null,2)}</script>"""
