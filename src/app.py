import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import inference

MAX_ALLOWED_TOKENS = 1000
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")


@asynccontextmanager
async def lifespan(app: FastAPI):
    inference.load_model()  # load once at startup, not per-request
    yield


app = FastAPI(title="Scratch Transformer", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = ""
    max_new_tokens: int = Field(default=300, ge=1, le=MAX_ALLOWED_TOKENS)


class GenerateResponse(BaseModel):
    text: str


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    try:
        text = inference.generate_text(req.prompt, max_new_tokens=req.max_new_tokens)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return GenerateResponse(text=text)


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
