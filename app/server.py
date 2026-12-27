"""Web server for the Camouflage Net HSI app.

    python app/server.py            # opens http://127.0.0.1:8000
    python app/server.py --port 9000 --no-browser
"""
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import pipeline

app = FastAPI(title="Camouflage Net HSI")


class NetSpot(BaseModel):
    row: int
    col: int
    size: int = Field(8, ge=1, le=40)
    strength: float = Field(0.8, ge=0.05, le=1.0)


class AnalyzeRequest(BaseModel):
    base: str = "training"
    nets: list[NetSpot] = []
    threshold: float = Field(0.6, ge=0.05, le=0.99)
    min_pixels: int = Field(3, ge=1, le=100)


class RandomRequest(BaseModel):
    count: int = Field(3, ge=1, le=12)
    size: int = Field(8, ge=2, le=20)
    strength: float = Field(0.8, ge=0.05, le=1.0)
    background: str | None = None
    seed: int | None = None


@app.get("/api/health")
def health():
    return {"ok": True, "model": pipeline.NET_MODEL.layers, "params": pipeline.NET_MODEL.params}


@app.get("/api/info")
def info():
    return pipeline.info()


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    try:
        return pipeline.analyze(req.base, [n.model_dump() for n in req.nets], req.threshold, req.min_pixels)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/pixel")
def pixel(scene_id: str, row: int, col: int):
    try:
        return pipeline.pixel(scene_id, row, col)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.post("/api/random-nets")
def random_nets(req: RandomRequest):
    return {"nets": pipeline.random_nets(req.count, req.size, req.strength, req.background, req.seed)}


@app.post("/api/upload")
async def upload(request: Request, filename: str = "scene.npy"):
    raw = await request.body()
    if len(raw) > 400 * 1024 * 1024:
        raise HTTPException(413, "File is larger than 400 MB.")
    try:
        return pipeline.upload(raw, filename)
    except ValueError as e:
        raise HTTPException(400, str(e))


app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent / "static", html=True), name="static")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"\n  Camouflage Net HSI is running at  {url}\n  Press Ctrl+C to stop.\n")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
