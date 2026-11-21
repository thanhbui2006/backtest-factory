"""Strategy gacha: pull random files from `code to test/algotrading`, then keep or discard each one.
Keep moves the file to `code to test/kept/`, discard to `code to test/_trash/` (recoverable, nothing is deleted)."""
import os
import random
import shutil
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
POOL = os.path.join(ROOT, "code to test", "algotrading")
DEST = {"keep": os.path.join(ROOT, "code to test", "kept"), "discard": os.path.join(ROOT, "code to test", "_trash")}

router = APIRouter()


def _pool():
    return sorted(f for f in os.listdir(POOL) if f.endswith(".py")) if os.path.isdir(POOL) else []


def _count(path):
    return len([f for f in os.listdir(path) if f.endswith(".py")]) if os.path.isdir(path) else 0


@router.get("/api/gacha/stats")
def stats():
    return {"left": len(_pool()), "kept": _count(DEST["keep"]), "trashed": _count(DEST["discard"])}


@router.get("/api/gacha/pull")
def pull(n: int = 6):
    files = random.sample(_pool(), min(max(n, 1), 12, len(_pool())))
    cards = []
    for f in files:
        with open(os.path.join(POOL, f), encoding="utf-8", errors="replace") as fh:
            code = fh.read()
        note = code.split("\n", 1)[0].lstrip("# ").strip()
        cards.append({"file": f, "name": f[:-3].split("_", 1)[-1].replace("_", " ").title(), "note": note, "code": code})
    return {"cards": cards, "left": len(_pool()), "kept": _count(DEST["keep"]), "trashed": _count(DEST["discard"])}


class Decision(BaseModel):
    file: str
    action: Literal["keep", "discard"]


@router.post("/api/gacha/decide")
def decide(d: Decision):
    name = os.path.basename(d.file)
    src = os.path.join(POOL, name)
    if name != d.file or not name.endswith(".py") or not os.path.isfile(src):
        raise HTTPException(status_code=404, detail="File not in the pool")
    os.makedirs(DEST[d.action], exist_ok=True)
    shutil.move(src, os.path.join(DEST[d.action], name))
    return {"left": len(_pool()), "kept": _count(DEST["keep"]), "trashed": _count(DEST["discard"])}


@router.get("/gacha")
def page():
    return FileResponse(os.path.join(ROOT, "frontend", "gacha.html"))
