from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = ROOT / "artifacts" / "reports"

MARINE_6_SPECIES: tuple[str, ...] = (
    "Fish",
    "Shark",
    "Ray",
    "Turtle",
    "Jellyfish",
    "Coral / Invertebrate",
)

RED_BOX_COLOR = "#FF2A2A"

WEIGHT_CANDIDATES: tuple[str, ...] = (
    "marine_best.pt",
    "best_yolov8n.pt",
    "best.pt",
)

_YOLO_MODEL: YOLO | None = None
_ACTIVE_WEIGHTS: Path | None = None


def _get_secret_or_env(key: str) -> str:
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st  # type: ignore

        val = str(st.secrets.get(key, "")).strip()
        if val:
            return val
    except Exception:
        pass
    return ""


def _download_yolo_from_url() -> Path | None:
    url = _get_secret_or_env("OL_YOLO_WEIGHTS_URL")
    if not url:
        return None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    filename = Path(url.split("?")[0]).name or "marine_best.pt"
    if not filename.endswith((".pt", ".pth", ".onnx")):
        filename = "marine_best.pt"
    target = MODELS_DIR / filename
    if target.exists() and target.stat().st_size > 0:
        return target
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "OceanLens/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, target.open("wb") as out:
            out.write(resp.read())
        if target.exists() and target.stat().st_size > 0:
            return target
    except Exception:
        target.unlink(missing_ok=True)
    return None


def resolve_yolo_weights(weights_path: str | Path | None = None) -> Path:
    env_override = _get_secret_or_env("OCEANLENS_YOLO_WEIGHTS")
    raw = weights_path if weights_path is not None else (env_override or None)

    if raw is not None:
        explicit = Path(raw)
        if not explicit.is_absolute():
            if (ROOT / explicit).exists():
                explicit = ROOT / explicit
            elif (MODELS_DIR / explicit).exists():
                explicit = MODELS_DIR / explicit
        if explicit.exists():
            return explicit
        raise FileNotFoundError(f"Specified YOLO weights not found: {explicit}")

    for base in (MODELS_DIR, ROOT):
        if not base.exists():
            continue
        for name in WEIGHT_CANDIDATES:
            candidate = base / name
            if candidate.exists():
                return candidate
        pt_files = sorted(base.glob("*.pt"))
        if pt_files:
            return pt_files[0]

    downloaded = _download_yolo_from_url()
    if downloaded is not None:
        return downloaded

    raise FileNotFoundError(f"No YOLO weights found in {MODELS_DIR}")


def get_yolo_model(
    force_reload: bool = False,
    weights_path: str | Path | None = None,
) -> YOLO:
    global _YOLO_MODEL, _ACTIVE_WEIGHTS
    resolved = resolve_yolo_weights(weights_path)
    if force_reload or _YOLO_MODEL is None or _ACTIVE_WEIGHTS != resolved:
        _YOLO_MODEL = YOLO(resolved.as_posix())
        _ACTIVE_WEIGHTS = resolved
    return _YOLO_MODEL
