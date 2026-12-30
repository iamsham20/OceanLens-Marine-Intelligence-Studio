from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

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

WEIGHT_CANDIDATES: tuple[str, ...] = (
    "best_mobilenet_v2.pt",
    "best_classifier.pt",
    "marine_cls_resnet50.pt",
    "best_efficientnet_b0.pt",
    "best_densenet121.pt",
    "mobilenetv2_marine.pt",
    "mobilenetv2_marine.pth",
    "classifier_best.pt",
)

LABEL_CANDIDATES: tuple[str, ...] = (
    "class_names.json",
    "labels.json",
    "cls_labels.json",
)

_BUNDLE: dict[str, Any] | None = None

_PREPROCESS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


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


def _download_cls_from_url() -> Path | None:
    url = _get_secret_or_env("OL_CLS_WEIGHTS_URL")
    if not url:
        return None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    filename = Path(url.split("?")[0]).name or "best_mobilenet_v2.pt"
    if not filename.endswith((".pt", ".pth", ".onnx")):
        filename = "best_mobilenet_v2.pt"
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


def resolve_classifier_weights(weights_path: str | Path | None = None) -> Path:
    env_override = _get_secret_or_env("OCEANLENS_CLS_WEIGHTS")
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
        raise FileNotFoundError(f"Specified classifier weights not found: {explicit}")

    for base in (MODELS_DIR, ROOT):
        if not base.exists():
            continue
        for name in WEIGHT_CANDIDATES:
            candidate = base / name
            if candidate.exists():
                return candidate

    for base in (MODELS_DIR, ROOT):
        if not base.exists():
            continue
        for path in sorted(base.glob("*.pt")) + sorted(base.glob("*.pth")):
            stem = path.stem.lower()
            if "yolo" not in stem and "marine_best" not in stem:
                return path

    downloaded = _download_cls_from_url()
    if downloaded is not None:
        return downloaded

    raise FileNotFoundError(f"No classifier weights found in {MODELS_DIR}")
