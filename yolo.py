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
        import streamlit as st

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


def _load_6_species_map() -> dict[int, str]:
    for fname in ("class_names.json", "labels.json", "marine_6_classes.json"):
        path = REPORTS_DIR / fname
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) >= 6:
                return {i: str(data[i]) for i in range(6)}
            if isinstance(data, dict) and data:
                return {int(k): str(v) for k, v in data.items()}
        except Exception:
            pass
    return {i: name for i, name in enumerate(MARINE_6_SPECIES)}


def _resolve_label(names: Any, class_id: int) -> str:
    species_map = _load_6_species_map()
    if isinstance(names, dict) and len(names) >= 6 and class_id in names:
        return str(names[class_id])
    if isinstance(names, (list, tuple)) and len(names) >= 6 and 0 <= class_id < len(names):
        return str(names[class_id])
    return species_map.get(class_id, MARINE_6_SPECIES[class_id % len(MARINE_6_SPECIES)])


def predict_detections(
    image: Image.Image | None,
    conf: float = 0.25,
    imgsz: int = 416,
    max_det: int = 20,
    iou: float = 0.45,
    weights_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    if image is None:
        return []

    rgb = image.convert("RGB")
    width, height = rgb.size
    model = get_yolo_model(weights_path=weights_path)

    results = model.predict(
        source=rgb,
        imgsz=int(imgsz),
        iou=float(iou),
        device="cpu",
        workers=0,
        conf=float(conf),
        max_det=int(max_det),
        verbose=False,
    )
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return []

    result = results[0]
    names = result.names or model.names or {}

    boxes = result.boxes.xyxy.cpu().tolist()
    class_ids = result.boxes.cls.cpu().tolist()
    confidences = result.boxes.conf.cpu().tolist()

    detections: list[dict[str, Any]] = []
    for idx, (box, cid, score) in enumerate(zip(boxes, class_ids, confidences)):
        x1 = max(0.0, min(float(width), float(box[0])))
        y1 = max(0.0, min(float(height), float(box[1])))
        x2 = max(0.0, min(float(width), float(box[2])))
        y2 = max(0.0, min(float(height), float(box[3])))
        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(cid)
        detections.append(
            {
                "id": idx,
                "species": _resolve_label(names, class_id),
                "class_id": class_id,
                "confidence": round(float(score), 4),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return detections


def crop_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    pad_ratio: float = 0.08,
) -> list[Image.Image]:
    if not detections:
        return []

    rgb = image.convert("RGB")
    width, height = rgb.size
    crops: list[Image.Image] = []

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        bw = max(1.0, float(x2) - float(x1))
        bh = max(1.0, float(y2) - float(y1))
        px = bw * float(pad_ratio)
        py = bh * float(pad_ratio)

        crop_box = (
            max(0, int(float(x1) - px)),
            max(0, int(float(y1) - py)),
            min(width, int(float(x2) + px)),
            min(height, int(float(y2) + py)),
        )
        crops.append(rgb.crop(crop_box))

    return crops


def annotate_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    line_width: int = 3,
    box_color: str = RED_BOX_COLOR,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        species = str(det.get("cls_species") or det.get("species", "Fish"))
        conf = float(
            det.get("cls_confidence")
            if det.get("cls_confidence") is not None
            else det.get("confidence", 0.0)
        )
        tag = f"{species} {conf:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=line_width)
        bbox = draw.textbbox((x1, y1), tag, font=font)
        tw = (bbox[2] - bbox[0]) + 8
        th = (bbox[3] - bbox[1]) + 4
        ty1 = max(0, y1 - th - 2)
        draw.rectangle([x1, ty1, x1 + tw, ty1 + th], fill=box_color)
        draw.text((x1 + 4, ty1 + 2), tag, fill="#FFFFFF", font=font)

    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OceanLens YOLOv8n CLI")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--max-det", type=int, default=20)
    parser.add_argument("--out-image", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if not args.image.exists():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 1

    img = Image.open(args.image).convert("RGB")
    detections = predict_detections(
        img,
        conf=args.conf,
        imgsz=args.imgsz,
        max_det=args.max_det,
        iou=args.iou,
        weights_path=args.weights,
    )

    if args.out_image:
        args.out_image.parent.mkdir(parents=True, exist_ok=True)
        annotate_detections(img, detections).save(args.out_image)

    payload = json.dumps(detections, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
