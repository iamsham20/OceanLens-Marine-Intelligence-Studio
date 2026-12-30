from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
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
    "best_custom_cnn.pt",
    "best_densenet121.pt",
    "best_efficientnet_b0.pt",
    "best_resnet50.pt",
    "marine_cls_resnet50.pt",
    "mobilenetv2_marine.pt",
    "mobilenetv2_marine.pth",
    "classifier_best.pt",
)

LABEL_CANDIDATES: tuple[str, ...] = (
    "class_names.json",
    "labels.json",
    "cls_labels.json",
    "label_map.json",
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


class CustomMarineCNN(nn.Module):
    """Fallback CNN head if a custom_cnn checkpoint is selected."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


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


def _infer_arch_name(weights_path: Path, payload: Any) -> str:
    if isinstance(payload, dict):
        for key in ("arch", "model_name", "backbone"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    stem = weights_path.stem.lower()
    for arch in ("densenet121", "efficientnet_b0", "resnet50", "mobilenet_v2", "custom_cnn"):
        if arch.replace("_", "") in stem.replace("_", ""):
            return arch
    return "mobilenet_v2"


def _extract_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, nn.Module):
        return payload.state_dict()
    if isinstance(payload, dict):
        for key in ("state_dict", "model_state_dict", "model", "weights"):
            inner = payload.get(key)
            if isinstance(inner, dict):
                return inner
        if all(isinstance(v, torch.Tensor) for v in payload.values()):
            return payload
    raise ValueError("Unsupported checkpoint format for classifier.")


def _infer_num_classes(state_dict: dict[str, torch.Tensor], arch: str) -> int:
    candidates: list[int] = []
    for key, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
            continue
        lower = key.lower()
        if any(tok in lower for tok in ("classifier", "fc", "head")):
            if lower.endswith("weight"):
                candidates.append(int(tensor.shape[0]))
    if candidates:
        return candidates[-1]
    if arch == "mobilenet_v2":
        return len(MARINE_6_SPECIES)
    return len(MARINE_6_SPECIES)


def _build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    if arch == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    if arch == "custom_cnn":
        return CustomMarineCNN(num_classes=num_classes)

    model = models.mobilenet_v2(weights=None)
    in_f = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_f, num_classes)
    return model


def _load_class_names(num_classes: int, payload: Any) -> list[str]:
    if isinstance(payload, dict):
        classes = payload.get("classes") or payload.get("class_names")
        if isinstance(classes, list) and len(classes) == num_classes:
            return [str(c) for c in classes]

    for name in LABEL_CANDIDATES:
        path = REPORTS_DIR / name
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, list) and len(data) == num_classes:
            return [str(x) for x in data]
        if isinstance(data, dict) and name != "label_map.json":
            ordered = [data.get(str(i)) for i in range(num_classes)]
            if all(v is not None for v in ordered):
                return [str(v) for v in ordered]

    if num_classes == len(MARINE_6_SPECIES):
        return list(MARINE_6_SPECIES)
    return [f"class_{i}" for i in range(num_classes)]


def get_classifier_bundle(
    force_reload: bool = False,
    weights_path: str | Path | None = None,
) -> dict[str, Any]:
    global _BUNDLE
    resolved_path = resolve_classifier_weights(weights_path)
    cache_key = str(resolved_path.resolve())

    if not force_reload and _BUNDLE is not None and _BUNDLE.get("key") == cache_key:
        return _BUNDLE

    payload = torch.load(resolved_path, map_location="cpu", weights_only=False)
    if isinstance(payload, nn.Module):
        model = payload.eval()
        arch = type(model).__name__.lower()
        out_probe = model(torch.zeros(1, 3, 224, 224))
        num_classes = int(out_probe.shape[-1])
        class_names = _load_class_names(num_classes, None)
    else:
        arch = _infer_arch_name(resolved_path, payload)
        state_dict = _extract_state_dict(payload)
        cleaned = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        num_classes = _infer_num_classes(cleaned, arch)
        model = _build_model(arch, num_classes)
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if len(missing) > 20 and arch != "custom_cnn":
            for fallback_arch in ("mobilenet_v2", "resnet50", "efficientnet_b0", "densenet121", "custom_cnn"):
                if fallback_arch == arch:
                    continue
                candidate = _build_model(fallback_arch, num_classes)
                cand_missing, _ = candidate.load_state_dict(cleaned, strict=False)
                if len(cand_missing) < len(missing):
                    model = candidate
                    arch = fallback_arch
                    missing = cand_missing
                    break
        model.eval()
        class_names = _load_class_names(num_classes, payload)

    _BUNDLE = {
        "key": cache_key,
        "arch": arch,
        "weights": resolved_path.name,
        "model": model,
        "num_classes": num_classes,
        "class_names": class_names,
    }
    return _BUNDLE


def predict_classification(
    image: Image.Image,
    top_k: int = 6,
    weights_path: str | Path | None = None,
) -> dict[str, Any]:
    bundle = get_classifier_bundle(weights_path=weights_path)
    model: nn.Module = bundle["model"]
    class_names: list[str] = bundle["class_names"]

    tensor = _PREPROCESS(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        logits = model(tensor)
        probs = F.softmax(logits, dim=-1).squeeze(0)

    k = min(max(1, int(top_k)), probs.numel())
    scores, indices = torch.topk(probs, k=k)
    predictions: list[dict[str, Any]] = []
    for idx, score in zip(indices.tolist(), scores.tolist()):
        raw_label = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        predictions.append(
            {
                "class_id": idx,
                "label": raw_label,
                "confidence": round(float(score), 4),
            }
        )

    return {
        "arch": bundle["arch"],
        "weights": bundle["weights"],
        "num_classes": bundle["num_classes"],
        "predictions": predictions,
    }


def classify_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    top_k: int = 1,
    pad_ratio: float = 0.10,
    weights_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    if not detections:
        return detections
    w, h = image.size
    enriched: list[dict[str, Any]] = []
    for det in detections:
        box = det.get("box", [0, 0, w, h])
        x1, y1, x2, y2 = [float(v) for v in box]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        px, py = bw * pad_ratio, bh * pad_ratio
        crop = image.crop(
            (
                max(0, int(x1 - px)),
                max(0, int(y1 - py)),
                min(w, int(x2 + px)),
                min(h, int(y2 + py)),
            )
        )
        res = predict_classification(crop, top_k=top_k, weights_path=weights_path)
        preds = res.get("predictions", [])
        updated = dict(det)
        if preds:
            updated["cls_species"] = preds[0]["label"]
            updated["cls_confidence"] = preds[0]["confidence"]
            updated["cls_top_k"] = preds
        enriched.append(updated)
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="OceanLens Classifier CLI")
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()
    img = Image.open(args.image).convert("RGB")
    out = predict_classification(img, top_k=args.top_k, weights_path=args.weights)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
