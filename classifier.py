from __future__ import annotations

import argparse
import json
import os
import sys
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


def resolve_classifier_weights(weights_path: str | Path | None = None) -> Path:
    env_override = os.environ.get("OCEANLENS_CLS_WEIGHTS", "").strip()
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

    raise FileNotFoundError(f"No classifier weights found in {MODELS_DIR}")


def _load_labels(num_classes: int) -> list[str]:
    for fname in LABEL_CANDIDATES:
        path = REPORTS_DIR / fname
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) == num_classes:
                return [str(x) for x in data]
            if isinstance(data, dict) and len(data) == num_classes:
                return [
                    str(data.get(str(i), data.get(i, f"class_{i}")))
                    for i in range(num_classes)
                ]
        except Exception:
            pass
    if num_classes == len(MARINE_6_SPECIES):
        return list(MARINE_6_SPECIES)
    return [
        MARINE_6_SPECIES[i % len(MARINE_6_SPECIES)] if num_classes > 6 else f"class_{i}"
        for i in range(num_classes)
    ]


def _extract_state_dict(
    payload: Any,
) -> tuple[dict[str, torch.Tensor] | None, list[str] | None, str]:
    arch = "auto"
    labels: list[str] | None = None

    if isinstance(payload, dict):
        for key in ("classes", "class_names", "labels", "label_names"):
            raw = payload.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) > 0:
                labels = [str(x) for x in raw]
                break
        if isinstance(payload.get("arch"), str) and payload["arch"].strip():
            arch = payload["arch"].strip()

        for key in ("model_state_dict", "state_dict", "model"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                return nested, labels, arch

        tensor_items = {k: v for k, v in payload.items() if isinstance(v, torch.Tensor)}
        if len(tensor_items) == len(payload) and len(tensor_items) > 0:
            return tensor_items, labels, arch

    return None, labels, arch


def _build_model_for_checkpoint(
    cleaned: dict[str, torch.Tensor],
    arch_hint: str,
    labels: list[str] | None,
) -> tuple[torch.nn.Module, str]:
    hint = arch_hint.lower()

    if "densenet" in hint or any(k.startswith("features.denseblock") for k in cleaned):
        num_classes = len(labels) if labels else len(MARINE_6_SPECIES)
        for k, v in cleaned.items():
            if k.endswith("classifier.weight") and v.ndim == 2:
                num_classes = int(v.shape[0])
                break
        model = models.densenet121(weights=None)
        model.classifier = torch.nn.Linear(model.classifier.in_features, num_classes)
        return model, "densenet121"

    if "efficientnet" in hint or any(k.startswith("features.0.0.weight") and "blocks" in "".join(cleaned.keys()) for k in cleaned):
        num_classes = len(labels) if labels else len(MARINE_6_SPECIES)
        for k, v in cleaned.items():
            if k.endswith("classifier.1.weight") and v.ndim == 2:
                num_classes = int(v.shape[0])
                break
        model = models.efficientnet_b0(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
        return model, "efficientnet_b0"

    if "resnet" in hint or "fc.weight" in cleaned or "layer4.2.conv3.weight" in cleaned:
        fc_w = cleaned.get("fc.weight")
        num_classes = int(fc_w.shape[0]) if isinstance(fc_w, torch.Tensor) else (len(labels) if labels else len(MARINE_6_SPECIES))
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model, "resnet50"

    num_classes = len(labels) if labels else len(MARINE_6_SPECIES)
    for key in ("classifier.1.weight", "classifier.3.weight"):
        w = cleaned.get(key)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            num_classes = int(w.shape[0])
            break
    model = models.mobilenet_v2(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
    return model, "mobilenet_v2"


def _tensor_to_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return outputs
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        return _tensor_to_logits(outputs[0])
    if isinstance(outputs, dict):
        for k in ("logits", "preds", "output"):
            if k in outputs:
                return _tensor_to_logits(outputs[k])
    raise TypeError(f"Unsupported classifier output type: {type(outputs).__name__}")


def get_classifier_bundle(
    force_reload: bool = False,
    weights_path: str | Path | None = None,
) -> dict[str, Any]:
    global _BUNDLE
    resolved = resolve_classifier_weights(weights_path)

    if not force_reload and _BUNDLE is not None and _BUNDLE.get("weights_path") == resolved:
        return _BUNDLE

    payload = torch.load(resolved, map_location="cpu", weights_only=False)

    if isinstance(payload, torch.nn.Module):
        model = payload.to("cpu").eval()
        arch = model.__class__.__name__
        num_classes = len(MARINE_6_SPECIES)
        if hasattr(model, "fc") and hasattr(model.fc, "out_features"):
            num_classes = int(model.fc.out_features)
        elif hasattr(model, "classifier"):
            clf = model.classifier
            if isinstance(clf, torch.nn.Sequential) and hasattr(clf[-1], "out_features"):
                num_classes = int(clf[-1].out_features)
            elif hasattr(clf, "out_features"):
                num_classes = int(clf.out_features)
        labels = _load_labels(num_classes)
    else:
        state_dict, labels, arch = _extract_state_dict(payload)
        if state_dict is None:
            raise ValueError(f"Unsupported checkpoint structure in {resolved}")

        cleaned = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
            if isinstance(v, torch.Tensor)
        }
        model, arch = _build_model_for_checkpoint(cleaned, arch, labels)
        model.load_state_dict(cleaned, strict=False)
        model.to("cpu").eval()

        if hasattr(model, "fc") and hasattr(model.fc, "out_features"):
            num_classes = int(model.fc.out_features)
        elif hasattr(model, "classifier") and isinstance(model.classifier, torch.nn.Sequential):
            num_classes = int(model.classifier[-1].out_features)
        else:
            num_classes = len(MARINE_6_SPECIES)

        if not labels or len(labels) != num_classes:
            labels = _load_labels(num_classes)

    _BUNDLE = {
        "model": model,
        "labels": labels,
        "arch": arch,
        "weights": resolved.name,
        "weights_path": resolved,
    }
    return _BUNDLE


def predict_classification(
    image: Image.Image | None,
    top_k: int = 5,
    weights_path: str | Path | None = None,
) -> dict[str, Any]:
    if image is None:
        return {"arch": "classifier", "weights": "none", "predictions": []}

    bundle = get_classifier_bundle(weights_path=weights_path)
    model: torch.nn.Module = bundle["model"]
    labels: list[str] = bundle["labels"]

    tensor = _PREPROCESS(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        raw_out = model(tensor)
        logits = _tensor_to_logits(raw_out)
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)
        probs = F.softmax(logits.float(), dim=-1).squeeze(0)

    k = max(1, min(int(top_k), int(probs.numel())))
    scores, indices = torch.topk(probs, k=k)

    predictions: list[dict[str, Any]] = []
    for score, idx in zip(scores.tolist(), indices.tolist()):
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        predictions.append(
            {
                "label": label,
                "class_id": int(idx),
                "confidence": round(float(score), 4),
            }
        )

    return {
        "arch": bundle["arch"],
        "weights": bundle["weights"],
        "predictions": predictions,
    }


def crop_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    pad_ratio: float = 0.10,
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


def classify_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    top_k: int = 1,
    pad_ratio: float = 0.10,
    weights_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    if not detections:
        return detections

    crops = crop_detections(image, detections, pad_ratio=pad_ratio)
    enriched: list[dict[str, Any]] = []

    for det, crop in zip(detections, crops):
        item = dict(det)
        result = predict_classification(crop, top_k=max(1, top_k), weights_path=weights_path)
        preds = result.get("predictions") or []
        if preds:
            item["cls_species"] = preds[0]["label"]
            item["cls_confidence"] = preds[0]["confidence"]
            if top_k > 1:
                item["cls_top_k"] = preds
        enriched.append(item)

    return enriched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OceanLens Classifier CLI")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if not args.image.exists():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 1

    img = Image.open(args.image).convert("RGB")
    result = predict_classification(img, top_k=args.top_k, weights_path=args.weights)
    payload = json.dumps(result, indent=2)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())