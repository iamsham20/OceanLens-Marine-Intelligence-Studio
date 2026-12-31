from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = ROOT / "artifacts" / "reports"
DATA_DIR = ROOT / "data"
FALLBACK_DATA_DIR = ROOT / "ocean-samples"

from yolo import (
    MARINE_6_SPECIES,
    RED_BOX_COLOR,
    crop_detections,
    get_yolo_model,
    predict_detections,
    resolve_yolo_weights,
)

try:
    from classifier import (
        classify_detections,
        get_classifier_bundle,
        predict_classification,
        resolve_classifier_weights,
    )

    HAS_CLASSIFIER = True
    CLASSIFIER_ERROR = ""
except Exception as exc:
    HAS_CLASSIFIER = False
    CLASSIFIER_ERROR = str(exc)

st.set_page_config(
    page_title="OceanLens · Marine Intelligence Studio",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        .stApp, [data-testid="stAppViewContainer"] {
            font-family: 'Space Grotesk', sans-serif;
            background:
                radial-gradient(ellipse 80% 48% at 88% 0%, rgba(14, 165, 233, 0.22), transparent 60%),
                radial-gradient(ellipse 60% 42% at 10% 20%, rgba(20, 184, 166, 0.16), transparent 55%),
                linear-gradient(180deg, #030a14 0%, #061627 52%, #02070f 100%) !important;
            color: #f1f5f9 !important;
        }
        [data-testid="stHeader"] {
            background: rgba(3, 10, 20, 0.78) !important;
            backdrop-filter: blur(12px);
            border-bottom: 1px solid rgba(125, 211, 252, 0.14);
        }
        [data-testid="stSidebar"] {
            min-width: 270px !important;
            background: linear-gradient(180deg, #061424 0%, #030a13 100%) !important;
            border-right: 1px solid rgba(56, 189, 248, 0.18) !important;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0 !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label {
            padding: 0.62rem 0.85rem !important;
            border-radius: 12px !important;
            margin-bottom: 0.32rem !important;
            background: rgba(12, 34, 58, 0.55) !important;
            border: 1px solid rgba(125, 211, 252, 0.14) !important;
        }
        code, pre, [data-testid="stCodeBlock"] {
            font-family: 'JetBrains Mono', monospace !important;
        }
        .main .block-container {
            padding-top: 1.2rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }
        .ol-hero {
            background:
                radial-gradient(circle at 92% 18%, rgba(255, 42, 42, 0.22), transparent 36%),
                radial-gradient(circle at 14% 88%, rgba(45, 212, 191, 0.18), transparent 46%),
                linear-gradient(135deg, rgba(8, 32, 54, 0.94) 0%, rgba(6, 20, 37, 0.96) 62%, rgba(11, 49, 65, 0.90) 100%);
            border: 1px solid rgba(125, 211, 252, 0.24);
            border-left: 6px solid #ff2a2a;
            border-radius: 20px;
            padding: 1.75rem 2.05rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 24px 56px rgba(0, 0, 0, 0.45);
        }
        .ol-pill {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #fecaca;
            background: rgba(255, 42, 42, 0.18);
            border: 1px solid rgba(255, 42, 42, 0.48);
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            margin-bottom: 0.6rem;
        }
        .ol-hero h1 {
            margin: 0;
            font-size: 2.15rem;
            font-weight: 700;
            color: #f8fafc !important;
        }
        .ol-hero p {
            margin: 0.45rem 0 0 0;
            color: #bae6fd !important;
            font-size: 1.03rem;
        }
        .ol-header {
            background: rgba(9, 27, 47, 0.80);
            border: 1px solid rgba(125, 211, 252, 0.20);
            border-left: 5px solid #ff2a2a;
            border-radius: 16px;
            padding: 1.05rem 1.35rem;
            margin: 0.4rem 0 1.05rem 0;
        }
        .ol-header h3 {
            margin: 0;
            font-size: 1.45rem;
            color: #f8fafc !important;
        }
        .ol-header p {
            margin: 0.25rem 0 0 0;
            color: #94a3b8 !important;
            font-size: 0.96rem;
        }
        .ol-card {
            background: rgba(9, 26, 45, 0.80);
            border: 1px solid rgba(125, 211, 252, 0.18);
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            min-height: 112px;
        }
        .ol-card strong {
            display: block;
            color: #7dd3fc;
            font-size: 1.06rem;
            margin-bottom: 0.3rem;
        }
        .ol-card span {
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(9, 26, 45, 0.86);
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 16px;
            padding: 1rem 1.15rem;
        }
        div[data-testid="stMetric"] label {
            color: #94a3b8 !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-size: 1.75rem !important;
        }
        [data-testid="stExpander"] {
            background: rgba(9, 26, 45, 0.78);
            border: 1px solid rgba(125, 211, 252, 0.22);
            border-radius: 16px;
            margin-bottom: 1.05rem;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(125, 211, 252, 0.22);
            border-radius: 14px;
            overflow: hidden;
        }
        .stButton > button[kind="primary"], .stDownloadButton > button {
            background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(254, 202, 202, 0.35) !important;
            border-radius: 11px !important;
            font-weight: 600 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_secret_or_env(key: str) -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


def _download_weight(env_key: str, default_name: str) -> Path | None:
    url = _get_secret_or_env(env_key)
    if not url:
        return None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    filename = Path(url.split("?")[0]).name or default_name
    if not filename.endswith((".pt", ".pth", ".onnx")):
        filename = default_name
    target = MODELS_DIR / filename
    if target.exists() and target.stat().st_size > 0:
        return target
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "OceanLens/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, target.open("wb") as out:
            out.write(resp.read())
        return target
    except Exception:
        if target.exists():
            target.unlink(missing_ok=True)
        return None


def ensure_remote_weights() -> None:
    _download_weight("OL_YOLO_WEIGHTS_URL", "best_yolov8n.pt")
    _download_weight("OL_CLS_WEIGHTS_URL", "best_mobilenet_v2.pt")
    _download_weight("OL_BEST_CLASSIFIER_URL", "best_classifier.pt")
    _download_weight("OL_CUSTOM_CNN_URL", "best_custom_cnn.pt")
    _download_weight("OL_DENSENET121_URL", "best_densenet121.pt")
    _download_weight("OL_EFFICIENTNET_B0_URL", "best_efficientnet_b0.pt")
    _download_weight("OL_RESNET50_URL", "best_resnet50.pt")


def load_json_report(filename: str) -> dict[str, Any] | list[Any] | None:
    path = REPORTS_DIR / filename
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_label_map() -> dict[str, str]:
    payload = load_json_report("label_map.json")
    if isinstance(payload, dict):
        return {str(k): str(v) for k, v in payload.items()}
    return {}


def map_label(raw_label: str, label_map: dict[str, str]) -> str:
    return label_map.get(raw_label, raw_label)


def list_weights() -> tuple[list[Path], list[Path]]:
    ensure_remote_weights()
    files: list[Path] = []
    for folder in (MODELS_DIR, ROOT):
        if folder.exists():
            files.extend(sorted(folder.glob("*.pt")))
            files.extend(sorted(folder.glob("*.pth")))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in files:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)

    det_files = [
        p
        for p in unique
        if any(k in p.stem.lower() for k in ("yolo", "det", "marine_best", "best.pt"))
    ]
    cls_files = [
        p
        for p in unique
        if any(
            k in p.stem.lower()
            for k in (
                "mobilenet",
                "efficientnet",
                "densenet",
                "cls",
                "classifier",
                "resnet",
                "custom_cnn",
            )
        )
    ]
    return det_files or unique, cls_files or unique


@st.cache_resource(show_spinner="Loading detector on CPU...")
def cached_yolo(weights_str: str | None, force_reload: bool = False):
    return get_yolo_model(force_reload=force_reload, weights_path=weights_str or None)


def discover_samples(limit: int = 500) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    folders = [f for f in (DATA_DIR, FALLBACK_DATA_DIR) if f.exists()]
    samples: list[Path] = []
    seen: set[Path] = set()
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in exts:
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                samples.append(path)
                if len(samples) >= limit:
                    return samples
    return samples


def get_detection_label(det: dict[str, Any], label_map: dict[str, str]) -> str:
    raw = str(det.get("cls_species") or det.get("species") or "class_0")
    return map_label(raw, label_map)


def get_detection_score(det: dict[str, Any]) -> float:
    val = det.get("cls_confidence")
    if val is None:
        val = det.get("confidence", 0.0)
    return float(val)


def draw_annotations(
    image: Image.Image,
    detections: list[dict[str, Any]],
    label_map: dict[str, str],
    *,
    width: int = 3,
    show_labels: bool = True,
    show_conf: bool = True,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = get_detection_label(det, label_map)
        score = get_detection_score(det)
        draw.rectangle([x1, y1, x2, y2], outline=RED_BOX_COLOR, width=width)
        if show_labels:
            tag = f"{label} {score:.2f}" if show_conf else label
            bbox = draw.textbbox((x1, y1), tag, font=font)
            tw = (bbox[2] - bbox[0]) + 10
            th = (bbox[3] - bbox[1]) + 6
            ty1 = max(0, y1 - th - 3)
            draw.rectangle([x1, ty1, x1 + tw, ty1 + th], fill=RED_BOX_COLOR)
            draw.text((x1 + 5, ty1 + 3), tag, fill="#ffffff", font=font)
    return canvas


def build_detection_rows(detections: list[dict[str, Any]], label_map: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, det in enumerate(detections, start=1):
        box = det.get("box", [0, 0, 0, 0])
        raw_cls = str(det.get("cls_species") or det.get("species") or "class_0")
        rows.append(
            {
                "id": det.get("id", idx),
                "species": map_label(raw_cls, label_map),
                "raw_label": raw_cls,
                "score": round(get_detection_score(det), 4),
                "det_conf": round(float(det.get("confidence", 0.0)), 4),
                "box": [round(float(v), 1) for v in box],
            }
        )
    return rows


def to_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "species", "raw_label", "score", "det_conf", "x1", "y1", "x2", "y2"])
    for row in rows:
        box = row.get("box", [0, 0, 0, 0])
        writer.writerow(
            [
                row.get("id", ""),
                row.get("species", ""),
                row.get("raw_label", ""),
                row.get("score", ""),
                row.get("det_conf", ""),
                *box,
            ]
        )
    return buf.getvalue()


def build_zip(items: list[tuple[str, bytes]]) -> bytes:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in items:
            zf.writestr(name, data)
    return mem.getvalue()


def derive_classification_metrics() -> list[dict[str, Any]]:
    summary = load_json_report("cls_all_train_summary.json")
    if not isinstance(summary, dict):
        return []
    best = str(summary.get("best_overall", "")).lower()
    rows: list[dict[str, Any]] = []
    for key, val in summary.items():
        if key == "best_overall" or not isinstance(val, dict):
            continue
        rows.append(
            {
                "model": f"{key} (Best)" if key.lower() == best else key,
                "best_val_f1": val.get("best_val_f1", "-"),
                "best_val_loss": val.get("best_val_loss", "-"),
                "train_time_sec": val.get("train_time_sec", "-"),
                "epochs_run": val.get("epochs_run", "-"),
                "status": "derived_from_summary",
            }
        )
    return rows


label_map = load_label_map()
det_weights, cls_weights = list_weights()
det_map = {p.name: str(p) for p in det_weights}
cls_map = {p.name: str(p) for p in cls_weights}

with st.sidebar:
    st.markdown("## 🌊 OceanLens")
    st.caption("Marine Detection & Classification Studio")
    view = st.radio(
        "Workspace",
        ["Mission Control", "Detection Lab", "Species Classifier", "Batch & Exports"],
    )
    st.divider()
    show_labels = st.toggle("Show Labels", value=True)
    show_conf = st.toggle("Show Confidence", value=True, disabled=not show_labels)
    line_width = st.slider("Red Box Stroke", 1, 8, 3)
    if st.button("Reload Checkpoints", width="stretch"):
        st.cache_resource.clear()
        st.session_state["force_reload"] = True
        st.rerun()

force_reload = bool(st.session_state.pop("force_reload", False))

with st.expander("🎛️ Inference & Model Controls", expanded=True):
    c1, c2, c3, c4, c5 = st.columns([1.4, 1.4, 1, 1, 1])
    det_choice = c1.selectbox("Detector Weight", ["Auto"] + list(det_map.keys()), index=0)
    cls_choice = c2.selectbox("Classifier Weight", ["Auto"] + list(cls_map.keys()), index=0)
    conf = c3.slider("Confidence", 0.05, 0.95, 0.20, 0.05)
    iou = c4.slider("NMS IoU", 0.10, 0.90, 0.45, 0.05)
    imgsz = c5.select_slider("Input Size (px)", options=[320, 416, 512, 640], value=512)

    c6, c7, c8 = st.columns([1, 1, 2])
    max_det = c6.slider("Max Detections", 1, 60, 25)
    crop_pad = c7.slider("Crop Padding", 0.0, 0.35, 0.10, 0.02)
    yolo_arg = None if det_choice == "Auto" else det_map[det_choice]
    cls_arg = None if cls_choice == "Auto" else cls_map[cls_choice]

    try:
        det_resolved = resolve_yolo_weights(yolo_arg).name
    except Exception:
        det_resolved = "Unavailable"

    if HAS_CLASSIFIER:
        try:
            cls_resolved = resolve_classifier_weights(cls_arg).name
        except Exception:
            cls_resolved = "Unavailable"
    else:
        cls_resolved = "Unavailable"

    c8.caption(
        f"Detector: `{det_resolved}` · Classifier: `{cls_resolved}` · Annotations: `Red (#FF2A2A)`"
    )

if view == "Mission Control":
    st.markdown(
        f"""
        <div class="ol-hero">
            <div class="ol-pill">Bioluminescent Trench · Lab Telemetry</div>
            <h1>OceanLens · Marine Intelligence Studio</h1>
            <p>Taxonomy reference: {", ".join(MARINE_6_SPECIES)} · Mapped labels active: {len(label_map)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    samples = discover_samples(limit=500)
    has_data = DATA_DIR.exists() and any(DATA_DIR.rglob("*"))
    has_fallback = FALLBACK_DATA_DIR.exists() and any(FALLBACK_DATA_DIR.rglob("*"))
    if has_data and has_fallback:
        sample_src = "data/ + ocean-samples/"
    elif has_data:
        sample_src = "data/"
    else:
        sample_src = "ocean-samples/"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reference Taxa", len(MARINE_6_SPECIES), "6-species schema")
    m2.metric("Detector Weights", len(det_weights), det_resolved)
    m3.metric("Classifier Weights", len(cls_weights), cls_resolved)
    m4.metric("Dataset Frames", len(samples), sample_src)

    s1, s2, s3 = st.columns(3)
    s1.markdown(
        '<div class="ol-card"><strong>1. Localization (YOLO)</strong><span>Detects targets and renders crisp #FF2A2A bounding boxes across frames.</span></div>',
        unsafe_allow_html=True,
    )
    s2.markdown(
        '<div class="ol-card"><strong>2. Refinement (Classifier)</strong><span>Crops padded detections and maps class predictions through label_map.json.</span></div>',
        unsafe_allow_html=True,
    )
    s3.markdown(
        '<div class="ol-card"><strong>3. Audit & Export</strong><span>Exports PNG overlays, CSV tables, JSON payloads, and ZIP batch bundles.</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Telemetry & Evaluation Reports")
    t1, t2, t3 = st.tabs(
        ["yolo_metrics.json", "cls_all_train_summary.json", "classification_metrics.json"]
    )

    with t1:
        yolo_data = load_json_report("yolo_metrics.json")
        if isinstance(yolo_data, list) and yolo_data:
            st.dataframe(yolo_data, width="stretch", hide_index=True, height=260)
        else:
            st.info("No `yolo_metrics.json` found under `artifacts/reports/`.")

    with t2:
        cls_data = load_json_report("cls_all_train_summary.json")
        if isinstance(cls_data, dict) and cls_data:
            best = str(cls_data.get("best_overall", "")).lower()
            rows = []
            for key, val in cls_data.items():
                if key == "best_overall" or not isinstance(val, dict):
                    continue
                rows.append(
                    {
                        "Model": f"{key} ★" if key.lower() == best else key,
                        "Best Val F1": val.get("best_val_f1", "-"),
                        "Best Val Loss": val.get("best_val_loss", "-"),
                        "Train Time (s)": val.get("train_time_sec", "-"),
                        "Epochs": val.get("epochs_run", "-"),
                        "Checkpoint": Path(str(val.get("checkpoint", ""))).name,
                    }
                )
            st.dataframe(rows, width="stretch", hide_index=True, height=280)
        else:
            st.info("No `cls_all_train_summary.json` found under `artifacts/reports/`.")

    with t3:
        cm_data = load_json_report("classification_metrics.json")
        if isinstance(cm_data, list) and cm_data:
            st.dataframe(cm_data, width="stretch", hide_index=True, height=280)
        elif isinstance(cm_data, dict) and cm_data:
            st.dataframe([cm_data], width="stretch", hide_index=True, height=280)
        else:
            fallback = derive_classification_metrics()
            if fallback:
                st.caption("Showing derived summary metrics (standalone `classification_metrics.json` not yet written).")
                st.dataframe(fallback, width="stretch", hide_index=True, height=280)
            else:
                st.info("No `classification_metrics.json` found under `artifacts/reports/`.")

elif view == "Detection Lab":
    st.markdown(
        """
        <div class="ol-header">
            <h3>🎯 Detection Lab</h3>
            <p>Single-frame localization, classifier refinement, crop inspection, and structured exports.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_l, top_r = st.columns([1.2, 1.8])
    samples = discover_samples(limit=500)
    source = top_l.segmented_control(
        "Source",
        ["Upload", "Samples"],
        default="Samples" if samples else "Upload",
    )
    with top_r:
        f1, f2, f3 = st.columns(3)
        run_cls = f1.toggle("Refine w/ Classifier", value=HAS_CLASSIFIER, disabled=not HAS_CLASSIFIER)
        show_crops = f2.toggle("Crop Inspector", value=True)
        show_compare = f3.toggle("Side-by-Side", value=False)

    image: Image.Image | None = None
    source_name = "marine_frame"
    if source == "Upload":
        uploaded = st.file_uploader("Upload underwater photo", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            source_name = uploaded.name
    else:
        if samples:
            rel_paths = [str(p.relative_to(ROOT)) for p in samples]
            chosen = st.selectbox("Dataset frame", rel_paths)
            image = Image.open(ROOT / chosen).convert("RGB")
            source_name = Path(chosen).name
        else:
            st.info("No sample frames discovered under `data/` or `ocean-samples/`.")

    if image is not None:
        yolo_model = cached_yolo(yolo_arg, force_reload=force_reload)
        names_map = getattr(yolo_model, "names", {}) or {}
        if isinstance(names_map, dict) and len(names_map) <= 1:
            st.caption(
                f"Note: Active detector `{det_resolved}` is single-class ({names_map}). "
                "Species refinement depends on the classifier checkpoint and `label_map.json`."
            )

        if HAS_CLASSIFIER and force_reload:
            get_classifier_bundle(force_reload=True, weights_path=cls_arg)

        t0 = time.perf_counter()
        detections = predict_detections(
            image,
            conf=conf,
            imgsz=imgsz,
            max_det=max_det,
            iou=iou,
            weights_path=yolo_arg,
        )
        if detections and run_cls and HAS_CLASSIFIER:
            try:
                detections = classify_detections(
                    image,
                    detections,
                    top_k=1,
                    pad_ratio=crop_pad,
                    weights_path=cls_arg,
                )
            except Exception as exc:
                st.warning(f"Classifier refinement skipped: {exc}")
        latency_ms = (time.perf_counter() - t0) * 1000

        if not detections:
            st.warning(
                f"No targets above confidence `{conf:.2f}` on **{source_name}**. "
                "Lower confidence or switch sample frames."
            )
            st.image(image, caption=f"{source_name} (0 detections)", width="stretch")
            if HAS_CLASSIFIER:
                fallback_cls = predict_classification(image, top_k=6, weights_path=cls_arg)
                preds = fallback_cls.get("predictions", [])
                if preds:
                    for p in preds:
                        p["mapped_label"] = map_label(str(p.get("label", "")), label_map)
                    st.markdown("#### Whole-Frame Classifier Fallback")
                    st.dataframe(preds, width="stretch", hide_index=True)
        else:
            available_labels = sorted(
                {get_detection_label(d, label_map) for d in detections}
                | set(MARINE_6_SPECIES)
                | set(label_map.values())
            )
            default_labels = sorted({get_detection_label(d, label_map) for d in detections})
            selected_labels = st.multiselect(
                "Filter Species Labels",
                available_labels,
                default=default_labels,
            )
            filtered = [
                d for d in detections if get_detection_label(d, label_map) in selected_labels
            ]
            rows = build_detection_rows(filtered, label_map)
            mean_score = sum(r["score"] for r in rows) / len(rows) if rows else 0.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Targets", len(filtered), f"raw {len(detections)}")
            k2.metric("Mean Score", f"{mean_score:.2f}")
            k3.metric("Latency", f"{latency_ms:.0f} ms", f"{imgsz}px CPU")
            k4.metric("Unique Labels", len(default_labels))

            annotated = draw_annotations(
                image,
                filtered,
                label_map,
                width=line_width,
                show_labels=show_labels,
                show_conf=show_conf,
            )

            if show_compare:
                c_orig, c_ann = st.columns(2)
                c_orig.image(image, caption="Original Frame", width="stretch")
                c_ann.image(annotated, caption="Annotated Frame", width="stretch")
            else:
                left, right = st.columns([1.55, 1.0])
                left.image(annotated, caption=source_name, width="stretch")
                with right:
                    st.markdown("#### Detections Table")
                    st.dataframe(rows, width="stretch", hide_index=True, height=440)

            png_buf = io.BytesIO()
            annotated.save(png_buf, format="PNG")
            d1, d2, d3 = st.columns(3)
            d1.download_button(
                "Download PNG",
                png_buf.getvalue(),
                f"{Path(source_name).stem}_oceanlens.png",
                "image/png",
                width="stretch",
            )
            d2.download_button(
                "Download CSV",
                to_csv(rows),
                f"{Path(source_name).stem}_oceanlens.csv",
                "text/csv",
                width="stretch",
            )
            d3.download_button(
                "Download JSON",
                json.dumps(rows, indent=2),
                f"{Path(source_name).stem}_oceanlens.json",
                "application/json",
                width="stretch",
            )

            if show_crops and filtered:
                st.markdown("### Crop Inspector")
                crops = crop_detections(image, filtered, pad_ratio=crop_pad)
                cols = st.columns(min(4, len(crops)))
                for idx, (crop, det) in enumerate(zip(crops, filtered), start=1):
                    lbl = get_detection_label(det, label_map)
                    scr = get_detection_score(det)
                    cols[(idx - 1) % len(cols)].image(
                        crop,
                        caption=f"#{idx} · {lbl} ({scr:.2f})",
                        width="stretch",
                    )

elif view == "Species Classifier":
    st.markdown(
        """
        <div class="ol-header">
            <h3>🔬 Species Classifier</h3>
            <p>Direct Top-K inference on individual marine crops or full frames.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not HAS_CLASSIFIER:
        st.warning(CLASSIFIER_ERROR or "Classifier module unavailable.")
    else:
        col_u, col_k = st.columns([2.2, 1])
        uploaded = col_u.file_uploader("Upload specimen or crop", type=["jpg", "jpeg", "png", "webp"])
        top_k = col_k.slider("Top-K Predictions", 1, 7, 6)
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            result = predict_classification(img, top_k=top_k, weights_path=cls_arg)
            preds = result.get("predictions", [])
            for p in preds:
                p["mapped_label"] = map_label(str(p.get("label", "")), label_map)

            c1, c2 = st.columns([1, 1.35])
            c1.image(img, caption=uploaded.name, width="stretch")
            with c2:
                st.caption(f"Architecture: `{result.get('arch')}` · Checkpoint: `{result.get('weights')}`")
                st.dataframe(preds, width="stretch", hide_index=True, height=300)
                if preds:
                    st.bar_chart(
                        {f"{p['mapped_label']} ({p['label']})": p["confidence"] for p in preds},
                        height=200,
                    )

elif view == "Batch & Exports":
    st.markdown(
        """
        <div class="ol-header">
            <h3>📦 Batch & Exports</h3>
            <p>Run detection and optional classification across multiple frames, then export a ZIP archive.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    batch_refine = st.toggle("Refine batch crops with Classifier", value=HAS_CLASSIFIER, disabled=not HAS_CLASSIFIER)
    files = st.file_uploader(
        "Upload multiple underwater photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
    if files and st.button("Run Batch Pipeline", type="primary"):
        cached_yolo(yolo_arg, force_reload=force_reload)
        summary_rows: list[dict[str, Any]] = []
        zip_items: list[tuple[str, bytes]] = []
        progress = st.progress(0)
        grid = st.columns(3)

        for idx, file_obj in enumerate(files):
            img = Image.open(file_obj).convert("RGB")
            dets = predict_detections(
                img,
                conf=conf,
                imgsz=imgsz,
                max_det=max_det,
                iou=iou,
                weights_path=yolo_arg,
            )
            if dets and batch_refine and HAS_CLASSIFIER:
                try:
                    dets = classify_detections(
                        img,
                        dets,
                        top_k=1,
                        pad_ratio=crop_pad,
                        weights_path=cls_arg,
                    )
                except Exception:
                    pass

            annotated = draw_annotations(
                img,
                dets,
                label_map,
                width=line_width,
                show_labels=show_labels,
                show_conf=show_conf,
            )
            grid[idx % 3].image(
                annotated,
                caption=f"{file_obj.name} · {len(dets)} targets",
                width="stretch",
            )

            png_buf = io.BytesIO()
            annotated.save(png_buf, format="PNG")
            stem = Path(file_obj.name).stem
            rows = build_detection_rows(dets, label_map)
            zip_items.append((f"images/{stem}_oceanlens.png", png_buf.getvalue()))
            zip_items.append((f"json/{stem}.json", json.dumps(rows, indent=2).encode("utf-8")))
            zip_items.append((f"csv/{stem}.csv", to_csv(rows).encode("utf-8")))

            summary_rows.append(
                {
                    "file": file_obj.name,
                    "detections": len(rows),
                    "top_species": rows[0]["species"] if rows else "none",
                    "top_score": rows[0]["score"] if rows else 0.0,
                }
            )
            progress.progress((idx + 1) / len(files))

        st.dataframe(summary_rows, width="stretch", hide_index=True, height=340)
        zip_items.append(("summary.json", json.dumps(summary_rows, indent=2).encode("utf-8")))
        st.download_button(
            "Download Batch ZIP",
            build_zip(zip_items),
            "oceanlens_batch_export.zip",
            "application/zip",
            type="primary",
        )
