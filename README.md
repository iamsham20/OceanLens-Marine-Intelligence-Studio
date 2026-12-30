# 🌊 OceanLens · Marine Intelligence Studio

[![Python](https://img.shields.io/badge/Python-3.10%2B-0284c7?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/Detector-YOLOv8n-0ea5e9?style=flat-square)](https://docs.ultralytics.com/)
[![PyTorch](https://img.shields.io/badge/Classifier-MobileNetV2-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

**OceanLens** is a production-ready, two-stage underwater computer vision studio built for **target localization**, **species refinement**, **model telemetry inspection**, and **batch report generation** — designed with a high-contrast **Bioluminescent Trench** interface and `#FF2A2A` bounding-box annotations.

---

## 🏗️ System Architecture

OceanLens decouples **where** a marine target is located from **what** species it belongs to, keeping localization fast while allowing flexible taxonomy updates without retraining the detector:

```text
Underwater Frame
       │
       ▼
Stage 1: YOLOv8n (marine_best.pt, nc: 1)  ──►  #FF2A2A Bounding Boxes
       │
       ▼
Padded Crop Extraction (configurable ratio)
       │
       ▼
Stage 2: MobileNetV2 (best_mobilenet_v2.pt) ──► label_map.json Translation
       │
       ▼
Interactive Tables · Crop Inspector · PNG / CSV / JSON / Batch ZIP Exports
