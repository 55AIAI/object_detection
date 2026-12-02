# Changelog

## 1.0.0 — 2026-12-02

- Published an interactive, responsive viewer with explicit recorded-model and
  synthetic-replay modes, original JSON downloads and score-source controls.
- Generated real YOLOv8n + CLIP ViT-B/16 evidence on a credited CC0 image, retaining
  source hashes, model identity, resolved versions and separate confidence values.
- Added per-frame JSONL detections, crossing events and cumulative counts; preserved
  low-confidence CLIP evidence and rejected invalid classifier scores.
- Added CLI ROI/line configuration and a versioned summary with run settings,
  processing policy and timings. Desktop labels identify the score source.
- Added seven Python regressions, three viewer tests, Chrome interaction/mobile QA,
  and GitHub Pages deployment gated on the existing real-model and regression CI.
- Added reproduction commands, portfolio walkthrough and evidence limitations.
