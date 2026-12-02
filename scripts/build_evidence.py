"""Generate public artifacts from the actual pipeline. Explicitly loads local models."""
import argparse
import contextlib
import hashlib
import io
import json
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yolo
from modules.clip_module import CLIPModule
from modules.detection import DetectionModule, Request, YoloBackend
from modules.reporting import frame_record
from modules.state import AppState
from modules.tracking import TrackingModule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "yolov8n.pt")
    parser.add_argument("--destination", type=Path, default=ROOT / "demo" / "assets")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Provide trusted local YOLOv8n weights with --weights")
    image_path = ROOT / "demo" / "assets" / "chelsea.png"
    pixels = cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        parser.error("The CC0 sample image is missing")
    args.destination.mkdir(parents=True, exist_ok=True)
    backend = YoloBackend(args.weights, "cpu")
    classifier = CLIPModule("cpu")
    detector = DetectionModule(backend, classifier, 0.4)
    state = AppState("cpu", pixels.shape[1], pixels.shape[0])
    tracking = state.tracking = TrackingModule(pixels.shape[1], pixels.shape[0])
    packet = detector.process(Request(1, 0, pixels.copy(), None, 0.25, True))
    state.object_memory = packet.labels
    tracking.update(packet.detections, state)
    result = frame_record(packet, tracking)
    if not result["detections"]:
        raise RuntimeError("The sample produced no model detections; inspect rather than fabricate evidence")
    evidence = {"schema_version": 1, "mode": "recorded-model", "device": "cpu",
        "image": "chelsea.png", "image_size": [pixels.shape[1], pixels.shape[0]],
        "source": {"author": "Stefan van der Walt", "license": "CC0-1.0",
            "url": "https://scikit-image.org/docs/0.24.x/api/skimage.data.html#skimage.data.chelsea",
            "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()},
        "models": {"detector": "YOLOv8n", "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
            "classifier": "OpenAI CLIP ViT-B/16", "prompts": len(classifier.labels), "clip_threshold": 0.4},
        "environment": {"python": platform.python_version(), **{p: version(p) for p in
            ("torch", "torchvision", "ultralytics", "opencv-python", "numpy", "clip")}},
        "score_note": "CLIP scores are relative to the 80 COCO prompts, not calibrated probabilities.",
        "result": result}
    (args.destination / "model-result.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
        summary = yolo.run(yolo.parser().parse_args(["--demo", "--headless", "--events", str(Path(directory) / "frames.jsonl")]))
        frames = [json.loads(line) for line in (Path(directory) / "frames.jsonl").read_text().splitlines()]
    replay = {"schema_version": 1, "mode": "synthetic", "summary": summary, "frames": frames}
    (args.destination / "tracking-result.json").write_text(json.dumps(replay, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"detected": len(result["detections"]), "synthetic_frames": len(frames), "crossings": summary["crossings"]}))


if __name__ == "__main__":
    main()
