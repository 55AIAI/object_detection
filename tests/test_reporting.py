import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from modules.detection import DetectionModule
from modules.reporting import frame_record
from modules.state import AppState
from modules.tracking import TrackingModule
from tests.test_pipeline import BOX, backend, request
import yolo


class EvidenceTests(unittest.TestCase):
    def test_clip_below_threshold_preserves_both_scores_and_cache_age(self):
        detector = DetectionModule(backend([BOX]), Mock(classify_batch=Mock(return_value=[("truck", .1)])))
        first = detector.process(request(enabled=True))
        second = detector.process(request(2, enabled=True))
        self.assertEqual(first.labels[1], ("car", .77))
        self.assertEqual(first.evidence[1]["clip_score"], .1)
        self.assertEqual(second.evidence[1]["clip_age_inferences"], 1)
        self.assertEqual(second.evidence[1]["label_source"], "detector")
        self.assertGreaterEqual(second.inference_ms, 0)

    def test_clip_evidence_never_overwrites_detector_confidence(self):
        packet = DetectionModule(backend([BOX]), Mock(classify_batch=Mock(return_value=[("truck", .9)]))).process(request(enabled=True))
        tracking = TrackingModule(800, 480)
        record = frame_record(packet, tracking)
        detection = record["detections"][0]
        self.assertEqual(detection["label_source"], "clip")
        self.assertEqual(detection["detector_score"], .77)
        self.assertEqual(detection["selected_score"], .9)
        json.dumps(record, allow_nan=False)

    def test_invalid_clip_batch_falls_back_without_nonfinite_scores(self):
        for score in (float("nan"), float("inf"), 1.5, -.1):
            detector = DetectionModule(backend([BOX]), Mock(classify_batch=Mock(return_value=[("truck", score)])))
            with self.subTest(score=score), self.assertLogs("modules.detection", "WARNING"):
                packet = detector.process(request(enabled=True))
            self.assertEqual(packet.labels[1], ("car", .77))
            self.assertIsNone(packet.evidence[1]["clip_score"])

    def test_jsonl_frames_and_crossing_events_match_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = yolo.parser().parse_args(["--demo", "--headless", "--events", str(root / "events.jsonl"), "--report", str(root / "summary.json")])
            with contextlib.redirect_stdout(io.StringIO()):
                result = yolo.run(args)
            frames = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            self.assertEqual(len(frames), result["processed_frames"])
            self.assertEqual([frame["frame_index"] for frame in frames], list(range(1, 91)))
            events = [event for frame in frames for event in frame["crossings"]]
            self.assertEqual(events, [{"track_id": 1, "label": "synthetic-box", "direction": "down"}])
            self.assertEqual(frames[-1]["counts"], result["crossings"])
            self.assertEqual(frames[0]["detections"][0]["label_source"], "synthetic")
            with self.assertRaisesRegex(ValueError, "already exists"):
                yolo.run(args)

    def test_roi_and_line_control_headless_processing(self):
        args = yolo.parser().parse_args(["--demo", "--headless", "--roi", "0", "0", "100", "480", "--line", "v", ".25"])
        with contextlib.redirect_stdout(io.StringIO()):
            result = yolo.run(args)
        self.assertEqual(result["roi"], [0, 0, 100, 480])
        self.assertEqual(result["line"], ["v", 200])
        self.assertEqual(result["crossings"], {})

    def test_colliding_paths_and_invalid_lines_fail_before_capture(self):
        cases = [["--line", "h", "nan"], ["--line", "z", ".5"],
                 ["--demo", "--headless", "--events", "same.json", "--report", "same.json"]]
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                yolo.run(yolo.parser().parse_args(options))

    def test_events_reset_between_frames(self):
        tracking, state = TrackingModule(800, 480), AppState("cpu", 800, 480)
        for y in (220, 250):
            tracking.update([(10, y-10, 30, y+10, 1, "car", .8)], state)
        self.assertEqual(tracking.events[0]["direction"], "down")
        tracking.update([], state)
        self.assertEqual(tracking.events, [])
        tracking.reset()
        self.assertEqual(tracking.events, [])


if __name__ == "__main__":
    unittest.main()
