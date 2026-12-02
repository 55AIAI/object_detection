"""Portable per-frame evidence; image pixels and local paths are not serialized."""


def frame_record(packet, tracking, detector_kind="yolo"):
    detections = []
    for x1, y1, x2, y2, tid, label, score in packet.detections:
        evidence = packet.evidence.get(tid, {})
        selected_label, selected_score = packet.labels.get(tid, (label, score))
        source = evidence.get("label_source", "detector")
        detections.append({
            "bbox": [x1, y1, x2, y2], "track_id": tid,
            "detector_label": label, "detector_score": score,
            "clip_label": evidence.get("clip_label"), "clip_score": evidence.get("clip_score"),
            "clip_age_inferences": evidence.get("clip_age_inferences"),
            "label_source": detector_kind if source == "detector" else source,
            "selected_label": selected_label, "selected_score": selected_score,
        })
    return {"frame_index": packet.sequence, "generation": packet.generation,
            "inference_ms": round(packet.inference_ms, 3), "detections": detections,
            "crossings": list(tracking.events), "counts": dict(tracking.line_counts)}
