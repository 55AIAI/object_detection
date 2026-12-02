export function visibleDetections(
  detections,
  threshold,
  useClip,
  clipThreshold = 0.4,
) {
  return detections
    .filter((d) => d.detector_score >= threshold)
    .map((d) => {
      const accepted =
        useClip &&
        typeof d.clip_score === "number" &&
        Number.isFinite(d.clip_score) &&
        d.clip_score > clipThreshold;
      return {
        ...d,
        displayLabel: accepted ? d.clip_label : d.detector_label,
        displayScore: accepted ? d.clip_score : d.detector_score,
        displaySource: accepted ? "CLIP" : "YOLO",
      };
    });
}
export function frameAt(replay, index) {
  if (!replay.frames.length) throw Error("No replay frames");
  return replay.frames[
    Math.max(0, Math.min(replay.frames.length - 1, Math.round(index) - 1))
  ];
}
