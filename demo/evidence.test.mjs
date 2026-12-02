import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { visibleDetections, frameAt } from "./evidence.mjs";
const model = JSON.parse(
  fs.readFileSync(new URL("./assets/model-result.json", import.meta.url)),
);
const replay = JSON.parse(
  fs.readFileSync(new URL("./assets/tracking-result.json", import.meta.url)),
);
test("recorded model scores retain their separate meanings", () => {
  const detections = model.result.detections;
  assert(detections.length > 0);
  for (const d of detections) {
    assert(d.detector_score >= 0 && d.detector_score <= 1);
    assert(d.clip_score >= 0 && d.clip_score <= 1);
  }
  const yolo = visibleDetections(detections, 0.25, false),
    clip = visibleDetections(detections, 0.25, true);
  assert.equal(yolo[0].displayScore, detections[0].detector_score);
  assert.equal(
    clip[0].displaySource,
    detections[0].clip_score > 0.4 ? "CLIP" : "YOLO",
  );
  assert.equal(yolo[0].displaySource, "YOLO");
});
test("display threshold always filters the original detector score", () => {
  const detection = {
    ...model.result.detections[0],
    detector_score: 0.5,
    clip_score: 0.95,
  };
  assert.deepEqual(visibleDetections([detection], 0.8, true), []);
  assert.equal(visibleDetections([detection], 0.4, true).length, 1);
});
test("replay counts and event timing come from actual pipeline records", () => {
  assert.equal(replay.frames.length, 90);
  assert.equal(frameAt(replay, 1).frame_index, 1);
  assert.equal(Object.values(frameAt(replay, 1).counts).length, 0);
  assert.deepEqual(frameAt(replay, 90).counts, { "synthetic-box": 1 });
  const events = replay.frames.filter((f) => f.crossings.length);
  assert.equal(events.length, 1);
  assert.equal(events[0].crossings[0].direction, "down");
  assert.deepEqual(
    frameAt(replay, events[0].frame_index).crossings,
    events[0].crossings,
  );
  assert.deepEqual(frameAt(replay, 90).counts, frameAt(replay, 999).counts);
});
