import { visibleDetections, frameAt } from "./evidence.mjs";
const $ = (selector) => document.querySelector(selector),
  ctx = $("#viewer").getContext("2d");
let model,
  replay,
  photo,
  mode = "model",
  timer = null,
  index = 1;
function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("#play").textContent = "Воспроизвести";
}
function resize(w, h) {
  $("#viewer").width = w;
  $("#viewer").height = h;
}
function box(bbox, label, source) {
  const [x1, y1, x2, y2] = bbox;
  ctx.strokeStyle = "#65edbe";
  ctx.lineWidth = 2;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  const text = label + " · " + source;
  ctx.font = "13px system-ui";
  const width = ctx.measureText(text).width + 14,
    top = Math.max(0, y1 - 25);
  ctx.fillStyle = "#10251fea";
  ctx.fillRect(Math.max(0, x1), top, width, 24);
  ctx.fillStyle = "#9ff4d5";
  ctx.fillText(text, x1 + 7, top + 17);
}
function detailRow(parts) {
  const row = node("div", undefined, "detection-row");
  for (const [title, value, picked] of parts) {
    const col = node("div");
    col.append(node("small", title), node("b", value, picked ? "picked" : ""));
    row.append(col);
  }
  $("#details").append(row);
}
function render() {
  $("#details").replaceChildren();
  if (mode === "model") {
    resize(...model.image_size);
    ctx.drawImage(photo, 0, 0);
    const shown = visibleDetections(
      model.result.detections,
      Number($("#confidence").value),
      $("#clip").checked,
      model.models.clip_threshold,
    );
    for (const d of shown) {
      if ($("#boxes").checked)
        box(
          d.bbox,
          d.displayLabel,
          `${d.displaySource} ${d.displayScore.toFixed(3)}`,
        );
      detailRow([
        [
          "YOLO label / confidence",
          `${d.detector_label} · ${d.detector_score.toFixed(3)}`,
        ],
        [
          "CLIP label / score",
          d.clip_score === null
            ? "Не применялся"
            : `${d.clip_label} · ${d.clip_score.toFixed(3)}`,
        ],
        ["Показанная метка", `${d.displayLabel} · ${d.displaySource}`, true],
      ]);
    }
    if (!shown.length)
      $("#details").append(
        node("p", "На этом пороге записанные детекции скрыты.", "empty"),
      );
    $("#stat-one").textContent = shown.length;
    $("#stat-two").textContent = $("#clip").checked ? "YOLO + CLIP" : "YOLO";
    $("#stat-three").textContent = "CC0 · фото";
    $("#canvas-caption").textContent =
      `Записанный CPU-прогон · ${model.result.inference_ms.toFixed(0)} мс (один кадр)`;
  } else {
    const frame = frameAt(replay, index);
    resize(...replay.summary.frame_size);
    ctx.fillStyle = "#1b2531";
    ctx.fillRect(0, 0, 800, 480);
    for (const d of frame.detections) {
      const [x1, y1, x2, y2] = d.bbox;
      ctx.fillStyle = "rgb(90,200,50)";
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    }
    ctx.fillStyle = "#7a91ac";
    ctx.font = "15px system-ui";
    ctx.fillText("SYNTHETIC TRACKING REPLAY", 24, 35);
    if ($("#boxes").checked) {
      ctx.strokeStyle = "#f5c96b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, 240);
      ctx.lineTo(800, 240);
      ctx.stroke();
      for (const d of frame.detections)
        box(d.bbox, `ID ${d.track_id}`, "synthetic");
    }
    if ($("#trails").checked) {
      ctx.strokeStyle = "#68b7ef";
      ctx.lineWidth = 2;
      ctx.beginPath();
      replay.frames.slice(Math.max(0, index - 40), index).forEach((f, i) => {
        const b = f.detections[0]?.bbox;
        if (!b) return;
        const x = (b[0] + b[2]) / 2,
          y = (b[1] + b[3]) / 2;
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.stroke();
    }
    $("#stat-one").textContent = index;
    $("#stat-two").textContent = Object.values(frame.counts).reduce(
      (a, b) => a + b,
      0,
    );
    $("#stat-three").textContent = "ID 1";
    $("#canvas-caption").textContent =
      "Воспроизведение фактического JSONL · без нейросетей";
    $("#frame").value = index;
    $("#frame-value").textContent = `${index} / ${replay.frames.length}`;
    detailRow([
      ["Объект", frame.detections[0]?.detector_label || "Нет"],
      ["Источник бокса", "Цветовой детектор"],
      [
        "Показано пересечений",
        String(Object.values(frame.counts).reduce((a, b) => a + b, 0)),
        true,
      ],
    ]);
    for (const f of replay.frames.filter((f) => f.crossings.length)) {
      const button = node(
        "button",
        `Кадр ${f.frame_index}: пересечение ${f.crossings[0].direction}`,
        "event-button",
      );
      button.addEventListener("click", () => {
        stop();
        index = f.frame_index;
        render();
      });
      $("#details").append(button);
    }
  }
}
function choose(next) {
  stop();
  mode = next;
  document
    .querySelectorAll(".photo-only")
    .forEach((n) => (n.hidden = mode !== "model"));
  document
    .querySelectorAll(".replay-only")
    .forEach((n) => (n.hidden = mode === "model"));
  $("#scene-model").classList.toggle("selected", mode === "model");
  $("#scene-model").setAttribute("aria-pressed", String(mode === "model"));
  $("#scene-tracking").classList.toggle("selected", mode !== "model");
  $("#scene-tracking").setAttribute("aria-pressed", String(mode !== "model"));
  $("#scene-type").textContent =
    mode === "model"
      ? "RECORDED MODEL INFERENCE"
      : "RECORDED SYNTHETIC PIPELINE";
  $("#scene-title").textContent =
    mode === "model"
      ? "YOLOv8n + CLIP ViT-B/16"
      : "Траектория и пересечение линии";
  $("#scene-description").textContent =
    mode === "model"
      ? "Две отдельные оценки для одной детекции."
      : "90 кадров · линия y = 240 · ID считается один раз за непрерывный трек.";
  $("#mode-badge").textContent =
    mode === "model" ? "Реальные модели" : "Синтетика";
  $("#download").href =
    mode === "model"
      ? "./assets/model-result.json"
      : "./assets/tracking-result.json";
  $("#stat-one-title").textContent =
    mode === "model" ? "Детекций на экране" : "Кадр";
  $("#stat-two-title").textContent =
    mode === "model" ? "Модели" : "Пересечений";
  $("#stat-three-title").textContent = mode === "model" ? "Источник" : "Трек";
  $("#details-title").textContent =
    mode === "model" ? "Детекции и происхождение меток" : "Журнал трекинга";
  $("#score-note").textContent =
    mode === "model"
      ? "YOLO confidence и CLIP score имеют разный смысл. CLIP score относителен к 80 текстовым подсказкам и не является калиброванной вероятностью."
      : "Боксы и события взяты из Python-пайплайна. Кадры восстановлены для просмотра. Кнопка события переводит к записанному моменту пересечения.";
  render();
}
async function start() {
  const responses = await Promise.all([
    fetch("./assets/model-result.json"),
    fetch("./assets/tracking-result.json"),
  ]);
  if (responses.some((r) => !r.ok))
    throw Error("Не удалось загрузить файлы результатов");
  [model, replay] = await Promise.all(responses.map((r) => r.json()));
  photo = new Image();
  photo.src = "./assets/" + model.image;
  await photo.decode();
  $("#frame").max = replay.frames.length;
  $("#scene-model").addEventListener("click", () => choose("model"));
  $("#scene-tracking").addEventListener("click", () => choose("tracking"));
  for (const id of ["boxes", "clip", "trails"])
    $("#" + id).addEventListener("change", render);
  $("#confidence").addEventListener("input", () => {
    $("#confidence-value").textContent = Number($("#confidence").value).toFixed(
      2,
    );
    render();
  });
  $("#frame").addEventListener("input", () => {
    stop();
    index = Number($("#frame").value);
    render();
  });
  $("#restart").addEventListener("click", () => {
    stop();
    index = 1;
    render();
  });
  $("#play").addEventListener("click", () => {
    if (timer) {
      stop();
      return;
    }
    if (index === replay.frames.length) index = 1;
    $("#play").textContent = "Пауза";
    timer = setInterval(() => {
      index++;
      if (index >= replay.frames.length) {
        index = replay.frames.length;
        stop();
      }
      render();
    }, 1000 / replay.summary.source_fps);
  });
  choose("model");
}
start().catch((error) => {
  $("#status").textContent = "Ошибка загрузки: " + error.message;
});
