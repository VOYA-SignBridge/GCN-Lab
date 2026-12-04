"use strict";

const FRAME_COUNT = 60;
const FRAME_INTERVAL_MS = 33;
const PREDICT_INTERVAL_MS = 300;
const NO_HAND_RESET_FRAMES = 8;
const HAND_CHAINS = [
  [0, 1, 2, 3, 4],
  [0, 5, 6, 7, 8],
  [0, 9, 10, 11, 12],
  [0, 13, 14, 15, 16],
  [0, 17, 18, 19, 20],
];

const el = (id) => document.getElementById(id);
const video = el("camera");
const canvas = el("skeleton");
const context = canvas.getContext("2d");
const runSelect = el("runSelect");
const modelSelect = el("modelSelect");
const cameraButton = el("cameraButton");

let models = [];
let runs = [];
let hands = null;
let stream = null;
let running = false;
let sending = false;
let predicting = false;
let rafId = 0;
let generation = 0;
let lastFrameAt = 0;
let lastPredictAt = 0;
let noHandStreak = 0;
let frames = [];
let anchors = {};

function showError(message) {
  const box = el("errorMessage");
  box.textContent = message;
  box.hidden = false;
}

function clearError() {
  const box = el("errorMessage");
  box.textContent = "";
  box.hidden = true;
}

function setStatus(message, live = false) {
  el("statusText").textContent = message;
  el("statusDot").classList.toggle("live", live);
  el("cameraPill").textContent = live ? "Đang nhận diện" : "Chưa bật";
  el("cameraPill").classList.toggle("live", live);
}

function clearPrediction() {
  el("resultLabel").textContent = "—";
  el("resultConfidence").textContent = "—";
  el("confidenceFill").style.width = "0%";
  el("predictionOverlay").hidden = true;
  el("topPredictions").innerHTML = '<p class="empty-copy">Đưa tay vào camera để xem kết quả.</p>';
}

function resetWindow() {
  frames = [];
  anchors = {};
  noHandStreak = 0;
  lastPredictAt = 0;
  el("frameCount").textContent = "0 / 60";
  el("frameFill").style.width = "0%";
  clearPrediction();
}

function updateProgress() {
  el("frameCount").textContent = `${frames.length} / ${FRAME_COUNT}`;
  el("frameFill").style.width = `${(frames.length / FRAME_COUNT) * 100}%`;
}

function setModelMeta() {
  const model = models.find((item) => item.id === modelSelect.value);
  if (!model) return;
  const score = model.test_accuracy == null ? "" : ` · Test accuracy ${(model.test_accuracy * 100).toFixed(1)}%`;
  const valCoverage = model.val_classes_with_support == null ? "" : ` · val ${model.val_classes_with_support}/${model.classes} nhãn`;
  const testCoverage = model.test_classes_with_support == null ? "" : ` · test ${model.test_classes_with_support}/${model.classes} nhãn`;
  el("modelMeta").textContent = `Checkpoint epoch ${model.best_epoch} · ${model.classes} nhãn${score}${valCoverage}${testCoverage}`;
  const split = model.split_mode === "signer-disjoint" ? "Signer tách riêng" : "Split VOYA cũ";
  const coords = model.feature_mode === "xy" ? "x,y" : "x,y,z";
  el("datasetScope").textContent = `${split} · ${coords}`;
}

function selectRun(runId) {
  const available = models.filter((model) => model.run_id === runId);
  modelSelect.replaceChildren(...available.map((model) => new Option(model.title, model.id)));
  modelSelect.disabled = available.length === 0;
  generation++;
  resetWindow();
  setModelMeta();
  if (running) setStatus("Đã đổi phiên bản, đang thu lại 60 frame", true);
}

async function loadModels() {
  try {
    const response = await fetch("/api/models");
    if (!response.ok) throw new Error(`Không tải được danh sách model (${response.status}).`);
    const data = await response.json();
    models = data.models;
    runs = data.runs;
    runSelect.replaceChildren(...runs.map((run) => new Option(run.title, run.id)));
    runSelect.value = data.default_run;
    runSelect.disabled = false;
    selectRun(runSelect.value);
    cameraButton.disabled = false;
    el("deviceName").textContent = data.device.toUpperCase();
    setModelMeta();
  } catch (error) {
    runSelect.replaceChildren(new Option("Không có lượt huấn luyện", ""));
    modelSelect.replaceChildren(new Option("Không có checkpoint", ""));
    showError(error.message || String(error));
  }
}

const wrist = (hand) => ({ x: hand?.[0]?.x ?? 0.5, y: hand?.[0]?.y ?? 0.5 });
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// Same person-perspective slot convention as VOYA's realtimeFlatten.ts:
// swap MediaPipe's raw handedness, then preserve recent wrist identity.
function assignHands(results) {
  const now = Date.now();
  const landmarks = results.multiHandLandmarks || [];
  const handedness = results.multiHandedness || [];
  const detections = landmarks.map((points, index) => {
    const rawLabel = handedness[index]?.label;
    return {
      points,
      label: rawLabel === "Left" ? "right" : rawLabel === "Right" ? "left" : null,
      score: handedness[index]?.score ?? 0,
    };
  }).filter((detection) => detection.points?.length === 21);
  if (!detections.length) return {};

  const leftAnchor = anchors.left && now - anchors.left.t <= 400 ? anchors.left : null;
  const rightAnchor = anchors.right && now - anchors.right.t <= 400 ? anchors.right : null;
  let assigned = {};
  if (detections.length === 1) {
    const only = detections[0];
    const point = wrist(only.points);
    if (leftAnchor && !rightAnchor && distance(point, leftAnchor) <= 0.55) assigned.left = only.points;
    else if (rightAnchor && !leftAnchor && distance(point, rightAnchor) <= 0.55) assigned.right = only.points;
    else {
      const toLeft = leftAnchor ? distance(point, leftAnchor) : Infinity;
      const toRight = rightAnchor ? distance(point, rightAnchor) : Infinity;
      if (Math.min(toLeft, toRight) <= 0.28 && Math.abs(toLeft - toRight) > 0.06) {
        assigned[toLeft < toRight ? "left" : "right"] = only.points;
      } else if (only.label) assigned[only.label] = only.points;
    }
  } else {
    const sorted = detections.sort((a, b) => b.score - a.score).slice(0, 2);
    const [first, second] = sorted;
    if (leftAnchor && rightAnchor) {
      const keep = distance(wrist(first.points), leftAnchor) + distance(wrist(second.points), rightAnchor);
      const swap = distance(wrist(first.points), rightAnchor) + distance(wrist(second.points), leftAnchor);
      if (Math.abs(keep - swap) > 0.06) {
        assigned = keep < swap
          ? { left: first.points, right: second.points }
          : { left: second.points, right: first.points };
      }
    }
    if (!assigned.left && !assigned.right) {
      if (first.label === "right") assigned = { left: second.points, right: first.points };
      else if (first.label === "left") assigned = { left: first.points, right: second.points };
      else assigned = wrist(first.points).x <= wrist(second.points).x
        ? { left: first.points, right: second.points }
        : { left: second.points, right: first.points };
    }
  }
  for (const side of ["left", "right"]) {
    if (assigned[side]) anchors[side] = { ...wrist(assigned[side]), t: now };
  }
  return assigned;
}

function encodeFrame(assigned) {
  const vector = new Float32Array(126);
  for (const [side, offset] of [["left", 0], ["right", 63]]) {
    const points = assigned[side];
    if (!points) continue;
    for (let index = 0; index < 21; index++) {
      const point = points[index];
      const base = offset + index * 3;
      vector[base] = Number.isFinite(point.x) ? point.x : 0;
      vector[base + 1] = Number.isFinite(point.y) ? point.y : 0;
      vector[base + 2] = Number.isFinite(point.z) ? point.z : 0;
    }
  }
  return Array.from(vector);
}

function drawHand(points, color) {
  if (!points) return;
  context.strokeStyle = color;
  context.lineWidth = Math.max(2, canvas.width / 220);
  context.lineCap = "round";
  for (const chain of HAND_CHAINS) {
    context.beginPath();
    chain.forEach((index, position) => {
      const point = points[index];
      const x = point.x * canvas.width;
      const y = point.y * canvas.height;
      if (position === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
  }
  for (const point of points) {
    context.beginPath();
    context.arc(point.x * canvas.width, point.y * canvas.height, Math.max(3, canvas.width / 150), 0, Math.PI * 2);
    context.fillStyle = "#e9fff9";
    context.fill();
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.stroke();
  }
}

function showPrediction(data) {
  const confidence = Math.max(0, Math.min(1, data.confidence));
  const percent = `${(confidence * 100).toFixed(1)}%`;
  el("resultLabel").textContent = data.label;
  el("resultConfidence").textContent = percent;
  el("confidenceFill").style.width = percent;
  el("overlayLabel").textContent = data.label;
  el("overlayConfidence").textContent = percent;
  el("predictionOverlay").hidden = false;
  const container = el("topPredictions");
  container.replaceChildren(...data.top.map((item, index) => {
    const row = document.createElement("div");
    row.className = "prediction-row";
    const rank = document.createElement("span");
    rank.className = "prediction-rank";
    rank.textContent = String(index + 1).padStart(2, "0");
    const name = document.createElement("span");
    name.className = "prediction-name";
    name.textContent = item.label;
    const value = document.createElement("span");
    value.className = "prediction-value";
    value.textContent = `${(item.confidence * 100).toFixed(1)}%`;
    row.append(rank, name, value);
    return row;
  }));
}

async function requestPrediction() {
  if (predicting || frames.length < FRAME_COUNT || !running) return;
  predicting = true;
  const selectedModel = modelSelect.value;
  const requestGeneration = generation;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: selectedModel, frames: frames.slice() }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || `Suy luận thất bại (${response.status}).`);
    if (running && requestGeneration === generation && selectedModel === modelSelect.value) {
      showPrediction(data);
      setStatus("Đang nhận diện trực tiếp", true);
      clearError();
    }
  } catch (error) {
    if (running && requestGeneration === generation) showError(error.message || String(error));
  } finally {
    predicting = false;
  }
}

function onResults(results) {
  if (!running) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  const assigned = assignHands(results);
  drawHand(assigned.left, "#55e2ca");
  drawHand(assigned.right, "#8db5ff");
  const hasHand = Boolean(assigned.left || assigned.right);
  if (!hasHand) {
    noHandStreak++;
    if (noHandStreak >= NO_HAND_RESET_FRAMES) {
      resetWindow();
      setStatus("Không thấy tay trong khung hình", true);
      return;
    }
  } else noHandStreak = 0;
  frames.push(encodeFrame(assigned));
  if (frames.length > FRAME_COUNT) frames.shift();
  updateProgress();
  if (frames.length < FRAME_COUNT) setStatus(`Đang thu dữ liệu: ${frames.length}/60 frame`, true);
  const now = performance.now();
  if (frames.length === FRAME_COUNT && now - lastPredictAt >= PREDICT_INTERVAL_MS) {
    lastPredictAt = now;
    void requestPrediction();
  }
}

async function cameraLoop(timestamp) {
  if (!running) return;
  rafId = requestAnimationFrame(cameraLoop);
  if (sending || timestamp - lastFrameAt < FRAME_INTERVAL_MS || video.readyState < 2) return;
  lastFrameAt = timestamp;
  sending = true;
  try {
    await hands.send({ image: video });
  } catch (error) {
    showError(`MediaPipe không xử lý được camera: ${error.message || error}`);
    await stopCamera();
  } finally {
    sending = false;
  }
}

async function startCamera() {
  clearError();
  if (typeof window.Hands !== "function") {
    showError("Không tải được MediaPipe Hands. Kiểm tra gói @mediapipe/hands của VOYA.");
    return;
  }
  cameraButton.disabled = true;
  setStatus("Đang yêu cầu quyền camera...");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    video.parentElement.style.aspectRatio = `${canvas.width} / ${canvas.height}`;
    setStatus("Đang khởi tạo MediaPipe...");
    hands = new window.Hands({ locateFile: (file) => `/vendor/${file}` });
    hands.setOptions({ maxNumHands: 2, modelComplexity: 1, refineLandmarks: true,
      minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
    hands.onResults(onResults);
    running = true;
    generation++;
    resetWindow();
    el("cameraPlaceholder").hidden = true;
    cameraButton.textContent = "Tắt camera";
    setStatus("Đang tìm bàn tay...", true);
    rafId = requestAnimationFrame(cameraLoop);
  } catch (error) {
    showError(`Không bật được camera: ${error.message || error}. Hãy cho phép camera trong trình duyệt.`);
    await stopCamera();
  } finally {
    cameraButton.disabled = false;
  }
}

async function stopCamera() {
  running = false;
  generation++;
  cancelAnimationFrame(rafId);
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  video.parentElement.style.aspectRatio = "";
  if (hands) {
    try { await hands.close(); } catch { /* send may still be ending */ }
  }
  hands = null;
  context.clearRect(0, 0, canvas.width, canvas.height);
  el("cameraPlaceholder").hidden = false;
  cameraButton.textContent = "Bật camera";
  resetWindow();
  setStatus("Sẵn sàng bật camera");
}

runSelect.addEventListener("change", () => selectRun(runSelect.value));
modelSelect.addEventListener("change", () => {
  generation++;
  resetWindow();
  setModelMeta();
  if (running) setStatus("Đã đổi mô hình, đang thu lại 60 frame", true);
});
cameraButton.addEventListener("click", () => {
  if (running) void stopCamera();
  else void startCamera();
});
window.addEventListener("pagehide", () => { if (running) void stopCamera(); });
cameraButton.disabled = true;
if (typeof window.Hands !== "function") {
  showError("MediaPipe Hands chưa tải được từ gói VOYA. Kiểm tra đường dẫn /vendor/hands.js.");
}
void loadModels();
