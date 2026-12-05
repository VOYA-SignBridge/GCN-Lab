"use strict";

const FRAME_COUNT = 60;
const FRAME_INTERVAL_MS = 33;
// ViSign source clips are 30 frames (median ~12.34 fps), each repeated during
// extraction to form the 60-frame training sequence.
const VISIGN_FRAME_INTERVAL_MS = 80;
const PREDICT_INTERVAL_MS = 300;
const CAMERA_IDEAL_WIDTH = 960;
const CAMERA_IDEAL_HEIGHT = 540;
const DISPLAY_CONFIDENCE_THRESHOLD = 0.85;
const MODEL_REFRESH_MS = 15000;
const NO_HAND_RESET_FRAMES = 5;
const HAND_MATCH_RADIUS = 0.28;
const HAND_SOLO_RADIUS = 0.55;
const HAND_ANCHOR_MAX_AGE_MS = 400;
const HAND_AMBIGUITY_MARGIN = 0.015;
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
const nextWordButton = el("nextWordButton");

let models = [];
let runs = [];
let loadingModels = false;
let catalogError = false;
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
let ambiguousHandStreak = 0;
let frames = [];
let anchors = {};
let activeHand = null;
let soloSwitchCandidate = null;
let soloSwitchStreak = 0;
let wordPhase = "collecting";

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

function clearPrimaryPrediction() {
  el("resultLabel").textContent = "—";
  el("resultConfidence").textContent = "—";
  el("confidenceFill").style.width = "0%";
  el("predictionOverlay").hidden = true;
}

function clearPrediction(message = "Đưa tay vào camera để xem kết quả.") {
  clearPrimaryPrediction();
  const placeholder = document.createElement("p");
  placeholder.className = "empty-copy";
  placeholder.textContent = message;
  el("topPredictions").replaceChildren(placeholder);
}

function resetWindow({ preservePrediction = false } = {}) {
  frames = [];
  anchors = {};
  activeHand = null;
  soloSwitchCandidate = null;
  soloSwitchStreak = 0;
  noHandStreak = 0;
  ambiguousHandStreak = 0;
  lastPredictAt = 0;
  wordPhase = "collecting";
  el("frameCount").textContent = "0 / 60";
  el("frameFill").style.width = "0%";
  if (!preservePrediction) clearPrediction();
}

function readyForNextWord() {
  generation++;
  resetWindow({ preservePrediction: true });
  wordPhase = "ready";
  setStatus("Sẵn sàng cho từ tiếp theo", true);
}

function updateProgress() {
  el("frameCount").textContent = `${frames.length} / ${FRAME_COUNT}`;
  el("frameFill").style.width = `${(frames.length / FRAME_COUNT) * 100}%`;
}

function selectedScope() {
  const model = models.find((item) => item.id === modelSelect.value);
  return model?.scope || runs.find((run) => run.id === model?.run_id)?.scope || "alphabet";
}

function acceptsTwoHands() {
  return selectedScope() === "visign" || selectedScope() === "multivsl";
}

function setModelMeta() {
  const model = models.find((item) => item.id === modelSelect.value);
  if (!model) return;
  const score = model.test_accuracy == null ? "" : ` · Test accuracy ${(model.test_accuracy * 100).toFixed(1)}%`;
  const valCoverage = model.val_classes_with_support == null ? "" : ` · val ${model.val_classes_with_support}/${model.classes} nhãn`;
  const testCoverage = model.test_classes_with_support == null ? "" : ` · test ${model.test_classes_with_support}/${model.classes} nhãn`;
  const checkpoint = Number.isInteger(model.best_epoch) ? `Checkpoint epoch ${model.best_epoch}` : "Checkpoint VOYA gốc";
  el("modelMeta").textContent = `${checkpoint} · ${model.classes} nhãn${score}${valCoverage}${testCoverage}`;
  const scope = selectedScope();
  const split = scope === "visign" ? "ViSign · từ vựng · chia theo clip"
    : scope === "multivsl" ? "Multi-VSL · từ vựng"
    : model.split_mode === "voya-original" ? "VOYA gốc"
    : model.split_mode === "signer-disjoint" ? "Signer tách riêng" : "Split VOYA cũ";
  const coords = model.feature_mode === "xy" ? "x,y" : "x,y,z";
  el("datasetScope").textContent = `${split} · ${coords}`;
  el("captureGuidance").textContent = acceptsTwoHands()
    ? "Nhận một hoặc hai tay. Sau khi dự đoán, đưa tay ra khỏi khung hoặc bấm “Thử từ tiếp theo” để bắt đầu lượt mới."
    : "Chỉ nhận một tay cho bảng chữ cái. Đổi tay hoặc mô hình sẽ thu lại 60 frame; khi thấy hai tay, hệ thống chờ bạn đưa một tay ra khỏi khung hình.";
  nextWordButton.hidden = !acceptsTwoHands();
  nextWordButton.disabled = !running;
}

function selectRun(runId, preferredModel = null, preserveWindow = false) {
  const previousModel = modelSelect.value;
  const available = models.filter((model) => model.run_id === runId);
  modelSelect.replaceChildren(...available.map((model) => new Option(model.title, model.id)));
  if (preferredModel && available.some((model) => model.id === preferredModel)) {
    modelSelect.value = preferredModel;
  }
  modelSelect.disabled = available.length === 0;
  if (!preserveWindow || modelSelect.value !== previousModel) {
    generation++;
    resetWindow();
    if (running) setStatus("Đã đổi phiên bản, đang thu lại 60 frame", true);
  }
  setModelMeta();
}

async function loadModels() {
  if (loadingModels) return;
  loadingModels = true;
  try {
    const response = await fetch("/api/models", { cache: "no-store" });
    if (!response.ok) throw new Error(`Không tải được danh sách model (${response.status}).`);
    const data = await response.json();
    const previousRun = runSelect.value;
    const previousModel = modelSelect.value;
    const changed = runs.map((run) => run.id).join("|") !== data.runs.map((run) => run.id).join("|")
      || models.map((model) => model.id).join("|") !== data.models.map((model) => model.id).join("|");
    models = data.models;
    runs = data.runs;
    if (changed) {
      runSelect.replaceChildren(...runs.map((run) => new Option(run.title, run.id)));
      runSelect.value = runs.some((run) => run.id === previousRun) ? previousRun : data.default_run;
      runSelect.disabled = false;
      selectRun(runSelect.value, previousModel, Boolean(previousModel));
    }
    cameraButton.disabled = false;
    el("deviceName").textContent = data.device.toUpperCase();
    if (catalogError) { clearError(); catalogError = false; }
  } catch (error) {
    if (!models.length) {
      runSelect.replaceChildren(new Option("Không có lượt huấn luyện", ""));
      modelSelect.replaceChildren(new Option("Không có checkpoint", ""));
      showError(error.message || String(error));
      catalogError = true;
    } else console.warn("Không làm mới được danh sách mô hình:", error);
  } finally {
    loadingModels = false;
  }
}

const wrist = (hand) => ({ x: hand?.[0]?.x ?? 0.5, y: hand?.[0]?.y ?? 0.5 });
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// Use VOYA's person-perspective slots. When two tracked wrists overlap, skip
// the ambiguous frame instead of letting a per-frame label swap the model input.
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

  const leftAnchor = anchors.left && now - anchors.left.t <= HAND_ANCHOR_MAX_AGE_MS ? anchors.left : null;
  const rightAnchor = anchors.right && now - anchors.right.t <= HAND_ANCHOR_MAX_AGE_MS ? anchors.right : null;
  let assigned = {};
  if (detections.length === 1) {
    const only = detections[0];
    const point = wrist(only.points);
    if (activeHand && only.label && only.label !== activeHand && only.score >= 0.9) {
      soloSwitchStreak = soloSwitchCandidate === only.label ? soloSwitchStreak + 1 : 1;
      soloSwitchCandidate = only.label;
      if (soloSwitchStreak < 3) return {};
      assigned[only.label] = only.points;
    } else {
      soloSwitchCandidate = null;
      soloSwitchStreak = 0;
    }
    if (!assigned.left && !assigned.right && leftAnchor && !rightAnchor && distance(point, leftAnchor) <= HAND_SOLO_RADIUS) assigned.left = only.points;
    else if (!assigned.left && !assigned.right && rightAnchor && !leftAnchor && distance(point, rightAnchor) <= HAND_SOLO_RADIUS) assigned.right = only.points;
    else if (!assigned.left && !assigned.right) {
      const toLeft = leftAnchor ? distance(point, leftAnchor) : Infinity;
      const toRight = rightAnchor ? distance(point, rightAnchor) : Infinity;
      if (Math.min(toLeft, toRight) <= HAND_MATCH_RADIUS
          && Math.abs(toLeft - toRight) > HAND_AMBIGUITY_MARGIN) {
        assigned[toLeft < toRight ? "left" : "right"] = only.points;
      } else if (!leftAnchor && !rightAnchor && only.label) assigned[only.label] = only.points;
    }
  } else {
    soloSwitchCandidate = null;
    soloSwitchStreak = 0;
    const sorted = detections.sort((a, b) => b.score - a.score).slice(0, 2);
    const [first, second] = sorted;
    if (leftAnchor && rightAnchor) {
      const keep = distance(wrist(first.points), leftAnchor) + distance(wrist(second.points), rightAnchor);
      const swap = distance(wrist(first.points), rightAnchor) + distance(wrist(second.points), leftAnchor);
      if (Math.abs(keep - swap) > HAND_AMBIGUITY_MARGIN) {
        assigned = keep < swap
          ? { left: first.points, right: second.points }
          : { left: second.points, right: first.points };
      } else return {};
    } else if (leftAnchor || rightAnchor) {
      const anchor = leftAnchor || rightAnchor;
      const firstDistance = distance(wrist(first.points), anchor);
      const secondDistance = distance(wrist(second.points), anchor);
      if (Math.min(firstDistance, secondDistance) <= HAND_MATCH_RADIUS
          && Math.abs(firstDistance - secondDistance) > HAND_AMBIGUITY_MARGIN) {
        const matched = firstDistance < secondDistance ? first : second;
        const other = matched === first ? second : first;
        assigned = leftAnchor
          ? { left: matched.points, right: other.points }
          : { left: other.points, right: matched.points };
      } else return {};
    }
    if (!assigned.left && !assigned.right && !leftAnchor && !rightAnchor) {
      if (first.label && second.label && first.label !== second.label) {
        assigned = first.label === "left"
          ? { left: first.points, right: second.points }
          : { left: second.points, right: first.points };
      } else {
        // On the unmirrored camera image, the signer's left hand is normally
        // on image right. Avoid choosing a side from fluctuating scores.
        assigned = wrist(first.points).x >= wrist(second.points).x
          ? { left: first.points, right: second.points }
          : { left: second.points, right: first.points };
      }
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

function showPrimaryPrediction(data) {
  const confidence = Math.max(0, Math.min(1, data.confidence));
  const percent = `${(confidence * 100).toFixed(1)}%`;
  el("resultLabel").textContent = data.label;
  el("resultConfidence").textContent = percent;
  el("confidenceFill").style.width = percent;
  el("overlayLabel").textContent = data.label;
  el("overlayConfidence").textContent = percent;
  el("predictionOverlay").hidden = false;
}

function showTopPredictions(top) {
  const container = el("topPredictions");
  if (!Array.isArray(top) || top.length === 0) {
    const placeholder = document.createElement("p");
    placeholder.className = "empty-copy";
    placeholder.textContent = "Chưa có dự đoán.";
    container.replaceChildren(placeholder);
    return;
  }
  container.replaceChildren(...top.map((item, index) => {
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
      showTopPredictions(data.top);
      if (Number.isFinite(data.confidence) && data.confidence > DISPLAY_CONFIDENCE_THRESHOLD) {
        showPrimaryPrediction(data);
        setStatus(acceptsTwoHands() ? "Đã dự đoán; đưa tay ra khỏi khung để thử từ mới" : "Đang nhận diện trực tiếp", true);
      } else {
        clearPrimaryPrediction();
        setStatus(acceptsTwoHands() ? "Chưa vượt 85%; đưa tay ra khỏi khung để thử từ mới" : "Chưa có dự đoán vượt 85%", true);
      }
      clearError();
    }
  } catch (error) {
    if (running && requestGeneration === generation) {
      clearPrediction();
      showError(error.message || String(error));
    }
  } finally {
    predicting = false;
    if (acceptsTwoHands() && wordPhase === "awaiting-clear" && noHandStreak >= NO_HAND_RESET_FRAMES) {
      readyForNextWord();
    }
  }
}

function onResults(results) {
  if (!running) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  const assigned = assignHands(results);
  const detected = (results.multiHandLandmarks || []).filter((points) => points?.length === 21);
  const hasHand = detected.length > 0;
  if (!hasHand) {
    if (acceptsTwoHands() && wordPhase === "ready") return;
    ambiguousHandStreak = 0;
    noHandStreak++;
    if (acceptsTwoHands() && wordPhase === "awaiting-clear" && noHandStreak >= NO_HAND_RESET_FRAMES) {
      if (!predicting) readyForNextWord();
      return;
    }
    if (noHandStreak === NO_HAND_RESET_FRAMES) {
      generation++;
      frames = [];
      lastPredictAt = 0;
      updateProgress();
      clearPrediction();
      setStatus("Không thấy tay trong khung hình", true);
    }
    return;
  }
  noHandStreak = 0;
  if (!assigned.left && !assigned.right) {
    detected.forEach((points) => drawHand(points, "#a9b9c7"));
    ambiguousHandStreak++;
    if (ambiguousHandStreak === 1) setStatus("Chưa xác định rõ tay trái/phải", true);
    if (ambiguousHandStreak === NO_HAND_RESET_FRAMES) {
      generation++;
      frames = [];
      lastPredictAt = 0;
      updateProgress();
      clearPrediction();
      setStatus("Không phân biệt được tay trái/phải, đang chờ tay tách ra", true);
    }
    return;
  }
  ambiguousHandStreak = 0;
  drawHand(assigned.left, "#55e2ca");
  drawHand(assigned.right, "#8db5ff");
  if (acceptsTwoHands() && wordPhase === "awaiting-clear") return;
  if (acceptsTwoHands() && wordPhase === "ready") {
    clearPrediction();
    wordPhase = "collecting";
  }
  if (!acceptsTwoHands()) {
    if (assigned.left && assigned.right) {
      if (frames.length || activeHand) {
        generation++;
        resetWindow();
      }
      setStatus("Bảng chữ cái: chỉ đưa một tay vào khung hình", true);
      return;
    }
    const side = assigned.left ? "left" : "right";
    if (activeHand && activeHand !== side) {
      generation++;
      resetWindow();
    }
    activeHand = side;
  } else {
    activeHand = null;
  }
  const encoded = encodeFrame(assigned);
  frames.push(encoded);
  if (selectedScope() === "visign") frames.push(encoded.slice());
  if (frames.length > FRAME_COUNT) frames.splice(0, frames.length - FRAME_COUNT);
  updateProgress();
  if (frames.length < FRAME_COUNT) setStatus(`Đang thu dữ liệu: ${frames.length}/60 frame`, true);
  const now = performance.now();
  if (frames.length === FRAME_COUNT && acceptsTwoHands()) {
    wordPhase = "awaiting-clear";
    setStatus("Đang suy luận từ vựng...", true);
    void requestPrediction();
  } else if (frames.length === FRAME_COUNT && now - lastPredictAt >= PREDICT_INTERVAL_MS) {
    lastPredictAt = now;
    void requestPrediction();
  }
}

async function cameraLoop(timestamp) {
  if (!running) return;
  rafId = requestAnimationFrame(cameraLoop);
  const frameInterval = selectedScope() === "visign" ? VISIGN_FRAME_INTERVAL_MS : FRAME_INTERVAL_MS;
  if (sending || timestamp - lastFrameAt < frameInterval || video.readyState < 2) return;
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
      video: {
        width: { ideal: CAMERA_IDEAL_WIDTH },
        height: { ideal: CAMERA_IDEAL_HEIGHT },
        aspectRatio: { ideal: CAMERA_IDEAL_WIDTH / CAMERA_IDEAL_HEIGHT },
        facingMode: "user",
      },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    const cameraSettings = stream.getVideoTracks()[0]?.getSettings();
    canvas.width = video.videoWidth || cameraSettings?.width || CAMERA_IDEAL_WIDTH;
    canvas.height = video.videoHeight || cameraSettings?.height || CAMERA_IDEAL_HEIGHT;
    el("cameraResolution").textContent = `${canvas.width} × ${canvas.height}`;
    video.parentElement.style.aspectRatio = `${canvas.width} / ${canvas.height}`;
    setStatus("Đang khởi tạo MediaPipe...");
    hands = new window.Hands({ locateFile: (file) => `/vendor/${file}` });
    hands.setOptions({ maxNumHands: 2, modelComplexity: 1, refineLandmarks: true,
      minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
    hands.onResults(onResults);
    running = true;
    generation++;
    resetWindow();
    nextWordButton.disabled = !acceptsTwoHands();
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
  el("cameraResolution").textContent = "—";
  video.parentElement.style.aspectRatio = "";
  if (hands) {
    try { await hands.close(); } catch { /* send may still be ending */ }
  }
  hands = null;
  context.clearRect(0, 0, canvas.width, canvas.height);
  el("cameraPlaceholder").hidden = false;
  cameraButton.textContent = "Bật camera";
  resetWindow();
  nextWordButton.disabled = true;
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
nextWordButton.addEventListener("click", () => {
  if (!running || !acceptsTwoHands()) return;
  generation++;
  resetWindow();
  setStatus("Đang thu từ mới", true);
});
window.addEventListener("pagehide", () => { if (running) void stopCamera(); });
cameraButton.disabled = true;
if (typeof window.Hands !== "function") {
  showError("MediaPipe Hands chưa tải được từ gói VOYA. Kiểm tra đường dẫn /vendor/hands.js.");
}
void loadModels();
setInterval(() => { void loadModels(); }, MODEL_REFRESH_MS);
