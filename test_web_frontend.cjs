"use strict";

// Exercise the browser control flow without access to a physical webcam.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

function element() {
  return {
    style: {}, hidden: false, disabled: false, textContent: "", innerHTML: "",
    classList: { toggle() {} },
    addEventListener(event, callback) { this[`on_${event}`] = callback; },
    replaceChildren(...children) { this.children = children; if (this.id === "modelSelect") this.value = children[0]?.value; },
    append(...children) { this.children = [...(this.children || []), ...children]; },
  };
}

async function main() {
  const elements = new Map();
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, Object.assign(element(), { id }));
    return elements.get(id);
  };
  const context2d = {
    clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, arc() {}, fill() {},
  };
  const canvas = get("skeleton");
  canvas.getContext = () => context2d;
  const video = get("camera");
  video.parentElement = { style: {} };
  video.readyState = 2;
  video.videoWidth = 960;
  video.videoHeight = 540;
  video.play = async () => {};
  let mediaPipe = null;
  let predictions = 0;
  class Hands {
    constructor() { mediaPipe = this; }
    setOptions() {}
    onResults(callback) { this.callback = callback; }
    async send() {}
    async close() {}
  }
  const sandbox = {
    document: { getElementById: get, createElement: element },
    window: { Hands, addEventListener() {} },
    navigator: { mediaDevices: { getUserMedia: async () => ({
      getTracks: () => [], getVideoTracks: () => [{ getSettings: () => ({ width: 960, height: 540 }) }],
    }) } },
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    Float32Array, Math, Number, Array, Date, performance: { now: () => 500 },
    setInterval: () => 1,
    requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    fetch: async (url, options) => {
      if (url === "/api/models") return { ok: true, json: async () => ({
        device: "cpu", default_run: "run-1", runs: [{ id: "run-1", title: "Test" }],
        models: [{ id: "voya_handgcn", run_id: "run-1", title: "VOYA HandGCN",
          classes: 22, best_epoch: 61, feature_mode: "xy" }],
      }) };
      assert.equal(url, "/api/predict");
      const payload = JSON.parse(options.body);
      assert.equal(payload.frames.length, 60);
      assert.equal(payload.frames[0].slice(0, 63).every((value) => value === 0), true);
      assert.equal(payload.frames[0].slice(63).some((value) => value !== 0), true);
      predictions++;
      return { ok: true, json: async () => ({
        label: "A", confidence: 0.8, top: [{ label: "A", confidence: 0.8 }],
      }) };
    },
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "web", "static", "app.js"), "utf8"), sandbox);
  await new Promise(setImmediate);
  get("cameraButton").on_click();
  await new Promise(setImmediate);
  assert.equal(typeof mediaPipe?.callback, "function", "MediaPipe must deliver landmarks to onResults");
  const points = Array.from({ length: 21 }, (_, index) => ({ x: 0.4 + index * 0.001, y: 0.5, z: 0 }));
  for (let index = 0; index < 60; index++) {
    mediaPipe.callback({ multiHandLandmarks: [points], multiHandedness: [{ label: "Left", score: 0.99 }] });
  }
  await new Promise(setImmediate);
  assert.equal(get("frameCount").textContent, "60 / 60");
  assert.equal(predictions, 1);
  assert.equal(get("resultLabel").textContent, "—", "80% must not show a large label");
  assert.equal(get("topPredictions").children.length, 1, "low-confidence candidate must remain visible");

  const leftOnly = Array.from({ length: 21 }, (_, index) => ({ x: 0.6 + index * 0.001, y: 0.5, z: 0 }));
  for (let index = 0; index < 3; index++) {
    mediaPipe.callback({ multiHandLandmarks: [leftOnly], multiHandedness: [{ label: "Right", score: 0.99 }] });
  }
  assert.equal(get("frameCount").textContent, "1 / 60", "switching hands must clear the prior window");

  const hand = (x) => Array.from({ length: 21 }, (_, index) => ({ x: x + index * 0.0001, y: 0.5, z: 0 }));
  const pair = (points, labels, scores) => ({
    multiHandLandmarks: points,
    multiHandedness: labels.map((label, index) => ({ label, score: scores[index] })),
  });
  sandbox.resetWindow();
  const physicalLeft = hand(0.495);
  const physicalRight = hand(0.505);
  const initial = sandbox.assignHands(pair([physicalLeft, physicalRight], ["Right", "Left"], [0.99, 0.98]));
  assert.equal(initial.left, physicalLeft);
  assert.equal(initial.right, physicalRight);
  for (let index = 0; index < 20; index++) {
    const order = index % 2 ? [physicalLeft, physicalRight] : [physicalRight, physicalLeft];
    const assigned = sandbox.assignHands(pair(order, ["Left", "Left"], [0.99, 0.98]));
    assert.equal(assigned.left, physicalLeft, "left slot must survive MediaPipe order flicker");
    assert.equal(assigned.right, physicalRight, "right slot must survive MediaPipe order flicker");
    const vector = sandbox.encodeFrame(assigned);
    assert.equal(vector[0], Math.fround(physicalLeft[0].x));
    assert.equal(vector[63], Math.fround(physicalRight[0].x));
  }
  const ambiguous = pair([hand(0.5), hand(0.5)], ["Left", "Right"], [0.99, 0.98]);
  assert.equal(sandbox.assignHands(ambiguous).left, undefined);
  mediaPipe.callback(pair([physicalLeft, physicalRight], ["Right", "Left"], [0.99, 0.98]));
  assert.equal(get("frameCount").textContent, "0 / 60", "two hands must not enter alphabet input");
  for (let index = 0; index < 5; index++) mediaPipe.callback(ambiguous);
  assert.equal(get("frameCount").textContent, "0 / 60", "ambiguous frames must not enter model input");
  sandbox.resetWindow();
  const imageRight = hand(0.7);
  const imageLeft = hand(0.3);
  const sameLabel = sandbox.assignHands(pair([imageLeft, imageRight], ["Left", "Left"], [0.99, 0.98]));
  assert.equal(sameLabel.left, imageRight, "same-label startup must not depend on confidence order");
  assert.equal(sameLabel.right, imageLeft);
  console.log("Camera payload, low-confidence candidates, single-hand alphabet window: pass");
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
