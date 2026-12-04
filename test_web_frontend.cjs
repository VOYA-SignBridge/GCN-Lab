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
    append() {},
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
  video.videoWidth = 640;
  video.videoHeight = 480;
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
    navigator: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [] }) } },
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    Float32Array, Math, Number, Array, Date, performance: { now: () => 500 },
    requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    fetch: async (url, options) => {
      if (url === "/api/models") return { ok: true, json: async () => ({
        device: "cpu", models: [{ id: "voya_handgcn", title: "VOYA HandGCN", classes: 22, best_epoch: 61, feature_mode: "xy" }],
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
  assert.equal(get("resultLabel").textContent, "A");
  assert.equal(get("resultConfidence").textContent, "80.0%");
  console.log("MediaPipe callback → 60 frames → prediction label: pass");
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
