"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { runInNewContext } = require("node:vm");
const math = require("../site/site3d-math.js");

function studio() {
  const events = () => {
    const listeners = new Map();
    return {
      dataset: {},
      addEventListener: (key, fn) => listeners.set(key, fn),
      emit: (key, event = {}) => listeners.get(key)(event)
    };
  };
  const frames = new Map();
  let frameId = 0, observe, uploads = 0;
  const gl = new Proxy({
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    isContextLost: () => false,
    STATIC_DRAW: 1,
    DYNAMIC_DRAW: 2,
    bufferData: (_, bytes, usage) => { if (usage === gl.STATIC_DRAW) uploads++; }
  }, { get: (target, key) => target[key] ?? (() => {}) });
  const canvas = { ...events(), getContext: type => type === "webgl2" ? gl : null };
  const stage = events();
  const readout = { setAttribute(name, value) { this[name] = value; } };
  const nodes = { ".nml3d-stage": stage, "#nml3d-canvas": canvas, "#nml3d-readout": readout };
  const section = { ...events(), querySelector: selector => nodes[selector], querySelectorAll: () => [] };
  const document = { ...events(), getElementById: () => section, querySelectorAll: () => [] };
  runInNewContext(readFileSync(require.resolve("../site/site3d.js"), "utf8"), {
    window: { NeuralManifoldMath: math }, document, performance: { now: () => 1 },
    IntersectionObserver: class { constructor(callback) { observe = callback; } observe() {} },
    requestAnimationFrame(fn) { frames.set(++frameId, fn); return frameId; },
    cancelAnimationFrame: id => frames.delete(id)
  });
  return {
    document, section, stage, canvas, readout, frames, uploads: () => uploads,
    intersect: isIntersecting => observe([{ isIntersecting }]),
    step(now) {
      const [[id, fn]] = frames;
      frames.delete(id);
      fn(now);
    }
  };
}

test("animation reuses uploaded surfaces, samples the live readout and sleeps offscreen", () => {
  const lab = studio();
  const start = lab.readout.textContent;
  for (let n = 1; n <= 10; n++) lab.step(n * 50);
  assert.equal(lab.uploads(), 3);
  assert.notEqual(lab.readout.textContent, start);
  assert.equal(lab.readout["aria-live"], "off");
  lab.intersect(false);
  assert.equal(lab.frames.size, 0);
  lab.document.hidden = true;
  lab.intersect(true);
  assert.equal(lab.frames.size, 0);
  lab.document.hidden = false;
  lab.document.emit("visibilitychange");
  lab.intersect(true);
  assert.equal(lab.frames.size, 1);
});

test("a WebGL restore repopulates GPU buffers without moving a paused camera", () => {
  const lab = studio();
  lab.stage.emit("keydown", { key: " ", preventDefault() {} });
  lab.stage.emit("keydown", { key: "ArrowLeft", preventDefault() {} });
  assert.equal(lab.readout["aria-live"], "polite");
  const state = lab.section.__manifoldStudio.getState();
  let prevented = false;
  lab.canvas.emit("webglcontextlost", { preventDefault() { prevented = true; } });
  assert.ok(prevented);
  lab.canvas.emit("webglcontextrestored");
  assert.equal(lab.frames.size, 0);
  assert.deepEqual(lab.section.__manifoldStudio.getState(), state);
  assert.equal(lab.uploads(), 6);
  lab.stage.emit("keydown", { key: " ", preventDefault() {} });
  assert.equal(lab.frames.size, 1);
  lab.canvas.emit("webglcontextlost", { preventDefault() {} });
  assert.equal(lab.frames.size, 0);
  lab.canvas.emit("webglcontextrestored");
  assert.equal(lab.frames.size, 1);
});
