"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");

const script = readFileSync(require.resolve("../site/learning-path.js"), "utf8");
function tab(localStorage) {
  const window = Object.assign(new EventTarget(), { localStorage });
  const lessons = ["mathematics", "advanced-mathematics", "decision-mathematics", "optimization-mathematics"]
    .map(lesson => Object.assign(new EventTarget(), { dataset: { lesson }, checked: false, parentElement: { hidden: true } }));
  const meter = {}, status = {};
  const summary = { hidden: true, querySelector: selector => ({ progress: meter, "[role=status]": status })[selector] };
  vm.runInNewContext(script, { window, document: {
    querySelectorAll: selector => selector === "#learning-path input[data-lesson]" ? lessons : [],
    getElementById: id => id === "lesson-summary" ? summary : null,
  } });
  assert.ok(!summary.hidden && lessons.every(lesson => !lesson.parentElement.hidden));
  return {
    meter, status, lessons,
    toggle(index) {
      lessons[index].checked = !lessons[index].checked;
      lessons[index].dispatchEvent(new Event("change"));
    },
    emit: (event, fields) => window.dispatchEvent(Object.assign(new Event(event), fields)),
  };
}

function storage() {
  const values = new Map();
  return { values, setItem: (key, value) => values.set(key, value),
    removeItem: key => values.delete(key), getItem: key => values.get(key) ?? null };
}

test("independent tab edits survive reload, delayed events, history restoration and browser storage clearing", () => {
  const store = storage(), first = tab(store), second = tab(store);
  assert.equal(store.values.size, 0);
  first.toggle(0);
  second.toggle(2);
  assert.equal(store.values.size, 2);
  const key = [...store.values.keys()][1];
  first.emit("storage", { key, newValue: null });
  assert.equal(first.meter.value, 2);
  assert.equal(first.meter.max, 4);
  assert.deepEqual(tab(store).lessons.map(lesson => lesson.checked), [true, false, true, false]);
  second.toggle(2);
  first.emit("pageshow", { persisted: true });
  assert.equal(first.meter.value, 1);
  store.values.clear();
  first.emit("storage", { key: null });
  assert.equal(first.meter.value, 0);
});

test("blocked or silently failing writes preserve visible choices and disclose unsaved progress", () => {
  const blocked = () => { throw Error("Blocked"); };
  for (const store of [{ getItem: blocked, setItem: blocked }, { ...storage(), setItem() {} }]) {
    const page = tab(store);
    page.toggle(1);
    page.emit("pageshow", { persisted: true });
    assert.equal(page.meter.value, 1);
    assert.match(page.status.textContent, /may be lost/);
  }
  const store = storage(), page = tab(store);
  page.toggle(0);
  store.removeItem = blocked;
  page.toggle(0);
  page.toggle(1);
  assert.equal(page.meter.value, 1);
  assert.match(page.status.textContent, /may be lost/);
  page.toggle(0);
  assert.equal(page.meter.value, 2);
  assert.doesNotMatch(page.status.textContent, /may be lost/);
});

test("a failed write yields to an explicit cross-tab change of the same lesson or a full clear", () => {
  const store = storage(), page = tab(store), other = tab(store);
  const key = "neural-math-lab.lesson.v1.mathematics";
  const set = store.setItem;
  store.setItem = () => {};
  page.toggle(0);
  store.setItem = set;
  other.toggle(1);
  page.emit("storage", { key: "neural-math-lab.lesson.v1.advanced-mathematics", storageArea: store });
  assert.equal(page.meter.value, 2);
  page.emit("storage", { key: null, storageArea: storage() });
  assert.equal(page.meter.value, 2, "session storage clear does not discard the unsaved choice");
  other.toggle(0);
  other.toggle(0);
  page.emit("storage", { key, newValue: "1", storageArea: store });
  assert.equal(page.meter.value, 1, "the other tab has already undone completion");
  assert.doesNotMatch(page.status.textContent, /may be lost/);
  store.setItem = () => {};
  page.toggle(0);
  store.values.clear();
  page.emit("storage", { key: null, storageArea: store });
  assert.equal(page.meter.value, 0);
});
