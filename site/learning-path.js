;(() => {
  "use strict";
  const lessons = [...document.querySelectorAll("#learning-path input[data-lesson]")];
  const summary = document.getElementById("lesson-summary");
  if (!summary || !lessons.length) return;

  const meter = summary.querySelector("progress");
  const status = summary.querySelector("[role=status]");
  const prefix = "neural-math-lab.lesson.v1.";
  const pending = new Set();
  meter.max = lessons.length;

  function refresh() {
    let unavailable = false;
    try {
      for (const lesson of lessons) {
        const complete = window.localStorage.getItem(prefix + lesson.dataset.lesson) === "1";
        // Keep an unsaved choice visible when another tab changes a different lesson.
        if (pending.has(lesson) && complete !== lesson.checked) continue;
        pending.delete(lesson);
        lesson.checked = complete;
      }
    } catch {
      unavailable = true;
    }
    meter.value = lessons.filter(lesson => lesson.checked).length;
    const note = unavailable || pending.size
      ? "Some changes may be lost when you leave this page."
      : "Progress stays in this browser.";
    const message = `${meter.value} of ${meter.max} lessons complete. ${note}`;
    if (status.textContent !== message) status.textContent = message;
  }

  for (const lesson of lessons) {
    lesson.addEventListener("change", () => {
      // Separate keys let two tabs mark different lessons without overwriting each other.
      const key = prefix + lesson.dataset.lesson;
      pending.add(lesson);
      try {
        if (lesson.checked) window.localStorage.setItem(key, "1");
        else window.localStorage.removeItem(key);
      } catch { /* refresh also checks for silent write failures. */ }
      refresh();
    });
    lesson.parentElement.hidden = false;
  }
  window.addEventListener("storage", event => {
    if (event.key !== null && !event.key?.startsWith(prefix)) return;
    try {
      if (event.storageArea && event.storageArea !== window.localStorage) return;
    } catch { refresh(); return; }
    // A newer choice for this lesson (or a full clear) supersedes a failed local write.
    // Always read the latest value instead of replaying potentially delayed event data.
    for (const lesson of pending) {
      if (event.key === null || event.key === prefix + lesson.dataset.lesson) pending.delete(lesson);
    }
    refresh();
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) refresh();
  });
  refresh();
  summary.hidden = false;
})();
