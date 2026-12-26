"use strict";

const MAX_BYTES = 10 * 1024 * 1024;
const TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
const CLASSES = [
  ["car", "Cars", "#3b82f6"],
  ["motorcycle", "Motorcycles", "#f59e0b"],
  ["bicycle", "Bicycles", "#06b6d4"],
  ["bus", "Buses", "#a855f7"],
  ["truck", "Trucks", "#ef4444"],
  ["pedestrian", "Pedestrians", "#22c55e"],
];

const $ = (id) => document.getElementById(id);
const ui = {
  file: $("file"), drop: $("dropzone"), name: $("fileName"), conf: $("conf"), confOut: $("confOut"),
  detect: $("detectBtn"), reset: $("resetBtn"), error: $("error"), original: $("original"),
  result: $("result"), frame: $("resultFrame"), download: $("download"), stats: $("stats"),
};
const defaultHint = ui.name.textContent;
let selected = null;
let previewUrl = null;
let controller = null;

const percent = (v) => `${(v * 100).toFixed(1)}%`;

function showError(message) {
  ui.error.textContent = message;
  ui.error.hidden = !message;
}

function setBusy(busy) {
  ui.frame.classList.toggle("busy", busy);
  ui.frame.querySelector(".spinner").hidden = !busy;
  ui.detect.disabled = busy || !selected;
  ui.detect.textContent = busy ? "Detecting..." : "Detect objects";
}

function clearResults() {
  if (controller) controller.abort();
  controller = null;
  ui.result.hidden = true;
  ui.result.removeAttribute("src");
  ui.download.hidden = true;
  ui.download.removeAttribute("href");
  ui.stats.hidden = true;
  setBusy(false);
}

function clearSelection() {
  selected = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  ui.file.value = "";
  ui.original.hidden = true;
  ui.original.removeAttribute("src");
  ui.name.textContent = defaultHint;
  clearResults();
}

function selectFile(file) {
  if (!file) return;
  clearSelection();
  showError("");
  if (!TYPES.includes(file.type)) return showError("Unsupported file. Use JPG, PNG, WEBP or BMP.");
  if (file.size > MAX_BYTES) return showError("File is too large (limit: 10 MB).");
  selected = file;
  previewUrl = URL.createObjectURL(file);
  ui.original.src = previewUrl;
  ui.original.hidden = false;
  ui.name.textContent = file.name;
  setBusy(false);
}

async function detect() {
  if (!selected) return;
  showError("");
  clearResults();
  const request = new AbortController();
  controller = request;
  setBusy(true);
  const form = new FormData();
  form.append("image", selected);
  form.append("confidence", ui.conf.value);
  try {
    const response = await fetch("/api/detect", { method: "POST", body: form, signal: request.signal });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Server error (${response.status}).`);
    render(data);
  } catch (err) {
    if (err.name !== "AbortError") {
      showError(err instanceof TypeError ? "Cannot reach the server. Is backend/app.py running?" : err.message);
    }
  } finally {
    if (controller === request) setBusy(false);
  }
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function render(data) {
  const { summary, detections } = data;
  ui.result.src = data.image;
  ui.result.hidden = false;
  ui.download.href = data.image;
  ui.download.download = `detected_${selected.name.replace(/\.[^.]+$/, "")}.jpg`;
  ui.download.hidden = false;

  $("counts").replaceChildren(...CLASSES.map(([key, label, colour]) => {
    const card = element("div", undefined, "card stat count");
    card.style.setProperty("--accent", colour);
    card.append(element("span", label), element("b", summary.counts[key]));
    return card;
  }));

  const c = summary.confidence;
  $("total").textContent = summary.total_objects;
  $("vehicles").textContent = summary.total_vehicles;
  $("avg").textContent = c ? percent(c.average) : "n/a";
  $("high").textContent = c ? percent(c.highest) : "n/a";
  $("low").textContent = c ? percent(c.lowest) : "n/a";
  $("time").textContent = `${Math.round(data.inference_ms)} ms`;

  $("rows").replaceChildren(...detections.map((d, i) => {
    const row = element("tr");
    [i + 1, d.label, percent(d.confidence), d.box.join(", ")].forEach((v) => row.append(element("td", v)));
    return row;
  }));
  $("empty").hidden = detections.length > 0;
  ui.stats.hidden = false;
}

ui.file.addEventListener("change", () => selectFile(ui.file.files[0]));
["dragenter", "dragover"].forEach((name) => ui.drop.addEventListener(name, (e) => {
  e.preventDefault();
  ui.drop.classList.add("over");
}));
["dragleave", "drop"].forEach((name) => ui.drop.addEventListener(name, (e) => {
  e.preventDefault();
  ui.drop.classList.remove("over");
}));
ui.drop.addEventListener("drop", (e) => selectFile(e.dataTransfer.files[0]));
// Stop the browser opening a file dropped outside the drop zone.
["dragover", "drop"].forEach((name) => window.addEventListener(name, (e) => e.preventDefault()));
ui.conf.addEventListener("input", () => { ui.confOut.textContent = `${Math.round(ui.conf.value * 100)}%`; });
ui.detect.addEventListener("click", detect);
ui.reset.addEventListener("click", () => { clearSelection(); showError(""); });
