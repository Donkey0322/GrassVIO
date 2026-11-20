"use strict";

const SOURCE_ORDER = ["visual", "compensated", "raw_imu"];
const COLORS = {
  visual: "#e85d04",
  compensated: "#0057d9",
  raw_imu: "#7a2bbd",
};
const DIAGNOSTICS_ENABLED = false;

const state = {
  data: null,
  currentIndex: 0,
  currentTime: 0,
  errors: null,
  renderPending: false,
  animationFrame: 0,
  ready: false,
};

const dom = {};

function cacheDom() {
  const ids = [
    "loadingScreen",
    "appShell",
    "recordingName",
    "playStateDot",
    "playState",
    "headerTime",
    "previewVideo",
    "videoSpec",
    "videoFrame",
    "videoTime",
    "translationVisual",
    "translationCompensated",
    "translationRaw",
    "rotationVisual",
    "rotationCompensated",
    "rotationRaw",
    "rawTranslationError",
    "rawRotationError",
    "compensatedTranslationError",
    "compensatedRotationError",
    "stepBack",
    "playPause",
    "stepForward",
    "transportTime",
    "timeline",
    "transportDuration",
    "playbackSpeed",
    "errorToast",
  ];
  for (const id of ids) {
    dom[id] = document.getElementById(id);
  }
  dom.translationCanvases = ["translationX", "translationY", "translationZ"].map(
    (id) => document.getElementById(id),
  );
  dom.rotationCanvases = ["rotationX", "rotationY", "rotationZ"].map(
    (id) => document.getElementById(id),
  );
  dom.pathChart = document.getElementById("pathChart");
  dom.translationErrorChart = document.getElementById("translationErrorChart");
  dom.rotationErrorChart = document.getElementById("rotationErrorChart");
}

function formatClock(seconds) {
  const safe = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  const minutes = Math.floor(safe / 60);
  const remainder = safe - minutes * 60;
  return `${String(minutes).padStart(2, "0")}:${remainder
    .toFixed(3)
    .padStart(6, "0")}`;
}

function formatVector(vector, digits) {
  if (!vector) {
    return "WAIT";
  }
  return vector.map((value) => value.toFixed(digits)).join(" / ");
}

function clamp(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, value));
}

function nearestIndex(timeSeconds) {
  const times = state.data.samples.time_s;
  let low = 0;
  let high = times.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (times[middle] < timeSeconds) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  if (low === 0) {
    return 0;
  }
  return timeSeconds - times[low - 1] <= times[low] - timeSeconds ? low - 1 : low;
}

function currentDataTime() {
  const timing = state.data.timing;
  const video = dom.previewVideo;
  const duration = Number.isFinite(video.duration)
    ? video.duration
    : state.data.video.duration_s;
  const progress = duration > 0 ? clamp(video.currentTime / duration, 0, 1) : 0;
  return timing.start_s + progress * (timing.end_s - timing.start_s);
}

function seekToDataTime(timeSeconds) {
  const timing = state.data.timing;
  const duration = Number.isFinite(dom.previewVideo.duration)
    ? dom.previewVideo.duration
    : state.data.video.duration_s;
  const span = timing.end_s - timing.start_s;
  const progress = span > 0 ? clamp((timeSeconds - timing.start_s) / span, 0, 1) : 0;
  dom.previewVideo.currentTime = progress * duration;
}

function seekToSample(index) {
  const safeIndex = clamp(index, 0, state.data.samples.frame.length - 1);
  seekToDataTime(state.data.samples.time_s[safeIndex]);
  requestRender();
}

function vectorError(left, right) {
  if (!left || !right) {
    return null;
  }
  return Math.hypot(left[0] - right[0], left[1] - right[1], left[2] - right[2]);
}

function buildErrorSeries() {
  const visualTranslation = state.data.samples.translation_m.visual;
  const visualRotation = state.data.samples.rotation_deg.visual;
  const result = { translation: {}, rotation: {} };
  for (const source of ["raw_imu", "compensated"]) {
    result.translation[source] = state.data.samples.translation_m[source].map(
      (value, index) => vectorError(value, visualTranslation[index]),
    );
    result.rotation[source] = state.data.samples.rotation_deg[source].map(
      (value, index) => vectorError(value, visualRotation[index]),
    );
  }
  state.errors = result;
}

function setSourceLabels() {
  for (const metric of ["translation", "rotation"]) {
    const labels = state.data.source_labels[metric];
    document.querySelectorAll(`[data-${metric}-label]`).forEach((element) => {
      const source = element.getAttribute(`data-${metric}-label`);
      if (source && labels[source]) {
        element.textContent = labels[source];
      }
    });
  }
}

function showError(message) {
  dom.errorToast.textContent = message;
  dom.errorToast.hidden = false;
}

function updatePlaybackState() {
  const playing = !dom.previewVideo.paused && !dom.previewVideo.ended;
  dom.playPause.classList.toggle("is-playing", playing);
  dom.playPause.setAttribute("aria-label", playing ? "Pause" : "Play");
  dom.playState.textContent = playing ? "PLAYING" : "PAUSED";
  dom.playStateDot.classList.toggle("is-playing", playing);
}

async function togglePlayback() {
  if (dom.previewVideo.paused || dom.previewVideo.ended) {
    try {
      await dom.previewVideo.play();
    } catch (error) {
      showError(`Unable to play the preview video: ${error.message || error}`);
    }
  } else {
    dom.previewVideo.pause();
  }
}

function setOutputText(element, text, unavailable) {
  element.textContent = text;
  element.classList.toggle("is-unavailable", unavailable);
}

function renderReadouts(index) {
  const translation = state.data.samples.translation_m;
  const rotation = state.data.samples.rotation_deg;
  setOutputText(
    dom.translationVisual,
    formatVector(translation.visual[index], 3),
    translation.visual[index] === null,
  );
  setOutputText(
    dom.translationCompensated,
    formatVector(translation.compensated[index], 3),
    translation.compensated[index] === null,
  );
  setOutputText(
    dom.translationRaw,
    formatVector(translation.raw_imu[index], 3),
    translation.raw_imu[index] === null,
  );
  setOutputText(
    dom.rotationVisual,
    formatVector(rotation.visual[index], 1),
    rotation.visual[index] === null,
  );
  setOutputText(
    dom.rotationCompensated,
    formatVector(rotation.compensated[index], 1),
    rotation.compensated[index] === null,
  );
  setOutputText(
    dom.rotationRaw,
    formatVector(rotation.raw_imu[index], 1),
    rotation.raw_imu[index] === null,
  );

  const rawTranslation = state.errors.translation.raw_imu[index];
  const rawRotation = state.errors.rotation.raw_imu[index];
  const compensatedTranslation = state.errors.translation.compensated[index];
  const compensatedRotation = state.errors.rotation.compensated[index];
  setOutputText(
    dom.rawTranslationError,
    rawTranslation === null ? "WAIT" : rawTranslation.toFixed(3),
    rawTranslation === null,
  );
  setOutputText(
    dom.rawRotationError,
    rawRotation === null ? "WAIT" : rawRotation.toFixed(1),
    rawRotation === null,
  );
  setOutputText(
    dom.compensatedTranslationError,
    compensatedTranslation === null ? "WAIT" : compensatedTranslation.toFixed(3),
    compensatedTranslation === null,
  );
  setOutputText(
    dom.compensatedRotationError,
    compensatedRotation === null ? "WAIT" : compensatedRotation.toFixed(1),
    compensatedRotation === null,
  );
}

function prepareCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) {
    return null;
  }
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(rect.width * ratio));
  const height = Math.max(1, Math.round(rect.height * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  if (!context) {
    return null;
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, rect.width, rect.height);
  return { context, width: rect.width, height: rect.height };
}

function paddedRange(minimum, maximum) {
  if (!Number.isFinite(minimum) || !Number.isFinite(maximum)) {
    return [-1, 1];
  }
  if (Math.abs(maximum - minimum) < 1e-12) {
    const delta = Math.max(Math.abs(minimum) * 0.08, 0.01);
    return [minimum - delta, maximum + delta];
  }
  const padding = (maximum - minimum) * 0.08;
  return [minimum - padding, maximum + padding];
}

function seriesRange(seriesList, axis) {
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;
  for (const series of seriesList) {
    for (const vector of series) {
      if (vector === null) {
        continue;
      }
      minimum = Math.min(minimum, vector[axis]);
      maximum = Math.max(maximum, vector[axis]);
    }
  }
  return paddedRange(minimum, maximum);
}

function drawGuideLines(context, width, height, minimum, maximum, padding) {
  context.save();
      context.strokeStyle = "rgba(43, 61, 82, 0.12)";
  context.lineWidth = 1;
  for (let step = 0; step <= 2; step += 1) {
    const y = padding + ((height - padding * 2) * step) / 2;
    context.beginPath();
    context.moveTo(0, Math.round(y) + 0.5);
    context.lineTo(width, Math.round(y) + 0.5);
    context.stroke();
  }
  if (minimum <= 0 && maximum >= 0) {
    const zeroY = padding + ((maximum - 0) / (maximum - minimum)) * (height - padding * 2);
    context.strokeStyle = "rgba(43, 61, 82, 0.25)";
    context.setLineDash([3, 4]);
    context.beginPath();
    context.moveTo(0, zeroY);
    context.lineTo(width, zeroY);
    context.stroke();
  }
  context.restore();
}

function drawLineSeries(
  context,
  values,
  axis,
  times,
  width,
  height,
  minimum,
  maximum,
  color,
  lineWidth = 1.25,
  alpha = 1,
  startIndex = 0,
  endIndex = times.length - 1,
) {
  const timing = state.data.timing;
  const timeSpan = timing.end_s - timing.start_s || 1;
  const paddingX = 3;
  const paddingY = 4;
  context.save();
  context.strokeStyle = color;
  context.globalAlpha = alpha;
  context.lineWidth = lineWidth;
  context.lineJoin = "round";
  context.lineCap = "round";
  context.beginPath();
  let active = false;
  for (let index = startIndex; index <= endIndex; index += 1) {
    const vector = values[index];
    if (vector === null) {
      active = false;
      continue;
    }
    const x =
      paddingX +
      ((times[index] - timing.start_s) / timeSpan) * Math.max(1, width - paddingX * 2);
    const y =
      paddingY +
      ((maximum - vector[axis]) / (maximum - minimum)) * Math.max(1, height - paddingY * 2);
    if (!active) {
      context.moveTo(x, y);
      active = true;
    } else {
      context.lineTo(x, y);
    }
  }
  context.stroke();
  context.restore();
}

function drawPlayhead(context, width, height, timeSeconds, color = "#26364a") {
  const timing = state.data.timing;
  const timeSpan = timing.end_s - timing.start_s || 1;
  const x =
    3 +
    ((timeSeconds - timing.start_s) / timeSpan) * Math.max(1, width - 6);
  context.save();
  context.strokeStyle = color;
  context.globalAlpha = 0.58;
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(x, 1);
  context.lineTo(x, height - 1);
  context.stroke();
  context.restore();
}

function drawCurrentDots(
  context,
  values,
  axis,
  width,
  height,
  minimum,
  maximum,
  color,
  index,
) {
  const vector = values[index];
  if (vector === null) {
    return;
  }
  const timing = state.data.timing;
  const timeSpan = timing.end_s - timing.start_s || 1;
  const x =
    3 +
    ((timing.start_s + state.currentTime - timing.start_s) / timeSpan) *
      Math.max(1, width - 6);
  const y =
    4 +
    ((maximum - vector[axis]) / (maximum - minimum)) * Math.max(1, height - 8);
  context.save();
  context.fillStyle = color;
  context.strokeStyle = "#ffffff";
  context.lineWidth = 2;
  context.beginPath();
  context.arc(x, y, 3.2, 0, Math.PI * 2);
  context.fill();
  context.stroke();
  context.restore();
}

function drawAxisChart(canvas, metric, axis, index) {
  const prepared = prepareCanvas(canvas);
  if (!prepared) {
    return;
  }
  const { context, width, height } = prepared;
  const translation = metric === "translation";
  const samples = translation
    ? state.data.samples.translation_m
    : state.data.samples.rotation_deg;
  const [minimum, maximum] = seriesRange(SOURCE_ORDER.map((source) => samples[source]), axis);
  drawGuideLines(context, width, height, minimum, maximum, 4);
  for (const source of SOURCE_ORDER) {
    drawLineSeries(
      context,
      samples[source],
      axis,
      state.data.samples.time_s,
      width,
      height,
      minimum,
      maximum,
      COLORS[source],
      source === "compensated" ? 1.8 : 1.35,
      source === "raw_imu" ? 0.92 : 1,
    );
  }
  drawPlayhead(context, width, height, state.currentTime);
  for (const source of SOURCE_ORDER) {
    drawCurrentDots(
      context,
      samples[source],
      axis,
      width,
      height,
      minimum,
      maximum,
      COLORS[source],
      index,
    );
  }
}

function drawMotionChannels(index) {
  for (let axis = 0; axis < 3; axis += 1) {
    drawAxisChart(dom.translationCanvases[axis], "translation", axis, index);
    drawAxisChart(dom.rotationCanvases[axis], "rotation", axis, index);
  }
}

function updateRangeForValues(values) {
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;
  for (const series of values) {
    for (const value of series) {
      if (value === null) {
        continue;
      }
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
  }
  return paddedRange(minimum, maximum);
}

function drawPathChart(index) {
  const prepared = prepareCanvas(dom.pathChart);
  if (!prepared) {
    return;
  }
  const { context, width, height } = prepared;
  const samples = state.data.samples.translation_m;
  const sourceList = SOURCE_ORDER.map((source) => samples[source]);
  const [xMinimum, xMaximum] = seriesRange(sourceList, 0);
  const [zMinimum, zMaximum] = seriesRange(sourceList, 2);
  const toX = (value) => 4 + ((value - xMinimum) / (xMaximum - xMinimum)) * (width - 8);
  const toY = (value) => 4 + ((zMaximum - value) / (zMaximum - zMinimum)) * (height - 8);

  context.save();
  context.strokeStyle = "rgba(43, 61, 82, 0.12)";
  context.lineWidth = 1;
  for (let step = 1; step < 4; step += 1) {
    const x = (width * step) / 4;
    const y = (height * step) / 4;
    context.beginPath();
    context.moveTo(x, 0);
    context.lineTo(x, height);
    context.stroke();
    context.beginPath();
    context.moveTo(0, y);
    context.lineTo(width, y);
    context.stroke();
  }
  context.restore();

  function drawPath(source, endIndex, alpha, lineWidth) {
    context.save();
    context.strokeStyle = COLORS[source];
    context.globalAlpha = alpha;
    context.lineWidth = lineWidth;
    context.lineJoin = "round";
    context.lineCap = "round";
    context.beginPath();
    let active = false;
    for (let sample = 0; sample <= endIndex; sample += 1) {
      const vector = samples[source][sample];
      if (vector === null) {
        active = false;
        continue;
      }
      const x = toX(vector[0]);
      const y = toY(vector[2]);
      if (!active) {
        context.moveTo(x, y);
        active = true;
      } else {
        context.lineTo(x, y);
      }
    }
    context.stroke();
    context.restore();
  }

  for (const source of SOURCE_ORDER) {
    drawPath(source, samples[source].length - 1, 0.2, 1);
  }
  for (const source of SOURCE_ORDER) {
    drawPath(source, index, 0.95, source === "compensated" ? 1.7 : 1.35);
    const vector = samples[source][index];
    if (vector === null) {
      continue;
    }
    context.save();
    context.fillStyle = COLORS[source];
    context.strokeStyle = "#ffffff";
    context.lineWidth = 1.7;
    context.beginPath();
    context.arc(toX(vector[0]), toY(vector[2]), source === "compensated" ? 4.1 : 3.2, 0, Math.PI * 2);
    context.fill();
    context.stroke();
    context.restore();
  }

  context.save();
  context.fillStyle = "rgba(37, 51, 68, 0.62)";
  context.font = "8px 'Cascadia Code', monospace";
  context.fillText("X", width - 11, height - 5);
  context.fillText("Z", 5, 11);
  context.restore();
}

function drawErrorChart(canvas, metric, index) {
  const prepared = prepareCanvas(canvas);
  if (!prepared) {
    return;
  }
  const { context, width, height } = prepared;
  const series = state.errors[metric];
  const [minimum, maximum] = updateRangeForValues([
    series.raw_imu,
    series.compensated,
  ]);
  drawGuideLines(context, width, height, minimum, maximum, 4);
  for (const source of ["raw_imu", "compensated"]) {
    const values = series[source].map((value) => (value === null ? null : [value]));
    drawLineSeries(
      context,
      values,
      0,
      state.data.samples.time_s,
      width,
      height,
      minimum,
      maximum,
      COLORS[source],
      source === "compensated" ? 1.5 : 1.2,
      source === "raw_imu" ? 0.78 : 1,
    );
    drawCurrentDots(
      context,
      values,
      0,
      width,
      height,
      minimum,
      maximum,
      COLORS[source],
      index,
    );
  }
  drawPlayhead(context, width, height, state.currentTime);
}

function renderFrame() {
  if (!state.ready || !state.data) {
    return;
  }
  state.currentTime = currentDataTime();
  state.currentIndex = nearestIndex(state.currentTime);
  const sample = state.data.samples.frame[state.currentIndex];
  const labels = [
    dom.headerTime,
    dom.videoTime,
    dom.transportTime,
  ];
  for (const label of labels) {
    label.textContent = formatClock(state.currentTime);
  }
  dom.videoFrame.textContent = String(sample);
  dom.transportDuration.textContent = formatClock(state.data.timing.end_s);
  const duration = Number.isFinite(dom.previewVideo.duration)
    ? dom.previewVideo.duration
    : state.data.video.duration_s;
  const progress = duration > 0 ? clamp(dom.previewVideo.currentTime / duration, 0, 1) : 0;
  dom.timeline.value = String(Math.round(progress * 1000));
  dom.timeline.style.setProperty("--timeline-progress", `${progress * 100}%`);
  renderReadouts(state.currentIndex);
  drawMotionChannels(state.currentIndex);
  if (DIAGNOSTICS_ENABLED) {
    drawPathChart(state.currentIndex);
    drawErrorChart(dom.translationErrorChart, "translation", state.currentIndex);
    drawErrorChart(dom.rotationErrorChart, "rotation", state.currentIndex);
  }
}

function requestRender() {
  if (state.renderPending) {
    return;
  }
  state.renderPending = true;
  window.requestAnimationFrame(() => {
    state.renderPending = false;
    renderFrame();
  });
}

function animationTick() {
  state.animationFrame = 0;
  if (dom.previewVideo.paused || dom.previewVideo.ended) {
    return;
  }
  requestRender();
  state.animationFrame = window.requestAnimationFrame(animationTick);
}

function startAnimationTicks() {
  if (!state.animationFrame) {
    state.animationFrame = window.requestAnimationFrame(animationTick);
  }
}

function updateVideoSpec() {
  dom.videoSpec.textContent =
    `${state.data.video.width}×${state.data.video.height} / ` +
    `${state.data.video.fps.toFixed(2)} FPS`;
}

function bindControls() {
  dom.playPause.addEventListener("click", togglePlayback);
  dom.stepBack.addEventListener("click", () => seekToSample(state.currentIndex - 1));
  dom.stepForward.addEventListener("click", () => seekToSample(state.currentIndex + 1));
  dom.timeline.addEventListener("input", () => {
    const duration = Number.isFinite(dom.previewVideo.duration)
      ? dom.previewVideo.duration
      : state.data.video.duration_s;
    dom.previewVideo.currentTime = (Number(dom.timeline.value) / 1000) * duration;
    requestRender();
  });
  dom.playbackSpeed.addEventListener("change", () => {
    dom.previewVideo.playbackRate = Number(dom.playbackSpeed.value);
  });
  dom.previewVideo.addEventListener("play", () => {
    updatePlaybackState();
    startAnimationTicks();
  });
  dom.previewVideo.addEventListener("pause", () => {
    updatePlaybackState();
    requestRender();
  });
  dom.previewVideo.addEventListener("seeked", requestRender);
  dom.previewVideo.addEventListener("timeupdate", requestRender);
  dom.previewVideo.addEventListener("loadeddata", hideLoading);
  dom.previewVideo.addEventListener("error", () => {
    hideLoading();
    const error = dom.previewVideo.error;
    const detail = error && error.message ? `: ${error.message}` : "";
    showError(`The preview video could not be decoded${detail}`);
  });

  document.addEventListener("keydown", (event) => {
    const target = event.target;
    if (
      target instanceof HTMLInputElement ||
      target instanceof HTMLSelectElement ||
      target instanceof HTMLButtonElement
    ) {
      return;
    }
    if (event.code === "Space") {
      event.preventDefault();
      void togglePlayback();
    } else if (event.code === "ArrowLeft") {
      event.preventDefault();
      seekToSample(state.currentIndex - 1);
    } else if (event.code === "ArrowRight") {
      event.preventDefault();
      seekToSample(state.currentIndex + 1);
    }
  });

  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(requestRender);
    document.querySelectorAll(".channel").forEach((channel) => observer.observe(channel));
  }
  window.addEventListener("resize", requestRender);
}

function hideLoading() {
  dom.loadingScreen.classList.add("is-hidden");
  dom.appShell.classList.add("is-ready");
  dom.appShell.setAttribute("aria-hidden", "false");
}

async function boot() {
  cacheDom();
  try {
    const response = await fetch("/api/session", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`session API returned ${response.status}`);
    }
    state.data = await response.json();
    state.ready = true;
    dom.recordingName.textContent = state.data.recording;
    setSourceLabels();
    updateVideoSpec();
    dom.transportDuration.textContent = formatClock(state.data.timing.end_s);
    dom.previewVideo.src = state.data.video.url;
    dom.previewVideo.loop = true;
    dom.previewVideo.playbackRate = Number(dom.playbackSpeed.value);
    buildErrorSeries();
    bindControls();
    updatePlaybackState();
    requestRender();
    for (const notice of state.data.notices || []) {
      console.info(`[GrassVIO visualization] ${notice}`);
    }
  } catch (error) {
    hideLoading();
    showError(`Unable to load analysis data: ${error.message || error}`);
  }
}

void boot();
