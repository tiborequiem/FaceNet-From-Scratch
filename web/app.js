"use strict";

const IMG_SIZE = 64;
const PIXELS = IMG_SIZE * IMG_SIZE;

const STATE = {
  boot: null,
  faces: {},        // { train: Uint8Array, val: Uint8Array, test: Uint8Array }
  activeTab: "pca",
  split: "val",
  selectedIdx: 0,
  k: 50,
  eigenMode: "polarity", // "polarity" | "gray"
  selectedEigenIdx: 0,
  reconTimer: null,
  lastZTop16: new Array(16).fill(0),

  // Morph studio state
  morphZ: new Array(12).fill(0),
  morphBaseRest: null, // residual beyond top 12 if loaded from a real face
  morphSliders: [],

  // Latent scatter state
  latentX: 0,
  latentY: 1,

  // NN lab state
  nnResult: null,
  nnTrainedOnce: false,
  testFilter: "all",
  selectedTestIdx: 0,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

/* ==================== HELPERS & STATUS ==================== */
function setStatus(text, mode = "ready") {
  const pill = $("#engine-status");
  if (!pill) return;
  pill.classList.remove("is-ready", "is-busy");
  if (mode === "ready") pill.classList.add("is-ready");
  if (mode === "busy") pill.classList.add("is-busy");
  pill.querySelector("span:last-child").textContent = text;
}

function decodeBase64Bytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

function getFaceFloats(split, idx) {
  const buf = STATE.faces[split];
  const offset = idx * PIXELS;
  const arr = new Float32Array(PIXELS);
  for (let i = 0; i < PIXELS; i++) {
    arr[i] = buf[offset + i] / 255.0;
  }
  return arr;
}

function subjectColor(subId) {
  // Golden-angle hue distribution in calibrated brightness for dark slate
  const hue = (subId * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, 74%, 60%)`;
}

/* ==================== CANVAS RENDERERS (64x64) ==================== */
function drawGrayscale(canvas, data01) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(IMG_SIZE, IMG_SIZE);
  const d = img.data;
  for (let i = 0; i < PIXELS; i++) {
    const v = Math.max(0, Math.min(255, Math.round(data01[i] * 255)));
    const p = i * 4;
    d[p] = v;
    d[p + 1] = v;
    d[p + 2] = v;
    d[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawUint8Face(canvas, split, idx) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(IMG_SIZE, IMG_SIZE);
  const d = img.data;
  const buf = STATE.faces[split];
  const off = idx * PIXELS;
  for (let i = 0; i < PIXELS; i++) {
    const v = buf[off + i];
    const p = i * 4;
    d[p] = v;
    d[p + 1] = v;
    d[p + 2] = v;
    d[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawResidualHeat(canvas, orig01, recon01) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(IMG_SIZE, IMG_SIZE);
  const d = img.data;
  for (let i = 0; i < PIXELS; i++) {
    const diff = Math.min(1.0, Math.abs(orig01[i] - recon01[i]) * 5.0);
    // Dark charcoal -> Safelight Amber (#FF6B2B) -> Bright Bone (#FFF2E0)
    let r, g, b;
    if (diff < 0.55) {
      const t = diff / 0.55;
      r = Math.round(10 + t * 245);
      g = Math.round(12 + t * 95);
      b = Math.round(15 + t * 28);
    } else {
      const t = (diff - 0.55) / 0.45;
      r = 255;
      g = Math.round(107 + t * 140);
      b = Math.round(43 + t * 195);
    }
    const p = i * 4;
    d[p] = r;
    d[p + 1] = g;
    d[p + 2] = b;
    d[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawEigenface(canvas, vec, mode = "polarity") {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(IMG_SIZE, IMG_SIZE);
  const d = img.data;

  let maxAbs = 1e-8;
  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < PIXELS; i++) {
    const v = vec[i];
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }

  for (let i = 0; i < PIXELS; i++) {
    const p = i * 4;
    if (mode === "gray") {
      const norm = (vec[i] - minV) / Math.max(1e-8, maxV - minV);
      const c = Math.round(norm * 255);
      d[p] = c;
      d[p + 1] = c;
      d[p + 2] = c;
    } else {
      // Signed polarity: negative -> Cyan (#38BDF8), zero -> Slate (#14171D), positive -> Amber (#FF6B2B)
      const s = Math.max(-1, Math.min(1, vec[i] / (maxAbs * 0.72)));
      if (s >= 0) {
        d[p] = Math.round(20 + s * 235);
        d[p + 1] = Math.round(23 + s * 88);
        d[p + 2] = Math.round(29 + s * 14);
      } else {
        const a = -s;
        d[p] = Math.round(20 + a * 36);
        d[p + 1] = Math.round(23 + a * 166);
        d[p + 2] = Math.round(29 + a * 219);
      }
    }
    d[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

/* ==================== SVG METROLOGY CHART ENGINE ==================== */
function renderLineChart(container, config) {
  const {
    xValues,
    series,          // [{ label, color, y, sd?, dashed? }]
    xLabel = "",
    yLabel = "",
    yMin = null,
    yMax = null,
    logY = false,
    refLines = [],   // [{ axis: 'x'|'y', value, label, color }]
    height = 230,
    xFormatter = (v) => String(Math.round(v)),
    yFormatter = (v) => v.toFixed(2),
  } = config;

  const width = 540;
  const pad = { top: 14, right: 16, bottom: 36, left: 66 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;
  const clipId = `clip-${Math.random().toString(36).slice(2, 9)}`;

  const x0 = xValues[0];
  const x1 = xValues[xValues.length - 1];

  let minY = yMin !== null ? yMin : Infinity;
  let maxY = yMax !== null ? yMax : -Infinity;
  if (yMin === null || yMax === null) {
    for (const s of series) {
      for (let i = 0; i < s.y.length; i++) {
        const val = s.y[i];
        const sd = s.sd ? s.sd[i] : 0;
        if (yMin === null) minY = Math.min(minY, logY ? Math.max(1e-4, val - sd) : val - sd);
        if (yMax === null) maxY = Math.max(maxY, val + sd);
      }
    }
    if (minY === maxY) {
      minY -= 0.1;
      maxY += 0.1;
    }
    if (!logY && yMin === null) minY -= (maxY - minY) * 0.04;
    if (!logY && yMax === null) maxY += (maxY - minY) * 0.06;
  }
  if (logY) {
    minY = Math.max(1e-4, minY);
    maxY = Math.max(minY * 2, maxY);
  }

  const sx = (x) => pad.left + ((x - x0) / Math.max(1e-9, x1 - x0)) * pw;
  const sy = (y) => {
    if (logY) {
      const ly = Math.log10(Math.max(minY, y));
      const l0 = Math.log10(minY);
      const l1 = Math.log10(maxY);
      return pad.top + ph - ((ly - l0) / Math.max(1e-9, l1 - l0)) * ph;
    }
    return pad.top + ph - ((y - minY) / Math.max(1e-9, maxY - minY)) * ph;
  };

  let legendHtml = "";
  if (series.length > 1) {
    legendHtml = `<div class="chart-legend">` + series.map((s) => {
      const swatchStyle = s.dashed
        ? `border-top-color:${s.color}`
        : `background:${s.color}`;
      return `<span class="chart-legend-item"><span class="chart-legend-swatch${s.dashed ? " is-dashed" : ""}" style="${swatchStyle}"></span><span>${s.label}</span></span>`;
    }).join("") + `</div>`;
  }

  let svg = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<defs><clipPath id="${clipId}"><rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" /></clipPath></defs>`;

  // Grid & Y ticks
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const val = logY
      ? Math.pow(10, Math.log10(minY) + frac * (Math.log10(maxY) - Math.log10(minY)))
      : minY + frac * (maxY - minY);
    const py = sy(val);
    svg += `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${width - pad.right}" y2="${py.toFixed(1)}" stroke="#202630" stroke-width="1" />`;
    const lbl = logY ? (val < 0.01 ? val.toExponential(0) : val.toFixed(2)) : yFormatter(val);
    svg += `<text x="${pad.left - 7}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="#7b8494" font-family="JetBrains Mono, monospace" font-size="10">${lbl}</text>`;
  }

  // X ticks
  const xTicks = 5;
  for (let i = 0; i <= xTicks; i++) {
    const val = x0 + (i / xTicks) * (x1 - x0);
    const px = sx(val);
    svg += `<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${pad.top + ph}" stroke="#1a1f27" stroke-width="1" />`;
    svg += `<text x="${px.toFixed(1)}" y="${pad.top + ph + 15}" text-anchor="middle" fill="#7b8494" font-family="JetBrains Mono, monospace" font-size="10">${xFormatter(val)}</text>`;
  }

  // Axis border
  svg += `<rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="none" stroke="#2a313d" stroke-width="1" />`;

  // Axis labels
  if (xLabel) {
    svg += `<text x="${pad.left + pw / 2}" y="${height - 4}" text-anchor="middle" fill="#a1aab7" font-family="Fira Sans, sans-serif" font-size="11">${xLabel}</text>`;
  }
  if (yLabel) {
    svg += `<text x="14" y="${pad.top + ph / 2}" text-anchor="middle" transform="rotate(-90 14 ${pad.top + ph / 2})" fill="#a1aab7" font-family="Fira Sans, sans-serif" font-size="11">${yLabel}</text>`;
  }

  // Clipped plot layer
  svg += `<g clip-path="url(#${clipId})">`;

  // Reference lines
  for (const ref of refLines) {
    const c = ref.color || "#ff6b2b";
    if (ref.axis === "y") {
      const py = sy(ref.value);
      svg += `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${width - pad.right}" y2="${py.toFixed(1)}" stroke="${c}" stroke-width="1" stroke-dasharray="4 3" opacity="0.85" />`;
      if (ref.label) {
        const ly = py < pad.top + 16 ? py + 13 : py - 5;
        svg += `<rect x="${width - pad.right - (ref.label.length * 6.2 + 10)}" y="${(ly - 9).toFixed(1)}" width="${(ref.label.length * 6.2 + 8).toFixed(1)}" height="13" rx="2" fill="#090b0e" fill-opacity="0.85" />`;
        svg += `<text x="${width - pad.right - 5}" y="${ly.toFixed(1)}" text-anchor="end" fill="${c}" font-family="JetBrains Mono, monospace" font-size="9.5">${ref.label}</text>`;
      }
    } else {
      const px = sx(ref.value);
      svg += `<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${pad.top + ph}" stroke="${c}" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.9" />`;
      if (ref.label) {
        const lx = Math.min(width - pad.right - 46, px + 5);
        svg += `<rect x="${(lx - 2).toFixed(1)}" y="${pad.top + 3}" width="${(ref.label.length * 6.2 + 6).toFixed(1)}" height="13" rx="2" fill="#090b0e" fill-opacity="0.85" />`;
        svg += `<text x="${lx.toFixed(1)}" y="${pad.top + 13}" fill="${c}" font-family="JetBrains Mono, monospace" font-size="9.5">${ref.label}</text>`;
      }
    }
  }

  // SD Bands
  for (const s of series) {
    if (!s.sd) continue;
    let upper = [];
    let lower = [];
    for (let i = 0; i < xValues.length; i++) {
      const px = sx(xValues[i]).toFixed(1);
      const hi = Math.min(maxY, s.y[i] + s.sd[i]);
      const lo = logY ? Math.max(minY, s.y[i] - s.sd[i]) : Math.max(minY, s.y[i] - s.sd[i]);
      upper.push(`${px},${sy(hi).toFixed(1)}`);
      lower.unshift(`${px},${sy(lo).toFixed(1)}`);
    }
    svg += `<polygon points="${upper.concat(lower).join(" ")}" fill="${s.color}" opacity="0.14" />`;
  }

  // Lines
  for (const s of series) {
    const pts = [];
    for (let i = 0; i < xValues.length; i++) {
      pts.push(`${sx(xValues[i]).toFixed(1)},${sy(s.y[i]).toFixed(1)}`);
    }
    const dash = s.dashed ? ` stroke-dasharray="5 3"` : "";
    svg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.9}"${dash} stroke-linejoin="round" />`;
  }

  svg += `</g>`;

  // Interactive hover crosshair
  svg += `<line class="crosshair-line" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + ph}" stroke="#f1efea" stroke-width="1" stroke-dasharray="2 2" opacity="0" />`;
  svg += `<rect class="hit-area" x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="transparent" />`;
  svg += `</svg>`;

  container.innerHTML = legendHtml + svg + `<div class="chart-tooltip"></div>`;
  const svgEl = container.querySelector("svg");
  const hit = container.querySelector(".hit-area");
  const cross = container.querySelector(".crosshair-line");
  const tip = container.querySelector(".chart-tooltip");

  hit.addEventListener("mousemove", (e) => {
    const rect = svgEl.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const frac = Math.max(0, Math.min(1, (relX - pad.left) / pw));
    const idx = Math.round(frac * (xValues.length - 1));
    const xv = xValues[idx];
    const px = sx(xv);

    cross.setAttribute("x1", px.toFixed(1));
    cross.setAttribute("x2", px.toFixed(1));
    cross.setAttribute("opacity", "0.6");

    const lines = [`<div style="color:#a1aab7;margin-bottom:2px">x = ${xFormatter(xv)}</div>`];
    for (const s of series) {
      lines.push(`<div><span style="color:${s.color}">■</span> ${s.label}: <b>${yFormatter(s.y[idx])}</b></div>`);
    }
    tip.innerHTML = lines.join("");
    tip.style.display = "block";
    const box = container.getBoundingClientRect();
    const tx = Math.min(box.width - 170, Math.max(8, e.clientX - box.left + 12));
    const ty = Math.max(8, e.clientY - box.top - 24);
    tip.style.left = `${tx}px`;
    tip.style.top = `${ty}px`;
  });

  hit.addEventListener("mouseleave", () => {
    cross.setAttribute("opacity", "0");
    tip.style.display = "none";
  });
}

/* ==================== TAB 1: PCA & EIGENFACES ==================== */
function populateContactGrid() {
  const grid = $("#pca-contact-grid");
  const split = STATE.split;
  const labels = STATE.boot.labels[split];
  grid.innerHTML = "";

  const frag = document.createDocumentFragment();
  for (let i = 0; i < labels.length; i++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "thumb-btn" + (i === STATE.selectedIdx ? " is-selected" : "");
    btn.dataset.idx = String(i);
    btn.title = `${split.toUpperCase()} #${i} · Subject ${labels[i]}`;

    const cvs = document.createElement("canvas");
    cvs.width = IMG_SIZE;
    cvs.height = IMG_SIZE;
    drawUint8Face(cvs, split, i);

    const tag = document.createElement("span");
    tag.className = "thumb-tag";
    tag.textContent = `S${labels[i]}`;

    btn.appendChild(cvs);
    btn.appendChild(tag);
    btn.addEventListener("click", () => selectFace(i));
    frag.appendChild(btn);
  }
  grid.appendChild(frag);
}

function selectFace(idx) {
  STATE.selectedIdx = idx;
  $$("#pca-contact-grid .thumb-btn").forEach((el) => {
    el.classList.toggle("is-selected", Number(el.dataset.idx) === idx);
  });
  $$("#featured-chips .chip").forEach((el) => {
    el.classList.toggle("is-active", STATE.split === "val" && Number(el.dataset.idx) === idx);
  });
  updateReconstruction();
}

async function updateReconstruction() {
  const split = STATE.split;
  const idx = STATE.selectedIdx;
  const k = STATE.k;

  const origFloats = getFaceFloats(split, idx);
  drawGrayscale($("#canvas-orig"), origFloats);

  const subId = STATE.boot.labels[split][idx];
  $("#recon-subject-caption").textContent = `Subject ${subId} · ${split.toUpperCase()} specimen #${idx}`;
  $("#recon-k-tag").textContent = `k = ${k}`;
  $("#k-slider-val").textContent = `k = ${k}`;

  try {
    const res = await fetch(`/api/reconstruct?split=${encodeURIComponent(split)}&idx=${idx}&k=${k}`);
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    STATE.lastZTop16 = data.z_top16;
    const reconArr = new Float32Array(data.recon);
    drawGrayscale($("#canvas-recon"), reconArr);
    drawResidualHeat($("#canvas-residual"), origFloats, reconArr);

    $("#tel-mse").textContent = data.mse.toFixed(5);
    $("#tel-val-mse").textContent = data.val_mse.toFixed(5);
    $("#tel-psnr").textContent = `${data.psnr_db.toFixed(2)} dB`;
    $("#tel-var").textContent = `${data.cum_var_pct.toFixed(2)}%`;
    $("#tel-comp").textContent = `${data.compression_ratio.toFixed(1)}×`;

    updateEigenInspector(STATE.selectedEigenIdx);
    renderPCACharts();
  } catch (err) {
    setStatus("RECON ERROR", "busy");
  }
}

function renderEigenGrid() {
  const grid = $("#eigen-grid");
  const eigens = STATE.boot.pca.top_eigenfaces;
  grid.innerHTML = "";
  const frag = document.createDocumentFragment();

  for (let i = 0; i < eigens.length; i++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "eigen-tile" + (i === STATE.selectedEigenIdx ? " is-selected" : "");
    btn.dataset.eidx = String(i);

    const cvs = document.createElement("canvas");
    cvs.width = IMG_SIZE;
    cvs.height = IMG_SIZE;
    drawEigenface(cvs, eigens[i], STATE.eigenMode);

    const lbl = document.createElement("span");
    lbl.textContent = `PC ${i + 1}`;
    btn.appendChild(cvs);
    btn.appendChild(lbl);

    btn.addEventListener("click", () => {
      STATE.selectedEigenIdx = i;
      $$(".eigen-tile").forEach((t) => t.classList.toggle("is-selected", Number(t.dataset.eidx) === i));
      updateEigenInspector(i);
    });
    frag.appendChild(btn);
  }
  grid.appendChild(frag);
  updateEigenInspector(STATE.selectedEigenIdx);
}

function updateEigenInspector(i) {
  const pca = STATE.boot.pca;
  drawEigenface($("#canvas-eigen-focus"), pca.top_eigenfaces[i], STATE.eigenMode);
  $("#eigen-focus-title").textContent = `Eigenface PC ${i + 1}`;
  $("#eigen-focus-evr").textContent = `${(pca.evr[i] * 100).toFixed(2)}%`;
  $("#eigen-focus-cum").textContent = `${(pca.cum_var_ratio[i] * 100).toFixed(2)}%`;
  $("#eigen-focus-sv").textContent = pca.singular_values[i].toFixed(3);
  const coeff = i < STATE.lastZTop16.length ? STATE.lastZTop16[i].toFixed(3) : "—";
  $("#eigen-focus-coeff").textContent = coeff;
}

function renderPCACharts() {
  const pca = STATE.boot.pca;
  const maxK = pca.max_k;
  const ks = Array.from({ length: maxK }, (_, i) => i + 1);
  const cumPct = pca.cum_var_ratio.slice(0, maxK).map((v) => v * 100);
  const evrPct = pca.evr.slice(0, maxK).map((v) => Math.max(1e-4, v * 100));

  renderLineChart($("#chart-cum-var"), {
    xValues: ks,
    series: [{ label: "Cumulative Variance", color: "#38bdf8", y: cumPct }],
    xLabel: "Components (k)",
    yLabel: "Variance (%)",
    yMin: 0,
    yMax: 103,
    refLines: [
      { axis: "y", value: 95, label: "95% threshold", color: "#ff6b2b" },
      { axis: "x", value: STATE.k, label: `k=${STATE.k}`, color: "#34d399" },
    ],
    yFormatter: (v) => `${v.toFixed(1)}%`,
  });

  renderLineChart($("#chart-spectrum"), {
    xValues: ks,
    series: [{ label: "Explained Variance %", color: "#34d399", y: evrPct }],
    xLabel: "Component Index",
    yLabel: "Variance % (log)",
    logY: true,
    refLines: [
      { axis: "x", value: pca.k_95, label: `k₉₅=${pca.k_95}`, color: "#ff6b2b" },
      { axis: "x", value: STATE.k, label: `k=${STATE.k}`, color: "#38bdf8" },
    ],
    yFormatter: (v) => `${v.toFixed(3)}%`,
  });
}

/* ==================== TAB 2: LATENT & MORPH STUDIO ==================== */
function initMorphStudio() {
  const slidersHost = $("#morph-sliders");
  slidersHost.innerHTML = "";
  STATE.morphSliders = [];

  for (let i = 0; i < 12; i++) {
    const wrap = document.createElement("div");
    wrap.className = "pc-slider-item";

    const top = document.createElement("div");
    top.className = "pc-slider-top";
    const lbl = document.createElement("span");
    lbl.innerHTML = `PC ${i + 1} <span class="dim mono">(${(STATE.boot.pca.evr[i] * 100).toFixed(1)}%)</span>`;
    const valEl = document.createElement("span");
    valEl.className = "mono accent";
    valEl.textContent = "0.00";
    top.appendChild(lbl);
    top.appendChild(valEl);

    const rng = document.createElement("input");
    rng.type = "range";
    rng.className = "range-input";
    const span = Math.max(4, Math.round(STATE.boot.pca.singular_values[i] * 0.28));
    rng.min = String(-span);
    rng.max = String(span);
    rng.step = "0.05";
    rng.value = "0";

    rng.addEventListener("input", () => {
      STATE.morphZ[i] = parseFloat(rng.value);
      valEl.textContent = STATE.morphZ[i].toFixed(2);
      renderMorphFace();
    });

    wrap.appendChild(top);
    wrap.appendChild(rng);
    slidersHost.appendChild(wrap);
    STATE.morphSliders.push({ rng, valEl });
  }

  // Populate Subject A / B blend selectors (using val split 0..79)
  const selA = $("#blend-a-select");
  const selB = $("#blend-b-select");
  selA.innerHTML = "";
  selB.innerHTML = "";
  const valLabels = STATE.boot.labels.val;
  valLabels.forEach((sub, idx) => {
    const optA = new Option(`Val #${idx} (S${sub})`, String(idx));
    const optB = new Option(`Val #${idx} (S${sub})`, String(idx));
    selA.appendChild(optA);
    selB.appendChild(optB);
  });
  selA.value = "0";
  selB.value = "18";

  const onBlendChange = () => applyBlend();
  selA.addEventListener("change", onBlendChange);
  selB.addEventListener("change", onBlendChange);
  $("#blend-slider").addEventListener("input", onBlendChange);

  $("#btn-morph-mean").addEventListener("click", () => {
    STATE.morphBaseRest = null;
    setMorphVector(new Array(12).fill(0));
  });

  $("#btn-morph-random").addEventListener("click", () => {
    STATE.morphBaseRest = null;
    const z = STATE.morphSliders.map(({ rng }) => {
      const bound = parseFloat(rng.max) * 0.65;
      return (Math.random() * 2 - 1) * bound;
    });
    setMorphVector(z);
  });

  $("#btn-morph-reset-subject").addEventListener("click", () => {
    $("#blend-slider").value = "0";
    applyBlend();
  });

  // Latent scatter axis selectors
  const xSel = $("#latent-x-pc");
  const ySel = $("#latent-y-pc");
  for (let i = 0; i < 6; i++) {
    xSel.appendChild(new Option(`PC ${i + 1}`, String(i)));
    ySel.appendChild(new Option(`PC ${i + 1}`, String(i)));
  }
  xSel.value = "0";
  ySel.value = "1";
  xSel.addEventListener("change", () => {
    STATE.latentX = Number(xSel.value);
    renderLatentScatter();
  });
  ySel.addEventListener("change", () => {
    STATE.latentY = Number(ySel.value);
    renderLatentScatter();
  });

  applyBlend();
  renderLatentScatter();
}

function getPC12ForFace(split, idx) {
  const x = getFaceFloats(split, idx);
  const mean = STATE.boot.pca.mean_face;
  const eigens = STATE.boot.pca.top_eigenfaces;
  const z = new Array(12).fill(0);
  for (let k = 0; k < 12; k++) {
    let dot = 0;
    const u = eigens[k];
    for (let p = 0; p < PIXELS; p++) {
      dot += (x[p] - mean[p]) * u[p];
    }
    z[k] = dot;
  }
  return z;
}

function setMorphVector(z) {
  for (let i = 0; i < 12; i++) {
    STATE.morphZ[i] = z[i];
    const { rng, valEl } = STATE.morphSliders[i];
    const min = parseFloat(rng.min);
    const max = parseFloat(rng.max);
    rng.value = String(Math.max(min, Math.min(max, z[i])));
    valEl.textContent = z[i].toFixed(2);
  }
  renderMorphFace();
}

function applyBlend() {
  const idxA = Number($("#blend-a-select").value);
  const idxB = Number($("#blend-b-select").value);
  const alpha = Number($("#blend-slider").value) / 100.0;
  $("#blend-alpha-val").textContent = `α = ${alpha.toFixed(2)}`;

  const zA = getPC12ForFace("val", idxA);
  const zB = getPC12ForFace("val", idxB);
  const zMix = zA.map((v, i) => (1 - alpha) * v + alpha * zB[i]);
  STATE.morphBaseRest = null;
  setMorphVector(zMix);
}

function renderMorphFace() {
  const mean = STATE.boot.pca.mean_face;
  const eigens = STATE.boot.pca.top_eigenfaces;
  const out = new Float32Array(PIXELS);
  for (let p = 0; p < PIXELS; p++) {
    out[p] = mean[p];
  }
  let normSq = 0;
  for (let k = 0; k < 12; k++) {
    const zk = STATE.morphZ[k];
    normSq += zk * zk;
    const u = eigens[k];
    for (let p = 0; p < PIXELS; p++) {
      out[p] += zk * u[p];
    }
  }
  drawGrayscale($("#canvas-morph-out"), out);
  $("#morph-norm-readout").textContent = `‖z‖ = ${Math.sqrt(normSq).toFixed(2)}`;
}

function renderLatentScatter() {
  const host = $("#chart-latent-scatter");
  const pts = STATE.boot.latent_points;
  const pxIdx = STATE.latentX;
  const pyIdx = STATE.latentY;

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const pt of pts) {
    const x = pt.pc[pxIdx];
    const y = pt.pc[pyIdx];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const padX = (maxX - minX) * 0.08 || 1;
  const padY = (maxY - minY) * 0.08 || 1;
  minX -= padX; maxX += padX;
  minY -= padY; maxY += padY;

  const w = 560, h = 380;
  const m = { top: 20, right: 20, bottom: 36, left: 46 };
  const pw = w - m.left - m.right;
  const ph = h - m.top - m.bottom;

  const sx = (v) => m.left + ((v - minX) / (maxX - minX)) * pw;
  const sy = (v) => m.top + ph - ((v - minY) / (maxY - minY)) * ph;

  let svg = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  // Zero axes
  if (minX < 0 && maxX > 0) {
    const zx = sx(0);
    svg += `<line x1="${zx.toFixed(1)}" y1="${m.top}" x2="${zx.toFixed(1)}" y2="${m.top + ph}" stroke="#2b3340" stroke-dasharray="3 3" />`;
  }
  if (minY < 0 && maxY > 0) {
    const zy = sy(0);
    svg += `<line x1="${m.left}" y1="${zy.toFixed(1)}" x2="${w - m.right}" y2="${zy.toFixed(1)}" stroke="#2b3340" stroke-dasharray="3 3" />`;
  }
  svg += `<rect x="${m.left}" y="${m.top}" width="${pw}" height="${ph}" fill="none" stroke="#2a313d" />`;
  svg += `<text x="${m.left + pw / 2}" y="${h - 8}" text-anchor="middle" fill="#a1aab7" font-family="Fira Sans, sans-serif" font-size="11">Principal Component ${pxIdx + 1}</text>`;
  svg += `<text x="14" y="${m.top + ph / 2}" text-anchor="middle" transform="rotate(-90 14 ${m.top + ph / 2})" fill="#a1aab7" font-family="Fira Sans, sans-serif" font-size="11">Principal Component ${pyIdx + 1}</text>`;

  for (let i = 0; i < pts.length; i++) {
    const pt = pts[i];
    const cx = sx(pt.pc[pxIdx]).toFixed(1);
    const cy = sy(pt.pc[pyIdx]).toFixed(1);
    const col = subjectColor(pt.subject);
    svg += `<circle class="latent-pt" data-pidx="${i}" cx="${cx}" cy="${cy}" r="3.6" fill="${col}" fill-opacity="0.82" stroke="#090b0e" stroke-width="0.7" style="cursor:pointer" />`;
  }
  svg += `</svg>`;
  host.innerHTML = svg;

  host.querySelectorAll(".latent-pt").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const pt = pts[Number(el.dataset.pidx)];
      drawUint8Face($("#canvas-latent-hover"), pt.split, pt.idx);
      $("#latent-hover-sub").textContent = `Subject ${pt.subject} · ${pt.split.toUpperCase()} #${pt.idx}`;
      $("#latent-hover-coords").textContent = `PC${pxIdx + 1}=${pt.pc[pxIdx].toFixed(2)}, PC${pyIdx + 1}=${pt.pc[pyIdx].toFixed(2)}`;
      el.setAttribute("r", "6");
      el.setAttribute("stroke", "#f1efea");
      el.setAttribute("stroke-width", "1.5");
    });
    el.addEventListener("mouseleave", () => {
      el.setAttribute("r", "3.6");
      el.setAttribute("stroke", "#090b0e");
      el.setAttribute("stroke-width", "0.7");
    });
    el.addEventListener("click", () => {
      const pt = pts[Number(el.dataset.pidx)];
      const z = getPC12ForFace(pt.split, pt.idx);
      setMorphVector(z);
    });
  });
}

/* ==================== TAB 3: NEURAL NET LAB ==================== */
async function runGradCheck() {
  const out = $("#grad-check-output");
  const btn = $("#btn-grad-check");
  btn.disabled = true;
  out.innerHTML = `<span class="amber">Running centered finite-difference check...</span>`;
  try {
    const res = await fetch("/api/grad-check");
    const data = await res.json();
    let html = "";
    for (const key of ["0.0", "0.3"]) {
      const c = data.checks[key];
      const badge = c.passed ? `<span class="badge badge-pass">PASS</span>` : `<span class="badge badge-fail">FAIL</span>`;
      const maxErr = Math.max(...Object.values(c.errors));
      html += `<div class="grad-row"><span>dropout p=${key} (max rel err ${maxErr.toExponential(2)})</span>${badge}</div>`;
    }
    out.innerHTML = html;
  } catch (err) {
    out.innerHTML = `<span class="crimson">Gradient check failed: ${err.message}</span>`;
  } finally {
    btn.disabled = false;
  }
}

async function runNNTraining(e) {
  if (e) e.preventDefault();
  const btn = $("#btn-train-nn");
  const badge = $("#nn-runtime-badge");
  btn.disabled = true;
  badge.textContent = "Training...";
  setStatus("TRAINING MLP", "busy");

  const payload = {
    k: Number($("#nn-k").value),
    hidden_dim: Number($("#nn-h").value),
    dropout_p: Number($("#nn-dropout").value),
    lr: Number($("#nn-lr").value),
    beta: Number($("#nn-beta").value),
    batch_size: Number($("#nn-bs").value),
    epochs: Number($("#nn-epochs").value),
    seed: 42,
  };

  try {
    const resp = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    STATE.nnResult = data;
    STATE.nnTrainedOnce = true;

    const m = data.metrics;
    const c = data.config;
    $("#nn-arch-summary").textContent = `Architecture: ${c.k} → ${c.hidden_dim} (ReLU${c.dropout_p > 0 ? `, Dropout ${c.dropout_p}` : ""}) → 40 (Softmax)`;
    $("#nn-runtime-badge").textContent = `Trained in ${m.elapsed_sec.toFixed(2)}s · ${c.param_count.toLocaleString()} params`;

    $("#nn-met-tr-acc").textContent = `${(m.train_acc_final * 100).toFixed(1)}%`;
    $("#nn-met-va-acc").textContent = `${(m.val_acc_final * 100).toFixed(1)}%`;
    $("#nn-met-te-acc").textContent = `${(m.test_acc * 100).toFixed(1)}%`;
    $("#nn-met-te-loss").textContent = m.test_loss.toFixed(4);
    $("#nn-met-sparsity").textContent = `${(m.active_frac * 100).toFixed(1)}% active`;

    const epochs = Array.from({ length: c.epochs }, (_, i) => i + 1);
    renderLineChart($("#chart-nn-loss"), {
      xValues: epochs,
      series: [
        { label: "Train Loss", color: "#ff6b2b", y: data.history.train_loss },
        { label: "Val Loss", color: "#38bdf8", y: data.history.val_loss, dashed: true },
      ],
      xLabel: "Epoch",
      yLabel: "Cross-Entropy Loss",
      yMin: 0,
      yFormatter: (v) => v.toFixed(3),
    });

    renderLineChart($("#chart-nn-acc"), {
      xValues: epochs,
      series: [
        { label: "Train Acc", color: "#ff6b2b", y: data.history.train_acc.map((v) => v * 100) },
        { label: "Val Acc", color: "#38bdf8", y: data.history.val_acc.map((v) => v * 100), dashed: true },
      ],
      xLabel: "Epoch",
      yLabel: "Accuracy (%)",
      yMin: 0,
      yMax: 103,
      refLines: [{ axis: "y", value: m.test_acc * 100, label: `Test ${(m.test_acc * 100).toFixed(1)}%`, color: "#34d399" }],
      yFormatter: (v) => `${v.toFixed(1)}%`,
    });

    renderTestGallery();
    setStatus("READY", "ready");
  } catch (err) {
    badge.textContent = `Error: ${err.message}`;
    setStatus("ERROR", "busy");
  } finally {
    btn.disabled = false;
  }
}

function renderTestGallery() {
  if (!STATE.nnResult) return;
  const items = STATE.nnResult.test_items;
  const wrongCount = items.filter((t) => !t.correct).length;
  const correctCount = items.length - wrongCount;

  const filterBtns = $$("#test-filter-select .seg-btn");
  filterBtns[0].textContent = `All (${items.length})`;
  filterBtns[1].textContent = `Misclassified (${wrongCount})`;
  filterBtns[2].textContent = `Correct (${correctCount})`;

  const filtered = items.filter((item) => {
    if (STATE.testFilter === "wrong") return !item.correct;
    if (STATE.testFilter === "correct") return item.correct;
    return true;
  });

  const gallery = $("#nn-test-gallery");
  gallery.innerHTML = "";

  if (filtered.length === 0) {
    gallery.innerHTML = `<div class="dim" style="grid-column:1/-1;padding:24px;text-align:center;">No faces in this filter bucket.</div>`;
    return;
  }

  let hasSelected = filtered.some((x) => x.idx === STATE.selectedTestIdx);
  if (!hasSelected) STATE.selectedTestIdx = filtered[0].idx;

  const frag = document.createDocumentFragment();
  for (const item of filtered) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "test-tile" + (!item.correct ? " is-wrong" : "") + (item.idx === STATE.selectedTestIdx ? " is-selected" : "");
    btn.dataset.tidx = String(item.idx);
    btn.title = `Test #${item.idx} · True S${item.true_subject} · Pred S${item.pred_subject}`;

    const cvs = document.createElement("canvas");
    cvs.width = IMG_SIZE;
    cvs.height = IMG_SIZE;
    drawUint8Face(cvs, "test", item.idx);
    btn.appendChild(cvs);

    btn.addEventListener("click", () => {
      STATE.selectedTestIdx = item.idx;
      $$(".test-tile").forEach((t) => t.classList.toggle("is-selected", Number(t.dataset.tidx) === item.idx));
      renderTestDetail(item);
    });
    frag.appendChild(btn);
  }
  gallery.appendChild(frag);
  const activeItem = items.find((x) => x.idx === STATE.selectedTestIdx) || filtered[0];
  renderTestDetail(activeItem);
}

function renderTestDetail(item) {
  const host = $("#nn-pred-detail");
  const statusBadge = item.correct
    ? `<span class="badge badge-pass">MATCH</span>`
    : `<span class="badge badge-fail">MISCLASSIFIED</span>`;

  let barsHtml = "";
  for (const row of item.top5) {
    const pct = (row.prob * 100).toFixed(1);
    const isTrue = row.subject === item.true_subject;
    const fillClass = isTrue ? "is-true" : (!item.correct && row.subject === item.pred_subject ? "is-wrong" : "");
    barsHtml += `
      <div class="prob-row">
        <div class="prob-row-top mono">
          <span>Subject ${row.subject}${isTrue ? " (True)" : ""}</span>
          <span>${pct}%</span>
        </div>
        <div class="prob-track"><div class="prob-fill ${fillClass}" style="width:${Math.max(2, row.prob * 100)}%"></div></div>
      </div>
    `;
  }

  host.innerHTML = `
    <div class="pred-header">
      <div class="plate-frame plate-frame-sm"><canvas id="canvas-test-detail" width="64" height="64"></canvas></div>
      <div style="display:flex;flex-direction:column;gap:4px;">
        <div style="display:flex;align-items:center;gap:8px;">
          <span class="mono" style="font-weight:600;">Test #${item.idx}</span>
          ${statusBadge}
        </div>
        <div class="mono" style="font-size:12px;">True: <span class="emerald">Subject ${item.true_subject}</span></div>
        <div class="mono" style="font-size:12px;">Pred: <span class="${item.correct ? "emerald" : "crimson"}">Subject ${item.pred_subject}</span> (${(item.confidence * 100).toFixed(1)}%)</div>
      </div>
    </div>
    <div class="divider" style="margin:6px 0;"></div>
    <div class="field-label">Top-5 Softmax Probabilities</div>
    <div class="prob-bars">${barsHtml}</div>
  `;
  drawUint8Face($("#canvas-test-detail"), "test", item.idx);
}

/* ==================== TAB 4: EXPERIMENTS ARENA ==================== */
async function runExp1() {
  const btn = $("#btn-run-exp1");
  btn.disabled = true;
  btn.textContent = "Running 12 trains...";
  setStatus("EXP 1 RUNNING", "busy");

  try {
    const resp = await fetch("/api/experiments/optimizers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        lr: Number($("#exp1-lr").value),
        epochs: Number($("#exp1-epochs").value),
      }),
    });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    const epochs = Array.from({ length: data.epochs }, (_, i) => i + 1);
    const steps = Array.from({ length: data.series[0].step_loss_120.length }, (_, i) => i + 1);

    renderLineChart($("#chart-exp1-loss"), {
      xValues: epochs,
      series: data.series.map((s) => ({
        label: s.label.split(" ")[0],
        color: s.color,
        y: s.tr_loss_mean,
        sd: s.tr_loss_std,
      })),
      xLabel: "Epoch",
      yLabel: "Train Loss (log)",
      logY: true,
      yFormatter: (v) => v.toFixed(3),
    });

    renderLineChart($("#chart-exp1-bump"), {
      xValues: steps,
      series: data.series.map((s) => ({
        label: s.label.split(" ")[0],
        color: s.color,
        y: s.step_loss_120,
        width: s.batch_size === 1 ? 1.3 : 2.0,
      })),
      xLabel: "Gradient Update Step",
      yLabel: "Batch Loss",
      yFormatter: (v) => v.toFixed(3),
    });

    renderLineChart($("#chart-exp1-acc"), {
      xValues: epochs,
      series: data.series.map((s) => ({
        label: s.label.split(" ")[0],
        color: s.color,
        y: s.va_acc_mean,
        sd: s.va_acc_std,
      })),
      xLabel: "Epoch",
      yLabel: "Val Accuracy (%)",
      yMin: 0,
      yMax: 103,
      yFormatter: (v) => `${v.toFixed(1)}%`,
    });

    const tbody = $("#table-exp1 tbody");
    tbody.innerHTML = data.series.map((s) => {
      const m = s.summary;
      return `
        <tr>
          <td style="font-family:var(--font-sans)"><span class="series-dot" style="background:${s.color}"></span>${s.label}</td>
          <td>${m.final_tr_loss_mean.toFixed(4)} ± ${m.final_tr_loss_std.toFixed(4)}</td>
          <td>${m.val_acc_mean.toFixed(1)}% ± ${m.val_acc_std.toFixed(1)}</td>
          <td>${m.test_acc_mean.toFixed(1)}% ± ${m.test_acc_std.toFixed(1)}</td>
          <td>${m.bumpiness.toFixed(4)}</td>
        </tr>
      `;
    }).join("");

    setStatus("READY", "ready");
  } catch (err) {
    setStatus("EXP 1 ERROR", "busy");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 3-Seed Suite";
  }
}

async function runExp2() {
  const btn = $("#btn-run-exp2");
  btn.disabled = true;
  btn.textContent = "Running 9 trains...";
  setStatus("EXP 2 RUNNING", "busy");

  try {
    const resp = await fetch("/api/experiments/dropout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        hidden_dim: Number($("#exp2-h").value),
        lr: Number($("#exp2-lr").value),
        epochs: Number($("#exp2-epochs").value),
      }),
    });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    const epochs = Array.from({ length: data.epochs }, (_, i) => i + 1);

    const tvSeries = [];
    for (const s of data.series) {
      tvSeries.push({ label: `Tr p=${s.p}`, color: s.color, y: s.tr_acc_mean });
      tvSeries.push({ label: `Va p=${s.p}`, color: s.color, y: s.va_acc_mean, dashed: true });
    }
    renderLineChart($("#chart-exp2-tv"), {
      xValues: epochs,
      series: tvSeries,
      xLabel: "Epoch",
      yLabel: "Accuracy (%)",
      yMin: 0,
      yMax: 103,
      yFormatter: (v) => `${v.toFixed(1)}%`,
    });

    renderLineChart($("#chart-exp2-gap"), {
      xValues: epochs,
      series: data.series.map((s) => ({
        label: `p=${s.p}`,
        color: s.color,
        y: s.gap_mean,
        sd: s.gap_std,
      })),
      xLabel: "Epoch",
      yLabel: "Train − Val (%)",
      yFormatter: (v) => `${v.toFixed(1)}%`,
    });

    renderLineChart($("#chart-exp2-vloss"), {
      xValues: epochs,
      series: data.series.map((s) => ({
        label: `p=${s.p}`,
        color: s.color,
        y: s.val_loss_mean,
        sd: s.val_loss_std,
      })),
      xLabel: "Epoch",
      yLabel: "Val Loss",
      yFormatter: (v) => v.toFixed(3),
    });

    const tbody = $("#table-exp2 tbody");
    tbody.innerHTML = data.series.map((s) => {
      const m = s.summary;
      return `
        <tr>
          <td style="font-family:var(--font-sans)"><span class="series-dot" style="background:${s.color}"></span>p = ${s.p.toFixed(1)}</td>
          <td>${m.train_acc_mean.toFixed(1)}% ± ${m.train_acc_std.toFixed(1)}</td>
          <td>${m.val_acc_mean.toFixed(1)}% ± ${m.val_acc_std.toFixed(1)}</td>
          <td>${m.val_best_mean.toFixed(1)}% ± ${m.val_best_std.toFixed(1)}</td>
          <td>${m.gap_mean.toFixed(1)}% ± ${m.gap_std.toFixed(1)}</td>
          <td>${m.val_loss_mean.toFixed(4)} ± ${m.val_loss_std.toFixed(4)}</td>
          <td>${m.test_acc_mean.toFixed(1)}% ± ${m.test_acc_std.toFixed(1)}</td>
        </tr>
      `;
    }).join("");

    setStatus("READY", "ready");
  } catch (err) {
    setStatus("EXP 2 ERROR", "busy");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Dropout Suite";
  }
}

/* ==================== BOOTSTRAP & EVENT WIRING ==================== */
function switchTab(tabId) {
  STATE.activeTab = tabId;
  $$(".nav-tab").forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  $$(".view").forEach((v) => v.classList.toggle("is-active", v.id === `view-${tabId}`));

  if (tabId === "nn" && !STATE.nnTrainedOnce) {
    runNNTraining();
  }
}

function bindEvents() {
  $$(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Pixelated rendering toggle
  const applyPixelMode = () => {
    document.body.classList.toggle("is-pixelated", $("#pixelated-toggle").checked);
  };
  $("#pixelated-toggle").addEventListener("change", applyPixelMode);
  applyPixelMode();

  // Split selector
  $$("#pca-split-select .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.split = btn.dataset.split;
      STATE.selectedIdx = 0;
      $$("#pca-split-select .seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      populateContactGrid();
      selectFace(0);
    });
  });

  // Featured val chips
  $$("#featured-chips .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (STATE.split !== "val") {
        STATE.split = "val";
        $$("#pca-split-select .seg-btn").forEach((b) => b.classList.toggle("is-active", b.dataset.split === "val"));
        populateContactGrid();
      }
      selectFace(Number(chip.dataset.idx));
    });
  });

  // k Slider
  const kSlider = $("#k-slider");
  kSlider.addEventListener("input", () => {
    STATE.k = Number(kSlider.value);
    $("#k-slider-val").textContent = `k = ${STATE.k}`;
    $("#recon-k-tag").textContent = `k = ${STATE.k}`;
    clearTimeout(STATE.reconTimer);
    STATE.reconTimer = setTimeout(updateReconstruction, 40);
  });

  $$("[data-k-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.k = Number(btn.dataset.kPreset);
      kSlider.value = String(STATE.k);
      updateReconstruction();
    });
  });

  // Eigenface polarity/gray mode
  $$("#eigen-mode-select .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.eigenMode = btn.dataset.emode;
      $$("#eigen-mode-select .seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderEigenGrid();
    });
  });

  // NN sliders live readouts
  $("#nn-k").addEventListener("input", (e) => ($("#nn-k-val").textContent = e.target.value));
  $("#nn-h").addEventListener("input", (e) => ($("#nn-h-val").textContent = e.target.value));
  $("#nn-dropout").addEventListener("input", (e) => ($("#nn-dropout-val").textContent = Number(e.target.value).toFixed(2)));
  $("#nn-form").addEventListener("submit", runNNTraining);
  $("#btn-grad-check").addEventListener("click", runGradCheck);

  // Test filter
  $$("#test-filter-select .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.testFilter = btn.dataset.filter;
      $$("#test-filter-select .seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderTestGallery();
    });
  });

  // Experiments
  $("#btn-run-exp1").addEventListener("click", runExp1);
  $("#btn-run-exp2").addEventListener("click", runExp2);
}

async function boot() {
  setStatus("INITIALIZING", "busy");
  bindEvents();

  try {
    const resp = await fetch("/api/bootstrap");
    const bootData = await resp.json();
    STATE.boot = bootData;

    for (const splitName of ["train", "val", "test"]) {
      STATE.faces[splitName] = decodeBase64Bytes(bootData.faces_b64[splitName]);
    }

    const pca = bootData.pca;
    $("#k-slider").max = String(pca.max_k);
    $("#k-range-hint").textContent = `1 to ${pca.max_k} (rank of 240 centered train faces)`;
    $("#btn-k95-preset").dataset.kPreset = String(pca.k_95);
    $("#btn-k95-preset").textContent = `k₉₅=${pca.k_95}`;
    $("#nn-k").max = String(pca.max_k);
    $("#nn-k").value = String(pca.k_95);
    $("#nn-k-val").textContent = String(pca.k_95);

    $("#chk-evr").textContent = pca.sklearn_check.evr_diff.toExponential(2);
    $("#chk-sv").textContent = pca.sklearn_check.sv_diff.toExponential(2);
    $("#chk-rec").textContent = pca.sklearn_check.rec_diff_k50.toExponential(2);
    $("#chk-k95").textContent = `${pca.k_95} (${(pca.cum_var_ratio[pca.k_95 - 1] * 100).toFixed(2)}%)`;

    drawGrayscale($("#canvas-mean"), pca.mean_face);
    populateContactGrid();
    renderEigenGrid();
    initMorphStudio();
    await updateReconstruction();

    setStatus("READY", "ready");
  } catch (err) {
    setStatus("BOOT FAILED", "busy");
    console.error(err);
  }
}

document.addEventListener("DOMContentLoaded", boot);
