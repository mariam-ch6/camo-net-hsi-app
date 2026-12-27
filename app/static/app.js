/* Camouflage Net HSI – front end. Everything shown here comes from the API. */
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const pct = (v, d = 0) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const S = {
  info: null,
  base: "training",
  uploadName: null,
  nets: [],
  threshold: 0.6,
  view: "natural",
  mode: "inspect",
  netSize: 8,
  netStrength: 0.8,
  showTruth: true,
  result: null,
  maps: {},            // decoded Uint8Arrays per class
  sel: { row: 48, col: 61 },
  pixel: null,
  selDet: null,
  hiddenSeries: new Set(),
  exported: false,
  reqId: 0,
};

/* ---------------- API ---------------- */
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

function status(text, kind = "") {
  const el = $("#status");
  el.textContent = text;
  el.className = "pill status " + kind;
}

function decode(b64) {
  const bin = atob(b64);
  const a = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
  return a;
}

function hexRgb(h) {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/* ---------------- Drawing ---------------- */
function paint(canvas, H, W, fn) {
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(W, H);
  for (let i = 0; i < H * W; i++) {
    const [r, g, b] = fn(i);
    img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawInput() {
  const R = S.result; if (!R) return;
  const rgb = decode(R.images[S.view]);
  paint($("#input-canvas"), R.height, R.width, (i) => [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]]);
}

function drawMaps() {
  const R = S.result, C = S.info.classes, wrap = $("#maps");
  wrap.innerHTML = "";
  C.forEach((name) => {
    const col = S.info.colors[name];
    const [cr, cg, cb] = hexRgb(col);
    const d = document.createElement("div");
    d.className = "map";
    d.innerHTML = `<canvas title="${name}"></canvas><div class="cap"><b><i class="sw" style="background:${col}"></i>${name}</b><span>avg ${pct(R.scene_avg[name])}</span></div>`;
    wrap.appendChild(d);
    const m = S.maps[name];
    const bg = [247, 249, 251];
    paint(d.querySelector("canvas"), R.height, R.width, (i) => {
      const t = m[i] / 255;
      return [bg[0] + (cr - bg[0]) * t, bg[1] + (cg - bg[1]) * t, bg[2] + (cb - bg[2]) * t];
    });
    hookCanvas(d.querySelector("canvas"));
  });
}

function drawDetect() {
  const R = S.result;
  const gray = decode(R.images.gray), net = S.maps.Net;
  paint($("#detect-canvas"), R.height, R.width, (i) => {
    const g = 70 + gray[i] * 0.55;
    const base = [g * 1.02, g * 0.98, g * 0.96];
    const v = net[i] / 255;
    const a = Math.max(0, Math.min(1, (v - 0.12) / 0.6));
    return [base[0] + (226 - base[0]) * a, base[1] + (48 - base[1]) * a, base[2] + (38 - base[2]) * a];
  });
}

function boxStyle([r0, c0, r1, c1], H, W) {
  return `left:${(c0 / W) * 100}%;top:${(r0 / H) * 100}%;width:${((c1 - c0 + 1) / W) * 100}%;height:${((r1 - r0 + 1) / H) * 100}%`;
}

function netBox(n, H, W) {
  const s = n.size;
  const r0 = Math.max(0, Math.min(H - 1, n.row - Math.floor(s / 2)));
  const c0 = Math.max(0, Math.min(W - 1, n.col - Math.floor(s / 2)));
  return [r0, c0, Math.min(H, r0 + s) - 1, Math.min(W, c0 + s) - 1];
}

function crossHTML(H, W) {
  return `<div class="ov-cross" style="left:${((S.sel.col + 0.5) / W) * 100}%;top:${((S.sel.row + 0.5) / H) * 100}%"></div>`;
}

function drawOverlays() {
  const R = S.result; if (!R) return;
  const H = R.height, W = R.width;
  let html = S.nets.map((n) => `<div class="ov-box user" style="${boxStyle(netBox(n, H, W), H, W)}" title="Your net"></div>`).join("");
  $("#input-overlay").innerHTML = html + crossHTML(H, W);

  html = "";
  if (S.showTruth) html += R.hidden_nets.map((h) => `<div class="ov-box truth" style="${boxStyle(h.box, H, W)}"></div>`).join("");
  R.detections.forEach((d, i) => {
    const [r0, c0] = d.box;
    html += `<div class="ov-box ov-det ${S.selDet === i ? "sel" : ""}" style="${boxStyle(d.box, H, W)}"></div>`;
    html += `<div class="ov-tag" style="left:${(c0 / W) * 100}%;top:${(r0 / H) * 100}%">${d.name}</div>`;
  });
  R.hidden_nets.filter((h) => h.found < 0.5).forEach((h) => {
    html += `<div class="ov-tag miss" style="left:${(h.box[1] / W) * 100}%;top:${(h.box[0] / H) * 100}%">Missed</div>`;
  });
  $("#detect-overlay").innerHTML = html + crossHTML(H, W);
}

/* ---------------- Bars ---------------- */
function stackHTML(p) {
  return S.info.classes.map((c) => `<div style="width:${(p[c] * 100).toFixed(2)}%;background:${S.info.colors[c]}" title="${c} ${pct(p[c], 1)}"></div>`).join("");
}
function sentence(p) {
  return S.info.classes
    .filter((c) => c !== "Net" || p[c] >= 0.005)
    .sort((a, b) => p[b] - p[a])
    .map((c) => `${pct(p[c])} ${c.toLowerCase()}`).join(", ");
}

function drawBars() {
  const R = S.result;
  $("#scene-bar-label").innerHTML = `Whole scene: <b>${sentence(R.scene_avg)}</b>`;
  $("#scene-bar").innerHTML = stackHTML(R.scene_avg);
  const P = S.pixel;
  if (!P) return;
  $("#pixel-bar-label").innerHTML = `Selected pixel (row ${P.row}, col ${P.col}): <b>${sentence(P.percent)}</b>`;
  $("#pixel-bar").innerHTML = stackHTML(P.percent);
  $("#pixel-true-label").innerHTML = P.true_percent ? `Known answer: ${sentence(P.true_percent)}` : "No known answer for this scene";
}

/* ---------------- Spectral chart ---------------- */
function niceMax(v) {
  const e = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * e >= v - 1e-9) return m * e;
  return 10 * e;
}

function drawSpectra() {
  const I = S.info, wl = I.wavelengths;
  const series = [
    { key: "Tree", label: "Real foliage", color: I.colors.Tree, data: I.signatures.Tree, w: 2.4 },
    { key: "Net", label: "Camouflage net", color: I.colors.Net, data: I.signatures.Net, w: 2.4, dash: "6 4" },
    { key: "Soil", label: "Soil", color: I.colors.Soil, data: I.signatures.Soil, w: 2 },
    { key: "Water", label: "Water", color: I.colors.Water, data: I.signatures.Water, w: 2 },
  ];
  if (S.pixel) series.push({ key: "Pixel", label: `Selected pixel (${S.pixel.row}, ${S.pixel.col})`, color: "#18202c", data: S.pixel.spectrum, w: 1.6 });
  const vis = series.filter((s) => !S.hiddenSeries.has(s.key));

  const Wd = 440, Hd = 270, m = { l: 38, r: 14, t: 26, b: 36 };
  const x0 = wl[0], x1 = wl[wl.length - 1];
  const ymax = niceMax(Math.max(0.05, ...vis.flatMap((s) => s.data)) * 1.05);
  const X = (v) => m.l + ((v - x0) / (x1 - x0)) * (Wd - m.l - m.r);
  const Y = (v) => Hd - m.b - (v / ymax) * (Hd - m.t - m.b);

  let g = "";
  const nDiv = [5, 4, 6, 3].find((n) => Math.abs((ymax / n) * 20 - Math.round((ymax / n) * 20)) < 1e-6) || 5;
  for (let k = 0; k <= nDiv; k++) {
    const v = (ymax * k) / nDiv;
    g += `<line x1="${m.l}" x2="${Wd - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#edf0f3"/>`;
    g += `<text x="${m.l - 7}" y="${Y(v) + 4}" font-size="10" fill="#7a8494" text-anchor="end">${+v.toFixed(2)}</text>`;
  }
  for (let t = Math.ceil(x0 / 100) * 100; t <= x1; t += 100) {
    g += `<text x="${X(t)}" y="${Hd - m.b + 15}" font-size="10" fill="#7a8494" text-anchor="middle">${t}</text>`;
  }
  g += `<text x="${(m.l + Wd - m.r) / 2}" y="${Hd - 4}" font-size="10.5" fill="#5d6877" text-anchor="middle">Wavelength (nm)</text>`;
  // red edge band
  const reA = 680, reB = 740;
  g += `<rect x="${X(reA)}" y="${m.t}" width="${X(reB) - X(reA)}" height="${Hd - m.t - m.b}" fill="#d63a2f" opacity=".08"/>`;
  g += `<text x="${(X(reA) + X(reB)) / 2}" y="${m.t - 8}" font-size="10.5" fill="#c0392b" font-weight="600" text-anchor="middle">red edge</text>`;
  // NIR gap annotation between foliage and net
  if (!S.hiddenSeries.has("Tree") && !S.hiddenSeries.has("Net")) {
    const gi = wl.findIndex((v) => v >= 840);
    const yT = Y(I.signatures.Tree[gi]), yN = Y(I.signatures.Net[gi]);
    g += `<line x1="${X(wl[gi])}" x2="${X(wl[gi])}" y1="${yT}" y2="${yN}" stroke="#18202c" stroke-width="1.2"/>`;
    const peak = Math.max(...I.signatures.Tree.slice(gi - 30));
    g += `<text x="${X(wl[gi]) + 6}" y="${Math.min(yT, Y(peak)) - 9}" font-size="10.5" font-weight="600" fill="#18202c" text-anchor="end">gap in near-infrared</text>`;
  }
  for (const s of vis) {
    const d = s.data.map((v, i) => `${i ? "L" : "M"}${X(wl[i]).toFixed(1)},${Y(v).toFixed(1)}`).join("");
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} stroke-linejoin="round"/>`;
  }
  g += `<line id="sp-hover" x1="0" x2="0" y1="${m.t}" y2="${Hd - m.b}" stroke="#18202c" stroke-width="1" opacity="0"/>`;
  g += `<rect id="sp-hit" x="${m.l}" y="${m.t}" width="${Wd - m.l - m.r}" height="${Hd - m.t - m.b}" fill="transparent"/>`;

  const box = $("#spectra-chart");
  box.innerHTML = `<svg viewBox="0 0 ${Wd} ${Hd}" xmlns="http://www.w3.org/2000/svg" font-family="Inter, Segoe UI, system-ui, sans-serif">${g}</svg>`;
  const svg = box.querySelector("svg"), hit = svg.querySelector("#sp-hit"), hv = svg.querySelector("#sp-hover");
  hit.addEventListener("mousemove", (e) => {
    const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const nm = x0 + ((p.x - m.l) / (Wd - m.l - m.r)) * (x1 - x0);
    let i = 0; while (i < wl.length - 1 && wl[i] < nm) i++;
    hv.setAttribute("x1", X(wl[i])); hv.setAttribute("x2", X(wl[i])); hv.setAttribute("opacity", ".35");
    tip(e, `<b>${wl[i].toFixed(0)} nm</b><br>` + vis.map((s) => `${s.label}: ${s.data[i].toFixed(3)}`).join("<br>"));
  });
  hit.addEventListener("mouseleave", () => { hv.setAttribute("opacity", "0"); tip(null); });

  $("#spectra-legend").innerHTML = series.map((s) =>
    `<button data-k="${s.key}" class="${S.hiddenSeries.has(s.key) ? "off" : ""}" title="Click to show or hide"><i class="${s.dash ? "dash" : ""} ${s.key === "Pixel" ? "thin" : ""}" style="border-color:${s.color}"></i>${s.label}</button>`).join("");
  $$("#spectra-legend button").forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.k;
    S.hiddenSeries.has(k) ? S.hiddenSeries.delete(k) : S.hiddenSeries.add(k);
    drawSpectra();
  }));
  const re = I.red_edge;
  $("#spectra-sub").textContent = `Real leaves jump ${re.Tree}× from red to near-infrared, the net only ${re.Net}×`;
}

/* ---------------- Training chart ---------------- */
function drawTraining() {
  const I = S.info, log = I.training_log, M = I.model;
  const box = $("#train-chart");
  if (!log.length) { box.innerHTML = `<p class="empty">No training log found in the notebook.</p>`; }
  else {
    const Wd = 400, Hd = 230, m = { l: 62, r: 22, t: 18, b: 40 };
    const E = log[0].of, ymax = niceMax(Math.max(...log.map((p) => p.loss)) * 1.15);
    const X = (e) => m.l + (e / E) * (Wd - m.l - m.r);
    const Y = (v) => Hd - m.b - (v / ymax) * (Hd - m.t - m.b);
    let g = "";
    for (let k = 0; k <= 4; k++) {
      const v = (ymax * k) / 4;
      g += `<line x1="${m.l}" x2="${Wd - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#edf0f3"/>`;
      g += `<text x="${m.l - 7}" y="${Y(v) + 4}" font-size="10" fill="#7a8494" text-anchor="end">${v.toFixed(4)}</text>`;
    }
    const step = E <= 40 ? 10 : Math.ceil(E / 4 / 10) * 10;
    for (let e = 0; e <= E; e += step) g += `<text x="${X(e)}" y="${Hd - m.b + 15}" font-size="10" fill="#7a8494" text-anchor="middle">${e}</text>`;
    g += `<text x="${(m.l + Wd - m.r) / 2}" y="${Hd - 4}" font-size="10.5" fill="#5d6877" text-anchor="middle">Epoch</text>`;
    g += `<text transform="translate(11 ${(m.t + Hd - m.b) / 2}) rotate(-90)" font-size="10.5" fill="#5d6877" text-anchor="middle">Loss</text>`;
    const pts = log.map((p) => [X(p.epoch), Y(p.loss)]);
    const line = pts.map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join("");
    g += `<path d="${line}L${pts[pts.length - 1][0]},${Y(0)}L${pts[0][0]},${Y(0)}Z" fill="#2f6db0" opacity=".08"/>`;
    g += `<path d="${line}" fill="none" stroke="#2f6db0" stroke-width="2.2"/>`;
    log.forEach((p, i) => {
      g += `<circle cx="${pts[i][0]}" cy="${pts[i][1]}" r="4" fill="#fff" stroke="#2f6db0" stroke-width="2"><title>Epoch ${p.epoch}: ${p.loss}</title></circle>`;
      g += `<text x="${pts[i][0]}" y="${pts[i][1] - 10}" font-size="10" fill="#18202c" text-anchor="middle" font-weight="${i === log.length - 1 ? 700 : 400}">${p.loss.toFixed(4)}</text>`;
    });
    box.innerHTML = `<svg viewBox="0 0 ${Wd} ${Hd}" xmlns="http://www.w3.org/2000/svg" font-family="Inter, Segoe UI, system-ui, sans-serif">${g}</svg>`;
    $("#train-sub").textContent = `Loss logged every 10 epochs in the notebook, from ${log[0].loss} to ${log[log.length - 1].loss}. Lower is better.`;
  }
  const rows = [
    ["Model", M.kind],
    ["Layers", M.layers.join(" → ")],
    ["Parameters", M.params.toLocaleString()],
    ["Loss", M.loss],
    ["Optimizer", M.optimizer],
    ["Batch size · Epochs", `${M.batch_size} · ${M.epochs}`],
  ];
  $("#model-kv").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");
}

/* ---------------- Detections ---------------- */
function detCards() {
  const R = S.result, list = $("#det-list");
  let html = "";
  R.detections.forEach((d, i) => {
    const level = d.mean_net >= 0.7 ? "" : d.mean_net >= 0.45 ? "mid" : "weak";
    const rest = d.rest[0];
    const re = Math.round((1 - d.red_edge_vs_tree) * 100);
    let tag = "";
    if (d.matches_hidden_net != null) {
      tag = d.matches_hidden_net >= 0.5
        ? `<span class="tag good">✓ A net was hidden here</span>`
        : `<span class="tag bad">✗ No net here: false alarm</span>`;
    }
    html += `<div class="det ${level} ${S.selDet === i ? "sel" : ""}" data-i="${i}">
      <div class="h"><b>${d.name}</b><span>${pct(d.mean_net)} net</span></div>
      About ${pct(d.mean_net)} of each pixel here is netting (peak ${pct(d.peak_net)}), the rest is mostly ${rest.name.toLowerCase()}.
      ${d.pixels} pixels. ${re > 0 ? `Red edge ${re}% weaker than real leaves.` : `Red edge as strong as real leaves.`}
      ${tag ? "<br>" + tag : ""}</div>`;
  });
  R.hidden_nets.filter((h) => h.found < 0.5).forEach((h) => {
    html += `<div class="det miss" data-box="${h.box.join(",")}">
      <div class="h"><b>Missed net</b><span>${pct(h.found)} found</span></div>
      A ${pct(h.strength)} net was hidden here${h.background ? ` on ${h.background.toLowerCase()}` : ""}, but the model only gave it ${pct(h.model_mean_net)} net on average.
      </div>`;
  });
  if (!html) {
    html = `<div class="empty">${R.metrics && R.metrics.hidden_net_pixels === 0
      ? "Nothing flagged, and no nets are hidden in this scene. Pick <b>Hide a net there</b> above and click the scene to test the model."
      : "Nothing flagged at this threshold. Try lowering it."}</div>`;
  }
  list.innerHTML = html;
  $$("#det-list .det").forEach((el) => el.addEventListener("click", () => {
    if (el.dataset.i != null) {
      const d = R.detections[+el.dataset.i];
      S.selDet = +el.dataset.i;
      selectPixel(d.center[0], d.center[1]);
    } else if (el.dataset.box) {
      const [r0, c0, r1, c1] = el.dataset.box.split(",").map(Number);
      S.selDet = null;
      selectPixel(Math.round((r0 + r1) / 2), Math.round((c0 + c1) / 2));
    }
  }));
}

/* ---------------- Accuracy ---------------- */
function drawAccuracy() {
  const R = S.result, M = R.metrics;
  const yours = S.nets.length;
  let sub;
  if (S.base === "training" && !yours) sub = "On the scene it trained on, so these scores are optimistic";
  else if (S.base === "training") sub = "Training scene plus your nets at new spots";
  else if (S.base === "clean") sub = yours ? "Nets at new spots the model never saw: a fair test" : "Original Samson, no nets: anything flagged is a false alarm";
  else sub = "Uploaded scene: only the nets you hide can be scored";
  $("#acc-sub").textContent = sub;
  $("#acc-title").textContent = S.base.startsWith("upload") ? "Accuracy on your scene" : "Accuracy on Samson";

  let tiles = "";
  if (M) {
    const t = (v, l, good) => `<div class="tile ${good == null ? "" : good ? "good" : "bad"}"><div class="v">${v}</div><div class="l">${l}</div></div>`;
    if (M.hidden_net_pixels > 0) tiles += t(pct(M.found), "of hidden net pixels found", M.found >= 0.7);
    else tiles += t("0", "nets hidden in this scene", null);
    tiles += t(pct(M.false_alarms, 1), "of normal pixels wrongly flagged", M.false_alarms <= 0.01);
    tiles += t(M.precision == null ? "–" : pct(M.precision), "of flagged pixels really were net", M.precision == null ? null : M.precision >= 0.8);
  }
  $("#metric-tiles").innerHTML = tiles;

  const hasErr = R.accuracy[0].rmse != null;
  let t = `<tr><th>Material</th>${hasErr ? "<th title='Typical gap between the predicted and the true percentage (root mean square)'>Typical error</th>" : ""}<th title="Angle between the model's learned spectrum and the true one. 0° = identical">Signature angle</th></tr>`;
  R.accuracy.forEach((a) => {
    t += `<tr><td><i class="sw" style="background:${S.info.colors[a.name]}"></i> ${a.name}</td>`;
    if (hasErr) t += `<td>±${(a.rmse * 100).toFixed(1)} pts</td>`;
    t += `<td class="${a.signature_angle > 10 ? "flag" : ""}">${a.signature_angle.toFixed(1)}°</td></tr>`;
  });
  $("#acc-table").innerHTML = t;

  const bad = R.accuracy.filter((a) => a.signature_angle > 10 && a.name !== "Net");
  let note = `Typical error is in percentage points per pixel. Signature angle compares the model's learned spectrum with the true one from the dataset (net: with the simulated net). Pixel rebuild error: ${R.rebuild_error_deg.toFixed(1)}°.`;
  if (bad.length) note += ` ${bad.map((a) => a.name).join(", ")} has a large angle: the rebuild half of the model got little weight in training, but its percentages are still accurate.`;
  $("#acc-note").textContent = note;
}

/* ---------------- Sidebar, callout, footer ---------------- */
function sceneLabel() {
  return S.base === "training" ? "Training scene" : S.base === "clean" ? "Clean Samson" : S.uploadName || "Uploaded scene";
}

function drawChrome() {
  const R = S.result, I = S.info;
  const builtIn = S.base === "training" ? 2 : 0;
  const yours = S.nets.length;
  $("#step1").textContent = sceneLabel();
  $("#step2").textContent = builtIn || yours
    ? [builtIn ? `${builtIn} from training` : "", yours ? `${yours} yours` : ""].filter(Boolean).join(" + ")
    : "none yet";
  $("#step3").textContent = R ? `${I.classes.length} materials per pixel` : "";
  $("#step4").textContent = R ? (R.detections.length ? `${R.detections.length} found` : "nothing found") : "";
  $("#step5").textContent = R && R.metrics && R.metrics.hidden_net_pixels
    ? `${pct(R.metrics.found)} found, ${pct(R.metrics.false_alarms, 1)} false`
    : R && R.metrics ? `${pct(R.metrics.false_alarms, 1)} false alarms` : "no answer key";
  $("#step6").textContent = S.exported ? "report saved" : "";
  const done = [!!R, builtIn + yours > 0, !!R, !!R, !!(R && R.metrics), S.exported];
  $$("#steps button").forEach((b, i) => b.classList.toggle("done", done[i]));

  const sc = I.scene;
  $("#scene-card").innerHTML = R && S.base.startsWith("upload")
    ? `<b>${esc(sceneLabel())}</b>${R.height} × ${R.width} pixels, ${sc.bands} bands. Treated as Samson bands (${sc.wavelength_min.toFixed(0)}–${sc.wavelength_max.toFixed(0)} nm).`
    : `<b>Samson scene</b>${sc.height} × ${sc.width} pixels, ${sc.bands} bands (${sc.wavelength_min.toFixed(0)}–${sc.wavelength_max.toFixed(0)} nm). The model reads all ${sc.bands} bands of each pixel.`;

  const nr = I.net_recipe;
  let c;
  if (S.base === "training" && !yours) {
    c = `<b>This is the exact scene the model was trained on.</b> Two simulated nets were blended into Samson, so the scores below are optimistic. Switch to <b>Clean Samson</b> and hide nets at new spots to see how it does on data it has never seen.`;
  } else if (S.base === "clean" && !yours) {
    c = `<b>Original Samson scene from Kaggle, with no nets.</b> Anything flagged is a false alarm. Choose <b>Hide a net there</b> and click the scene, or add random test nets.`;
  } else if (S.base.startsWith("upload")) {
    c = `<b>Your uploaded scene.</b> The model expects the same ${sc.bands} bands as Samson, scaled 0 to 1 (values above 1 are divided by the maximum). There is no answer key, so only nets you hide here can be scored.`;
  } else {
    c = `<b>You hid ${yours} test net${yours > 1 ? "s" : ""}.</b> The model never saw these spots during training, so this is a fair test. Each net is a mix: <i>pixel = (1 − strength) × original + strength × net spectrum</i>.`;
  }
  $("#callout").innerHTML = c;
  $("#callout").className = "callout" + (S.base === "training" && !yours ? " warn" : "");

  $("#foot-note").innerHTML = `Camouflage nets are simulated, as in the notebook: the real-leaf spectrum with its near-infrared cut to ${Math.round(nr.nir_kept * 100)}% from ${nr.nir_cut_from_nm.toFixed(0)} nm. Model: ${I.model.name}, ${I.model.params.toLocaleString()} parameters, running on your computer.`;

  $("#input-sub").textContent = S.view === "natural" ? "Natural colour: red, green and blue bands of the cube" : "Near-infrared shown as red: real leaves glow, netting looks dull";
  $("#input-foot").textContent = S.mode === "hide"
    ? `Click to hide a ${S.netSize}×${S.netSize} net at ${pct(S.netStrength)} strength. Click your net again to remove it.`
    : "Click any pixel to inspect its spectrum";
  $("#input-wrap").classList.toggle("hide-mode", S.mode === "hide");

  $$("#base-seg button").forEach((b) => b.classList.toggle("on", b.dataset.base === S.base || (b.dataset.base === "upload" && S.base.startsWith("upload"))));
  $$("#mode-seg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === S.mode));
  $$("#view-seg button").forEach((b) => b.classList.toggle("on", b.dataset.view === S.view));
  $("#random-btn").disabled = S.base.startsWith("upload");
}

/* ---------------- Tooltip + canvas hooks ---------------- */
function tip(e, html) {
  const t = $("#tooltip");
  if (!e) { t.classList.remove("on"); return; }
  t.innerHTML = html;
  t.classList.add("on");
  const x = Math.min(e.clientX + 14, window.innerWidth - t.offsetWidth - 8);
  const y = Math.min(e.clientY + 14, window.innerHeight - t.offsetHeight - 8);
  t.style.left = x + "px"; t.style.top = y + "px";
}

function cellAt(canvas, e) {
  const r = canvas.getBoundingClientRect(), R = S.result;
  const col = Math.floor(((e.clientX - r.left) / r.width) * R.width);
  const row = Math.floor(((e.clientY - r.top) / r.height) * R.height);
  return { row: Math.max(0, Math.min(R.height - 1, row)), col: Math.max(0, Math.min(R.width - 1, col)) };
}

function hookCanvas(canvas, onClick) {
  canvas.addEventListener("mousemove", (e) => {
    if (!S.result) return;
    const { row, col } = cellAt(canvas, e), i = row * S.result.width + col;
    const vals = S.info.classes.map((c) => `${c} ${Math.round((S.maps[c][i] / 255) * 100)}%`).join(" · ");
    tip(e, `<b>row ${row}, col ${col}</b><br>${vals}`);
  });
  canvas.addEventListener("mouseleave", () => tip(null));
  canvas.addEventListener("click", (e) => {
    if (!S.result) return;
    const c = cellAt(canvas, e);
    (onClick || ((c) => { S.selDet = null; selectPixel(c.row, c.col); }))(c);
  });
}

/* ---------------- Actions ---------------- */
let analyzeTimer = null;
function analyzeSoon(delay = 150) {
  clearTimeout(analyzeTimer);
  analyzeTimer = setTimeout(analyze, delay);
}

async function analyze() {
  const id = ++S.reqId;
  status("Running model…", "busy");
  try {
    const R = await api("/api/analyze", { base: S.base, nets: S.nets, threshold: S.threshold });
    if (id !== S.reqId) return;
    S.result = R;
    S.maps = Object.fromEntries(Object.entries(R.maps).map(([k, v]) => [k, decode(v)]));
    if (S.selDet != null && S.selDet >= R.detections.length) S.selDet = null;
    S.sel.row = Math.min(S.sel.row, R.height - 1); S.sel.col = Math.min(S.sel.col, R.width - 1);
    drawInput(); drawMaps(); drawDetect(); detCards(); drawAccuracy();
    await selectPixel(S.sel.row, S.sel.col, true);
    drawChrome();
    status("Model ready");
  } catch (err) {
    if (id === S.reqId) status("Error: " + err.message, "err");
  }
}

async function selectPixel(row, col, quiet) {
  S.sel = { row, col };
  drawOverlays();
  if (!quiet) detCards();
  try {
    S.pixel = await api(`/api/pixel?scene_id=${S.result.scene_id}&row=${row}&col=${col}`);
  } catch (err) {
    status("Error: " + err.message, "err");
    return;
  }
  drawBars(); drawSpectra();
}

function toggleNet({ row, col }) {
  const R = S.result;
  const hit = S.nets.findIndex((n) => {
    const [r0, c0, r1, c1] = netBox(n, R.height, R.width);
    return row >= r0 && row <= r1 && col >= c0 && col <= c1;
  });
  if (hit >= 0) S.nets.splice(hit, 1);
  else S.nets.push({ row, col, size: S.netSize, strength: S.netStrength });
  S.sel = { row, col };
  drawOverlays(); drawChrome();
  analyzeSoon(0);
}

function setBase(base) {
  if (base === S.base) return;
  S.base = base; S.nets = []; S.selDet = null; S.exported = false;
  if (base === "clean" && S.mode === "inspect") S.mode = "hide";
  drawChrome(); analyze();
}

async function doUpload(file) {
  status("Uploading…", "busy");
  try {
    const buf = await file.arrayBuffer();
    const r = await fetch(`/api/upload?filename=${encodeURIComponent(file.name)}`, { method: "POST", body: buf });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    S.uploadName = j.name; S.base = "upload:" + j.id; S.nets = []; S.selDet = null;
    S.sel = { row: Math.floor(j.height / 2), col: Math.floor(j.width / 2) };
    drawChrome(); analyze();
  } catch (err) {
    status("Upload failed: " + err.message, "err");
  }
}

/* ---------------- Export ---------------- */
function snapshot(srcCanvas, boxes, size = 420) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(srcCanvas, 0, 0, size, size);
  const R = S.result, sx = size / R.width, sy = size / R.height;
  for (const b of boxes || []) {
    const [r0, c0, r1, c1] = b.box;
    ctx.lineWidth = 2.5; ctx.strokeStyle = b.color || "#fff";
    ctx.setLineDash(b.dash ? [6, 4] : []);
    ctx.strokeRect(c0 * sx, r0 * sy, (c1 - c0 + 1) * sx, (r1 - r0 + 1) * sy);
    if (b.label) {
      ctx.setLineDash([]); ctx.font = "bold 13px sans-serif";
      const w = ctx.measureText(b.label).width + 10;
      ctx.fillStyle = b.tagColor || "#d63a2f";
      ctx.fillRect(c0 * sx, r0 * sy - 20, w, 18);
      ctx.fillStyle = "#fff"; ctx.fillText(b.label, c0 * sx + 5, r0 * sy - 6);
    }
  }
  return c.toDataURL("image/png");
}

function exportReport() {
  const R = S.result, I = S.info;
  if (!R) return;
  const when = new Date();
  const H = R.height, W = R.width;
  const userBoxes = S.nets.map((n) => ({ box: netBox(n, H, W), color: "#ffe08a", dash: true }));
  const detBoxes = R.detections.map((d) => ({ box: d.box, label: d.name }))
    .concat(R.hidden_nets.map((h) => ({ box: h.box, dash: true, color: "#ffffff", label: h.found < 0.5 ? "Missed" : null, tagColor: "#4b5563" })));
  const inputImg = snapshot($("#input-canvas"), userBoxes);
  const detImg = snapshot($("#detect-canvas"), detBoxes);
  const mapImgs = $$("#maps canvas").map((c, i) => `<figure><img src="${snapshot(c, [], 220)}"><figcaption><b>${I.classes[i]}</b> avg ${pct(R.scene_avg[I.classes[i]])}</figcaption></figure>`).join("");
  const M = R.metrics;
  const metricRows = M ? `
    <tr><td>Hidden net pixels</td><td>${M.hidden_net_pixels}</td></tr>
    <tr><td>Flagged pixels</td><td>${M.flagged_pixels}</td></tr>
    <tr><td>Net pixels found</td><td>${pct(M.found, 1)}</td></tr>
    <tr><td>Normal pixels wrongly flagged</td><td>${pct(M.false_alarms, 2)}</td></tr>
    <tr><td>Flags that were real nets</td><td>${pct(M.precision, 1)}</td></tr>` : `<tr><td colspan="2">No answer key for this scene.</td></tr>`;
  const detRows = R.detections.map((d) => `<tr><td>${d.name}</td><td>row ${d.center[0]}, col ${d.center[1]}</td><td>${d.pixels}</td><td>${pct(d.mean_net)}</td><td>${pct(d.peak_net)}</td><td>${d.rest[0].name}</td><td>${d.matches_hidden_net == null ? "–" : d.matches_hidden_net >= 0.5 ? "Real (hidden net)" : "False alarm"}</td></tr>`).join("")
    + R.hidden_nets.filter((h) => h.found < 0.5).map((h) => `<tr><td>Missed</td><td>rows ${h.box[0]}–${h.box[2]}, cols ${h.box[1]}–${h.box[3]}</td><td>–</td><td>${pct(h.model_mean_net)}</td><td>–</td><td>${h.background || "–"}</td><td>Hidden ${pct(h.strength)} net, ${pct(h.found)} found</td></tr>`).join("");
  const accRows = R.accuracy.map((a) => `<tr><td>${a.name}</td><td>${a.rmse == null ? "–" : "±" + (a.rmse * 100).toFixed(1) + " pts"}</td><td>${a.signature_angle.toFixed(1)}°</td><td>${pct(R.scene_avg[a.name], 1)}</td><td>${R.true_avg ? pct(R.true_avg[a.name], 1) : "–"}</td></tr>`).join("");
  const netsRows = S.nets.map((n, i) => `<tr><td>${i + 1}</td><td>row ${n.row}, col ${n.col}</td><td>${n.size}×${n.size}</td><td>${pct(n.strength)}</td></tr>`).join("");
  const svgSpec = $("#spectra-chart svg") ? $("#spectra-chart svg").outerHTML.replace(/<rect id="sp-hit"[^>]*\/>/, "") : "";
  const svgTrain = $("#train-chart svg") ? $("#train-chart svg").outerHTML : "";
  const data = { generated: when.toISOString(), scene: sceneLabel(), threshold: S.threshold, your_nets: S.nets,
    scene_avg: R.scene_avg, true_avg: R.true_avg, metrics: M, detections: R.detections, hidden_nets: R.hidden_nets,
    accuracy: R.accuracy, rebuild_error_deg: R.rebuild_error_deg, model: I.model, training_log: I.training_log };

  const html = `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Camouflage report – ${esc(sceneLabel())}</title>
<style>
body{font-family:Inter,Segoe UI,system-ui,sans-serif;color:#18202c;max-width:980px;margin:32px auto;padding:0 24px;line-height:1.5}
h1{font-size:26px;margin:0}h2{font-size:18px;margin:30px 0 10px;border-bottom:1px solid #e1e6eb;padding-bottom:6px}
.muted{color:#5d6877}.row{display:flex;gap:20px;flex-wrap:wrap}.row img{width:420px;max-width:100%;border-radius:8px;image-rendering:pixelated}
figure{margin:0}figcaption{font-size:13px;color:#5d6877;margin-top:4px}.maps{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.maps img{width:100%;border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #eef1f4;padding:7px 8px;text-align:left}th{color:#5d6877;font-weight:600}
.note{background:#f4f6f9;border-radius:10px;padding:12px 16px;font-size:14px}svg{max-width:100%;height:auto}.spec svg{width:560px}
@media print{body{margin:0}h2{break-after:avoid}}
</style></head><body>
<h1>Camouflage detection report</h1>
<p class="muted">${esc(sceneLabel())} · ${H} × ${W} pixels · threshold ${pct(S.threshold)} · ${when.toLocaleString()}</p>
<div class="note">${$("#callout").innerHTML}</div>
<h2>Summary</h2>
<p>The model found <b>${R.detections.length}</b> suspected net area${R.detections.length === 1 ? "" : "s"}.
Whole scene: ${sentence(R.scene_avg)}.</p>
<table>${metricRows}</table>
<h2>Scene and detections</h2>
<div class="row"><figure><img src="${inputImg}"><figcaption>Input scene (${S.view === "natural" ? "natural colour" : "near-infrared"}); yellow dashed = nets you hid</figcaption></figure>
<figure><img src="${detImg}"><figcaption>Red = netting. Solid boxes = detections, white dashed = where nets were hidden</figcaption></figure></div>
${detRows ? `<table style="margin-top:14px"><tr><th>Name</th><th>Centre</th><th>Pixels</th><th>Avg net</th><th>Peak net</th><th>Rest is mostly</th><th>Check</th></tr>${detRows}</table>` : "<p>No detections.</p>"}
${netsRows ? `<h2>Nets you hid</h2><table><tr><th>#</th><th>Centre</th><th>Size</th><th>Strength</th></tr>${netsRows}</table>` : ""}
<h2>Material percentages</h2><div class="maps">${mapImgs}</div>
<h2>Accuracy</h2><table><tr><th>Material</th><th>Typical error</th><th>Signature angle</th><th>Predicted avg</th><th>True avg</th></tr>${accRows}</table>
<p class="muted">Pixel rebuild error: ${R.rebuild_error_deg.toFixed(1)}°.</p>
<h2>Spectral signatures</h2><div class="spec">${svgSpec}</div>
<h2>Model and training</h2><div class="row"><div style="flex:1;min-width:300px">${svgTrain}</div>
<table style="flex:1;min-width:300px">${Object.entries({ Model: I.model.name + " (" + I.model.kind + ")", Layers: I.model.layers.join(" → "), Parameters: I.model.params.toLocaleString(), Loss: I.model.loss, Optimizer: I.model.optimizer, "Batch size": I.model.batch_size, Epochs: I.model.epochs, "Trained on": I.model.trained_on }).map(([k, v]) => `<tr><th>${k}</th><td>${esc(v)}</td></tr>`).join("")}</table></div>
<p class="muted" style="margin-top:28px;font-size:13px">${$("#foot-note").innerHTML}</p>
<script type="application/json" id="report-data">${JSON.stringify(data).replace(/</g, "\\u003c")}<\/script>
</body></html>`;

  const stamp = when.toISOString().slice(0, 16).replace(/[-:T]/g, "");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
  a.download = `camouflage-report-${stamp}.html`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  S.exported = true; drawChrome();
  status("Report saved to your downloads");
}

/* ---------------- Wiring ---------------- */
function wire() {
  $$("#base-seg button").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.base === "upload") $("#upload-input").click();
    else setBase(b.dataset.base);
  }));
  $("#upload-input").addEventListener("change", (e) => { if (e.target.files[0]) doUpload(e.target.files[0]); e.target.value = ""; });
  $$("#mode-seg button").forEach((b) => b.addEventListener("click", () => { S.mode = b.dataset.mode; drawChrome(); }));
  $$("#view-seg button").forEach((b) => b.addEventListener("click", () => { S.view = b.dataset.view; drawInput(); drawChrome(); }));

  const size = $("#net-size"), str = $("#net-strength"), th = $("#threshold");
  size.value = S.netSize; str.value = S.netStrength; th.value = S.threshold;
  const outs = () => {
    $("#size-out").textContent = `${S.netSize}×${S.netSize} px`;
    $("#strength-out").textContent = pct(S.netStrength);
    $("#thresh-out").textContent = pct(S.threshold);
  };
  outs();
  size.addEventListener("input", () => { S.netSize = +size.value; outs(); drawChrome(); });
  str.addEventListener("input", () => { S.netStrength = +str.value; outs(); drawChrome(); });
  th.addEventListener("input", () => { S.threshold = +th.value; outs(); analyzeSoon(); });
  $("#show-truth").checked = S.showTruth;
  $("#show-truth").addEventListener("change", (e) => { S.showTruth = e.target.checked; drawOverlays(); });

  $("#random-btn").addEventListener("click", async () => {
    try {
      const r = await api("/api/random-nets", { count: 3, size: S.netSize, strength: S.netStrength, background: $("#random-bg").value || null });
      if (S.base === "training") S.base = "clean";
      S.nets = S.nets.concat(r.nets);
      if (r.nets.length) S.sel = { row: r.nets[0].row, col: r.nets[0].col };
      drawChrome(); analyze();
    } catch (err) { status("Error: " + err.message, "err"); }
  });
  $("#clear-btn").addEventListener("click", () => { S.nets = []; S.selDet = null; drawChrome(); analyze(); });

  hookCanvas($("#input-canvas"), (c) => {
    if (S.mode === "hide") toggleNet(c);
    else { S.selDet = null; selectPixel(c.row, c.col); }
  });
  hookCanvas($("#detect-canvas"));

  $$("#steps button").forEach((b) => b.addEventListener("click", () => {
    const t = b.dataset.target;
    if (t === "export") { exportReport(); return; }
    document.getElementById(t).scrollIntoView({ behavior: "smooth", block: "center" });
    $$("#steps button").forEach((x) => x.classList.toggle("active", x === b));
  }));
  $("#export").addEventListener("click", exportReport);

  // Highlight the step whose panel is on screen
  const targets = $$("#steps button").map((b) => document.getElementById(b.dataset.target)).filter((el) => el && el.tagName !== "BUTTON");
  const io = new IntersectionObserver((entries) => {
    const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
    if (!vis) return;
    $$("#steps button").forEach((x) => x.classList.toggle("active", x.dataset.target === vis.target.id));
  }, { threshold: [0.6] });
  targets.forEach((t) => io.observe(t));
}

async function start() {
  wire();
  try {
    S.info = await api("/api/info");
  } catch (err) {
    status("Cannot reach the server", "err");
    $("#callout").innerHTML = `<b>The app server is not responding.</b> Start it with <code>./run.sh</code> (Mac/Linux) or <code>run.bat</code> (Windows), then reload this page.`;
    return;
  }
  const M = S.info.model;
  $("#model-pill").textContent = `${M.kind} · ${M.params.toLocaleString()} params`;
  $("#model-pill").title = `${M.name}: ${M.layers.join(" → ")}`;
  drawChrome(); drawTraining(); drawSpectra();
  await analyze();
  $$("#steps button")[0].classList.add("active");
}

start();
