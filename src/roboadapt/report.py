"""Generate a portable, interactive report from recorded experiment data."""

import json
from pathlib import Path


def write_report(
    summary: dict, episodes: list[dict], traces: list[dict], output: Path
) -> None:
    """Write a self-contained HTML report that can be opened from disk."""
    data = json.dumps(
        {"summary": summary, "episodes": episodes, "traces": traces},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_PAGE.replace("<!--REPORT_DATA-->", data), encoding="utf-8")


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoboAdapt experiment report</title>
<style>
  :root { color-scheme: light; --ink: #15202d; --muted: #536473; --line: #d9e2e9;
    --paper: #fff; --accent: #08706b; --blue: #235d9f; --event: #b3422a;
    --alarm: #83559e; --regrasp: #6a7100; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #f2f5f7; color: var(--ink);
    font: 15px/1.5 system-ui, sans-serif; }
  main, .intro { max-width: 1280px; margin-inline: auto; padding-inline: 24px; }
  header { background: #132b3a; color: #fff; padding-block: 34px 36px; }
  .intro p, h1, h2, h3 { margin: 0; }
  .intro p { margin-top: 4px; color: #c3d7df; }
  h1 { font-size: clamp(2rem, 5vw, 3rem); line-height: 1.1; font-weight: 660; }
  h2 { font-size: 1.18rem; }
  h3 { font-size: .93rem; }
  main { padding-block: 22px 48px; }
  section, details { background: var(--paper); border: 1px solid var(--line);
    border-radius: 12px; margin-bottom: 18px; overflow: hidden; }
  .section-head { padding: 14px 18px; border-bottom: 1px solid var(--line); }
  .scroll { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; text-align: left; white-space: nowrap;
    font-variant-numeric: tabular-nums; }
  th, td { padding: 9px 11px; border-bottom: 1px solid #e7edf1; }
  th { background: #f8fafb; color: var(--muted); font-size: .78rem; font-weight: 650; }
  td { font-size: .87rem; }
  tr:last-child td { border-bottom: 0; }
  tr.selected { background: #e0f2ef; }
  button, select { color: inherit; font: inherit; }
  button { background: transparent; color: #075f5b; border: 0; cursor: pointer; padding: 0;
    text-decoration: underline; text-underline-offset: .16em; }
  :focus-visible { outline: 2px solid var(--blue); outline-offset: 3px; }
  .controls { display: flex; align-items: flex-end; gap: 12px; flex-wrap: wrap; }
  .controls h2 { margin-right: auto; align-self: center; }
  label { display: grid; gap: 3px; color: var(--muted); font-size: .81rem; }
  select { max-width: 100%; background: #fff; padding: 4px 7px; border: 1px solid #aebec9;
    border-radius: 5px; min-width: 84px; }
  .facts { margin: 0; padding: 13px 18px; display: grid; gap: 9px 16px;
    grid-template-columns: repeat(auto-fit, minmax(100px, 1fr)); }
  .facts dt { color: var(--muted); font-size: .8rem; }
  .facts dd { margin: 2px 0 0; font-weight: 620; font-variant-numeric: tabular-nums; }
  .figures { padding: 3px 18px 14px; display: grid; gap: 15px;
    grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); }
  figure { margin: 0; min-width: 0; border: 1px solid var(--line); border-radius: 8px;
    padding: 10px 10px 6px; }
  figcaption { margin: 0 3px; }
  canvas { display: block; width: 100%; height: 235px; }
  .legend { display: flex; flex-wrap: wrap; margin: 5px 3px 0; gap: 2px 10px;
    padding: 0; list-style: none; color: var(--muted); font-size: .75rem; }
  .legend li::before { content: ''; display: inline-block; height: 3px; width: 12px;
    margin: 0 4px 3px 0; background: var(--color); }
  .hint { margin: 0; padding: 8px 18px 12px; color: var(--muted); font-size: .82rem; }
  .scrub { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px;
    padding: 10px 18px 16px; }
  .scrub label { display: flex; gap: 8px; align-items: center; }
  input[type=range] { width: min(195px, 40vw); accent-color: var(--accent); }
  output { font-size: .82rem; color: var(--muted); }
  [hidden] { display: none !important; }
  summary { cursor: pointer; padding: 10px 18px; font-weight: 620; }
  pre { font-size: .81rem; margin: 0; padding: 8px 18px 17px; overflow: auto; background: #f8fafb; }
  @media (max-width: 760px) {
    main, .intro { padding-inline: 12px; }
    .figures { grid-template-columns: minmax(0, 1fr); }
    .controls h2 { flex-basis: 100%; }
  }
</style>
</head>
<body>
<header><div class="intro">
  <h1>RoboAdapt</h1>
  <p id="overview">ManiSkill manipulation experiments</p>
</div></header>
<main>
  <noscript><p>Enable JavaScript to inspect the experiment data.</p></noscript>
  <section aria-labelledby="comparison-title">
    <div class="section-head"><h2 id="comparison-title">Policy comparison</h2></div>
    <div class="scroll"><table aria-labelledby="comparison-title">
      <thead><tr><th>Policy</th><th>Scenario</th><th>Severity</th><th>Episodes</th>
        <th>Triggered</th><th>Success</th><th>Triggered success</th><th>Paired Δ</th>
        <th>95% CI</th><th>False alarm</th><th>Post-event alarm</th><th>Detection steps</th>
        <th>Recovery steps</th><th>Workspace exit</th></tr></thead>
      <tbody id="groups"></tbody>
    </table></div>
    <p class="hint">Select a policy row to inspect its episodes. Paired differences and confidence intervals are in percentage points. Times are medians in control steps.</p>
  </section>
  <section aria-labelledby="episodes-title">
    <div class="section-head controls">
      <h2 id="episodes-title">Episode explorer</h2>
      <label>Policy <select id="policy"></select></label>
      <label>Scenario <select id="scenario"></select></label>
      <label>Severity <select id="severity"></select></label>
      <label>Seed <select id="seed"></select></label>
    </div>
    <dl class="facts" id="facts"></dl>
    <p class="hint" id="trace-note" hidden></p>
    <div class="figures" id="figures" hidden>
      <figure>
        <figcaption><h3>Goal error and innovation</h3></figcaption>
        <ul class="legend"><li style="--color:var(--blue)">Goal error</li>
          <li style="--color:var(--accent)">Innovation</li>
          <li style="--color:var(--event)">Event</li><li style="--color:var(--alarm)">Alarm</li>
          <li style="--color:var(--regrasp)">Regrasp</li></ul>
        <canvas id="signals" role="img" aria-label="Goal error and innovation in millimeters by control step"></canvas>
      </figure>
      <figure>
        <figcaption><h3>Tabletop trajectory</h3></figcaption>
        <ul class="legend"><li style="--color:var(--event)">Cube</li>
          <li style="--color:var(--blue)">Tool center</li><li style="--color:var(--accent)">Goal</li></ul>
        <canvas id="positions" role="img" aria-label="Top-down paths of the cube and tool center"></canvas>
      </figure>
    </div>
    <div class="scrub" id="scrub" hidden>
      <label>Trace sample <input type="range" min="0" id="sample"></label>
      <output id="sample-detail" for="sample"></output>
    </div>
  </section>
  <details><summary>Experiment metadata</summary><pre id="metadata"></pre></details>
</main>
<script type="application/json" id="report-data"><!--REPORT_DATA--></script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("report-data").textContent);
const {summary, episodes, traces} = data;
const groups = summary.groups || [];
const fields = ["policy", "scenario", "severity", "seed"];
const el = id => document.getElementById(id);
const numeric = value => typeof value === "number" && Number.isFinite(value);
const fmt = (value, digits = 1) => numeric(value) ? value.toFixed(digits) : "—";
const pct = value => numeric(value) ? `${fmt(value * 100)}%` : "—";
const pp = value => numeric(value) ? `${value > 0 ? "+" : ""}${fmt(value * 100)}` : "—";
const valueOf = episode => fields.map(field => String(episode[field] ?? "—"));
const traceByEpisode = new Map(traces.map(trace => [JSON.stringify(valueOf(trace)), trace.samples]));
const groupEntries = [];
const colors = {blue:"#235d9f", accent:"#08706b", event:"#b3422a", alarm:"#83559e", regrasp:"#6a7100"};
let currentEpisode;
let samples = [];

el("overview").textContent += ` · ${episodes.length} episodes · ${traces.length} archived traces`;
el("metadata").textContent = JSON.stringify(summary.metadata || {}, null, 2);
for (const group of groups) {
  const tr = el("groups").insertRow();
  const button = document.createElement("button");
  button.textContent = String(group.policy);
  button.setAttribute("aria-label", `${group.policy}, ${group.scenario}, severity ${group.severity}`);
  button.onclick = () => {
    populate(valueOf(group));
    el("seed").focus();
  };
  tr.insertCell().append(button);
  for (const value of [group.scenario, group.severity, group.episodes, group.triggered,
    pct(group.success_rate), pct(group.triggered_success_rate), pp(group.paired_success_delta),
    numeric(group.paired_ci_low) && numeric(group.paired_ci_high)
      ? `${pp(group.paired_ci_low)} to ${pp(group.paired_ci_high)}` : "—",
    pct(group.false_alarm_rate), pct(group.post_event_alarm_rate), fmt(group.median_detection_delay),
    fmt(group.median_recovery_steps), pct(group.workspace_exit_rate)]) {
    tr.insertCell().textContent = value ?? "—";
  }
  groupEntries.push({tr, values: valueOf(group)});
}
if (!groups.length) {
  const cell = el("groups").insertRow().insertCell();
  cell.colSpan = 14;
  cell.textContent = "No policy comparison is available.";
}

function populate(requested) {
  let eligible = episodes;
  fields.forEach((field, index) => {
    const select = el(field);
    const values = [...new Set(eligible.map(episode => valueOf(episode)[index]))];
    select.replaceChildren(...values.map(value => new Option(value, value)));
    select.disabled = !values.length;
    if (values.includes(requested[index])) select.value = requested[index];
    eligible = eligible.filter(episode => valueOf(episode)[index] === select.value);
  });
  currentEpisode = eligible[0];
  updateEpisode();
}
fields.forEach(field => el(field).addEventListener("change", () => populate(fields.map(id => el(id).value))));

function updateEpisode() {
  const episode = currentEpisode;
  const key = episode && valueOf(episode);
  for (const entry of groupEntries) {
    entry.tr.classList.toggle("selected", Boolean(key && entry.values.slice(0, 3).every((value, i) => value === key[i])));
  }
  el("facts").replaceChildren();
  if (episode) {
    const outcome = episode.success ? "Success" : episode.workspace_exit ? "Workspace exit" : "Incomplete";
    for (const [name, value] of [["Outcome", outcome], ["Steps", episode.steps],
      ["Event step", episode.event_step], ["First alarm", episode.alarm_step],
      ["Post-event alarm", episode.post_event_alarm_step], ["Regrasp step", episode.regrasp_step],
      ["First grip loss", episode.first_grip_loss_step], ["Stale opens received", episode.stale_open_steps],
      ["Arm guarded steps", episode.arm_guard_steps], ["Gripper guarded steps", episode.grip_guard_steps],
      ["No-packet steps", episode.no_packet_steps],
      ["Action effort", fmt(episode.action_effort, 2)], ["Final error", numeric(episode.final_goal_error_m)
        ? `${fmt(1000 * episode.final_goal_error_m)} mm` : "—"]]) {
      const pair = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = name;
      dd.textContent = value ?? "—";
      pair.append(dt, dd);
      el("facts").append(pair);
    }
  }
  samples = (key && traceByEpisode.get(JSON.stringify(key))) || [];
  el("trace-note").hidden = Boolean(samples.length);
  el("trace-note").textContent = episode ? "No step trace was archived for this episode." : "No episodes were recorded.";
  el("figures").hidden = !samples.length;
  el("scrub").hidden = !samples.length;
  el("sample").max = Math.max(0, samples.length - 1);
  el("sample").value = 0;
  draw();
}

function chart(id, xmin, xmax, ymin, ymax, xLabel, yLabel, equalAxes = false) {
  const canvas = el(id);
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (width < 120 || height < 100) return null;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.scale(ratio, ratio);
  let left = 43, right = width - 14;
  let top = 11, bottom = height - 37;
  if (equalAxes) {
    const unit = Math.min((right - left) / (xmax - xmin), (bottom - top) / (ymax - ymin));
    const xMargin = ((right - left) - unit * (xmax - xmin)) / 2;
    const yMargin = ((bottom - top) - unit * (ymax - ymin)) / 2;
    left += xMargin; right -= xMargin;
    top += yMargin; bottom -= yMargin;
  }
  const x = value => left + (value - xmin) * (right - left) / (xmax - xmin);
  const y = value => bottom - (value - ymin) * (bottom - top) / (ymax - ymin);
  const line = (x0, y0, x1, y1) => {
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  };
  ctx.font = "11px system-ui";
  ctx.fillStyle = "#536473";
  ctx.strokeStyle = "#d9e2e9";
  for (let i = 0; i <= 4; i++) {
    const yValue = ymin + (ymax - ymin) * i / 4;
    const xValue = xmin + (xmax - xmin) * i / 4;
    line(left, y(yValue), right, y(yValue));
    line(x(xValue), top, x(xValue), bottom);
    ctx.textAlign = "right";
    ctx.fillText(fmt(yValue, 0), left - 5, y(yValue) + 3);
    ctx.textAlign = "center";
    ctx.fillText(fmt(xValue, 0), x(xValue), bottom + 15);
  }
  ctx.fillText(xLabel, (left + right) / 2, bottom + 31);
  ctx.save(); ctx.translate(10, (top + bottom) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0); ctx.restore();
  return {ctx, line, x, y, top, bottom};
}

function path(chart, points, color) {
  const {ctx, x, y} = chart;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  let previous = false;
  for (const [px, py] of points) {
    if (numeric(px) && numeric(py)) {
      if (previous) ctx.lineTo(x(px), y(py));
      else ctx.moveTo(x(px), y(py));
      previous = true;
    } else previous = false;
  }
  ctx.stroke();
}

function marker(chart, px, py, color) {
  if (!numeric(px) || !numeric(py)) return;
  const {ctx, x, y} = chart;
  ctx.beginPath();
  ctx.arc(x(px), y(py), 3.1, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}

function drawSignals(active) {
  const steps = samples.map(sample => sample.step).filter(numeric);
  if (!steps.length) return;
  const min = Math.min(...steps);
  const max = Math.max(min + 4, ...steps);
  const keys = [["goal_error_m", colors.blue], ["innovation_m", colors.accent]];
  const ys = samples.flatMap(sample => keys.map(([key]) => sample[key])).filter(numeric);
  const yMax = Math.max(4, Math.ceil(Math.max(0, ...ys) * 250) * 4);
  const plot = chart("signals", min, max, 0, yMax, "Control step", "mm");
  if (!plot) return;
  const {ctx, x, line, top, bottom} = plot;
  ctx.setLineDash([4, 8]);
  for (const [key, color, offset] of [["event_step", colors.event, 0],
    ["alarm_step", colors.alarm, 4], ["regrasp_step", colors.regrasp, 8]]) {
    const step = currentEpisode[key];
    if (numeric(step) && step >= min && step <= max) {
      ctx.strokeStyle = color;
      ctx.lineDashOffset = offset;
      line(x(step), top, x(step), bottom);
    }
  }
  ctx.setLineDash([]);
  if (numeric(active.step)) {
    ctx.strokeStyle = "#8a9ca8";
    line(x(active.step), top, x(active.step), bottom);
  }
  for (const [key, color] of keys) {
    path(plot, samples.map(sample => [sample.step, numeric(sample[key]) ? 1000 * sample[key] : null]), color);
    marker(plot, active.step, numeric(active[key]) ? 1000 * active[key] : null, color);
  }
}

function drawPositions(active) {
  const keys = [["cube_xyz", colors.event], ["tcp_xyz", colors.blue], ["goal_xyz", colors.accent]];
  const point = (sample, key) => (sample[key] || []).slice(0, 2).map(value => numeric(value) ? value * 1000 : null);
  const points = samples.flatMap(sample => keys.map(([key]) => point(sample, key)));
  const extent = axis => {
    const all = points.map(pair => pair[axis]).filter(numeric);
    if (!all.length) return [-10, 10];
    const low = Math.floor((Math.min(...all) - 5) / 10) * 10;
    const high = Math.ceil((Math.max(...all) + 5) / 10) * 10;
    return [low, high];
  };
  const plot = chart("positions", ...extent(0), ...extent(1), "x (mm)", "y (mm)", true);
  if (!plot) return;
  for (const [key, color] of keys) {
    path(plot, samples.map(sample => point(sample, key)), color);
    const [x, y] = point(active, key);
    marker(plot, x, y, color);
  }
}

function draw() {
  if (!samples.length) return;
  const active = samples[Number(el("sample").value)];
  const flags = [active.grasped && "grasped", active.alarm === true ? "alarm" : active.alarm,
    active.event && "event", active.delay_steps > 0 && `${active.delay_steps}-step delay`,
    active.stale_received && "stale command", active.arm_guarded && "arm guard",
    active.grip_guarded && "gripper guard",
    active.received_action === null && "no packet",
    active.residual_active && "residual active", active.waiting_for_settle && "waiting for cube to settle"].filter(Boolean);
  el("sample-detail").textContent = [
    `Step ${active.step ?? "—"}`, active.phase,
    numeric(active.goal_error_m) && `Error ${fmt(1000 * active.goal_error_m)} mm`,
    numeric(active.innovation_m) && `Innovation ${fmt(1000 * active.innovation_m)} mm`, ...flags,
    numeric(active.command_sequence) && `Received sequence ${active.command_sequence}`,
    Array.isArray(active.received_action) && `Received [${active.received_action.map(value => fmt(value, 2)).join(", ")}]`,
    Array.isArray(active.applied_action) && `Applied [${active.applied_action.map(value => fmt(value, 2)).join(", ")}]`
  ].filter(Boolean).join(" · ");
  drawSignals(active);
  drawPositions(active);
}

el("sample").addEventListener("input", draw);
window.addEventListener("resize", draw);
const firstTraced = episodes.find(episode => traceByEpisode.get(JSON.stringify(valueOf(episode)))?.length);
populate(firstTraced ? valueOf(firstTraced) : []);
</script>
</body>
</html>
"""
