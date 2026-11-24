"use strict";

const data = window.POSE_DATA;
const $ = (id) => document.getElementById(id);
const cameraCanvas = $("camera");
const orbitCanvas = $("orbit");
const colors = { pose: "#5ee8cf", target: "#ffc881", history: "#b7c8db", frustum: "#9faef3", truth: "#f49dc1" };
const historyStyle = { foreground: "#f4f0ff", outline: "#171424" };
const photos = new Map();
const state = { example: 0, frame: 0, yaw: 0, pitch: 0, zoom: 1, drag: null, play: null };
const add = (a, b) => a.map((x, i) => x + b[i]);
const sub = (a, b) => a.map((x, i) => x - b[i]);
const mul = (a, scalar) => a.map((x) => scalar * x);
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => Math.hypot(...a);
const unit = (a) => mul(a, 1 / norm(a));
const clamp = (x, lo, hi) => Math.max(lo, Math.min(x, hi));
const degrees = (angle) => angle * 180 / Math.PI;
const format = (items, digits) => items.map((value) => value.toFixed(digits)).join(", ");

function sample() { return data.examples[state.example]; }
function frame() { return sample().frames[state.frame]; }

function surface(canvas) {
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(rect.width * ratio));
  const height = Math.max(1, Math.round(rect.height * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  return { ctx, w: rect.width, h: rect.height };
}

function path(ctx, points, color, width = 1, dash = []) {
  ctx.beginPath();
  let pen = false;
  for (const point of points) {
    if (!point || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) { pen = false; continue; }
    if (pen) ctx.lineTo(point[0], point[1]);
    else ctx.moveTo(point[0], point[1]);
    pen = true;
  }
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}

function marker(ctx, point, color, radius = 3) {
  if (!point) return;
  ctx.beginPath();
  ctx.fillStyle = color;
  ctx.arc(point[0], point[1], radius, 0, 2 * Math.PI);
  ctx.fill();
}

function arrow(ctx, start, end, color, dash = []) {
  if (!start || !end) return;
  path(ctx, [start, end], color, 2, dash);
  const direction = sub(end, start);
  if (norm(direction) < 3) return;
  const axis = unit(direction);
  const base = sub(end, mul(axis, Math.min(10, 0.3 * norm(direction))));
  const side = mul([-axis[1], axis[0]], 4);
  path(ctx, [add(base, side), end, sub(base, side)], color, 2);
}

function pixelProject(p, item) {
  if (p[2] <= 0.6) return null;
  return item.focal.map((fx, i) => item.principal_point[i] + fx * p[i] / p[2]);
}

function frameProject(p, item) {
  const camera = frame().camera;
  return pixelProject(camera ? camera.basis.map((axis) => dot(sub(p, camera.origin), axis)) : p, item);
}

function cameraTransform(w, h, item, index, raw = false, rawBox = null, include = []) {
  const [fw, fh] = data.frame_size;
  let [left, top, width, height] = [0, 0, fw, fh];
  if ($("crop").checked && (!raw || rawBox)) {
    const [cx, cy, bw, bh] = raw ? rawBox : item.target_boxes_px[index];
    const leftMost = Math.min(cx - bw/2, ...include.map(([x]) => x));
    const rightMost = Math.max(cx + bw/2, ...include.map(([x]) => x));
    const topMost = Math.min(cy - bh/2, ...include.map(([, y]) => y));
    const bottomMost = Math.max(cy + bh/2, ...include.map(([, y]) => y));
    const pad = 18;
    width = Math.min(fw, Math.max(110, bw * 4.7, bh * 4.7 * fw / fh,
      rightMost - leftMost + 2*pad, (bottomMost - topMost + 2*pad) * fw/fh));
    height = width * fh / fw;
    left = clamp((leftMost + rightMost - width) / 2, 0, fw - width);
    top = clamp((topMost + bottomMost - height) / 2, 0, fh - height);
  }
  const scale = Math.min(w / width, h / height);
  const x = (w - width * scale) / 2;
  const y = (h - height * scale) / 2;
  return { left, top, width, height, x, y, scale,
    map: (p) => p && [x + (p[0] - left) * scale, y + (p[1] - top) * scale] };
}

function rotorBasis(up) {
  const axis = unit(cross(up, Math.abs(up[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0]));
  return [axis, cross(up, axis)];
}

function ring(origin, a, b) {
  return Array.from({ length: 41 }, (_, i) => {
    const angle = 2 * Math.PI * i / 40;
    return add(origin, add(mul(a, Math.cos(angle)), mul(b, Math.sin(angle))));
  });
}

function drawBody(ctx, item, index, project, detailed) {
  const center = item.positions[index];
  const up = item.up_over_time[index];
  const [right, crosswise] = rotorBasis(up).map((axis) => mul(axis, 0.5));
  path(ctx, ring(center, right, crosswise).map(project), colors.pose, 1.6);
  if (detailed) {
    const height = mul(up, data.body_half_height);
    path(ctx, ring(center, right, height).map(project), "#5ee8cf70");
    path(ctx, ring(center, crosswise, height).map(project), "#5ee8cf70");
    arrow(ctx, project(center), project(add(center, item.gravity_up)), colors.history, [4, 4]);
  }
  arrow(ctx, project(center), project(add(center, mul(up, 1.15))), colors.pose);
  marker(ctx, project(center), colors.pose, 2.5);
}

function drawTruth(ctx, item, index, project) {
  if (!item.truth_positions) return;
  const center = item.truth_positions[index];
  arrow(ctx, project(center), project(add(center, mul(item.truth_up[index], 1.15))), colors.truth);
  marker(ctx, project(center), colors.truth, 2.5);
}

function box(ctx, xywh, coords, color, dash, strokeWidth = 1.3) {
  const [cx, cy, w, h] = xywh;
  const corners = [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2],
    [cx - w / 2, cy + h / 2], [cx - w / 2, cy - h / 2]];
  path(ctx, corners.map(coords), color, strokeWidth, dash);
}

function drawHistory(ctx, history, map) {
  const points = history.map(map);
  path(ctx, points, historyStyle.outline, 5);
  path(ctx, points, historyStyle.foreground, 2);
  for (const p of points) {
    marker(ctx, p, historyStyle.outline, 2.7);
    marker(ctx, p, historyStyle.foreground, 1.5);
  }
  marker(ctx, points.at(-1), historyStyle.outline, 4.6);
  marker(ctx, points.at(-1), historyStyle.foreground, 3);
}

function imageFor(url) {
  if (!photos.has(url)) {
    const img = new Image();
    img.onload = drawCamera;
    img.onerror = drawCamera;
    if (photos.size >= 70) photos.delete(photos.keys().next().value);
    photos.set(url, img);
    img.src = url;
  }
  return photos.get(url);
}

function drawCamera() {
  const { ctx, w, h } = surface(cameraCanvas);
  const item = sample();
  const show = frame();
  const kind = $("rgb-kind").value;
  const raw = kind !== "padded_rgb";
  const match = show[kind];
  const image = match ? imageFor(match.url) : null;
  const registered = !raw || Boolean(item.truth_positions);
  const overlay = $("overlay").checked;
  const history = registered && overlay && $("history").checked ? (item.past_boxes_px ?? []) : [];
  const footprint = registered && overlay && $("event-crop").checked ? item.event_context?.box_px : null;
  const include = [...history];
  if (footprint) {
    const [cx, cy, bw, bh] = footprint;
    include.push([cx - bw/2, cy - bh/2], [cx + bw/2, cy + bh/2]);
  }
  const { map, left, top, width, height, scale, x, y } = cameraTransform(w, h, item, show.index, raw, match?.box_px, include);
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, width * scale, height * scale);
  ctx.clip();
  let status = "No RGB frame within the matching tolerance.";
  if (image?.naturalWidth) {
    const sx = image.naturalWidth / data.frame_size[0];
    const sy = image.naturalHeight / data.frame_size[1];
    ctx.drawImage(image, left * sx, top * sy, width * sx, height * sy, x, y, width * scale, height * scale);
    const offset = match.offset_ms + data.rgb_offset_ms;
    status = `RGB frame ${offset >= 0 ? "+" : ""}${offset.toFixed(1)} ms from event time.`;
    if (data.rgb_offset_ms) status += ` Lookup shift ${data.rgb_offset_ms} ms.`;
  } else if (match) {
    status = image.complete ? "RGB image could not be loaded." : "Loading RGB image…";
  }
  if (!raw && overlay) {
    path(ctx, item.target_boxes_px.map(map), colors.target, 1.5, [4, 4]);
    path(ctx, item.projected_boxes_px.map(map), colors.pose, 1.7);
    box(ctx, item.target_boxes_px[show.index], map, colors.target, [4, 3]);
    box(ctx, item.projected_boxes_px[show.index], map, colors.pose, [2, 4]);
    const project = (p) => map(frameProject(p, item));
    drawBody(ctx, item, show.index, project, false);
    drawTruth(ctx, item, show.index, project);
  } else if (raw && match?.box_px && overlay) {
    box(ctx, match.box_px, map, colors.target, [4, 4]);
  }
  if (footprint) {
    box(ctx, footprint, map, historyStyle.outline, [6, 4], 4.3);
    box(ctx, footprint, map, historyStyle.foreground, [6, 4], 1.6);
  }
  if (history.length) drawHistory(ctx, history, map);
  ctx.restore();
  $("rgb-status").textContent = status;
}

function orbitBasis() {
  const sy = Math.sin(state.yaw), cy = Math.cos(state.yaw);
  const sp = Math.sin(state.pitch), cp = Math.cos(state.pitch);
  const right = [cy, 0, -sy], down = [sy * sp, cp, cy * sp];
  return { right, down, forward: cross(right, down) };
}

function makeFocusProject(item, index, w, h, { right, down, forward }) {
  const target = item.positions[index];
  const extent = Math.max(2.7, ...[...item.positions, ...(item.truth_positions ?? [])].map((p) => norm(sub(p, target))));
  const distance = Math.max(3.3, 1.3 * extent) / state.zoom;
  const focal = Math.min(w, h) * 0.95;
  return (point) => {
    const delta = sub(point, target);
    const z = distance + dot(delta, forward);
    return z > 0.07 ? [w / 2 + focal * dot(delta, right) / z, h / 2 + focal * dot(delta, down) / z] : null;
  };
}

function cameraFrustum(item) {
  const [width, height] = data.frame_size;
  const origin = [0, 0, 0];
  // Draw the image bounds at a fixed depth beyond the entire forecast.
  const farthest = Math.max(...[...item.positions, ...(item.truth_positions ?? [])].map((point) => point[2]));
  const depth = farthest + Math.max(1, 0.12 * farthest);
  const corners = [[0, 0], [width, 0], [width, height], [0, height]].map((p) => [
    depth * (p[0] - item.principal_point[0]) / item.focal[0],
    depth * (p[1] - item.principal_point[1]) / item.focal[1], depth
  ]);
  return { origin, corners, axisEnd: [0, 0, depth] };
}

function makeOverviewProject(frustum, positions, w, h, { right, down, forward }, perspective) {
  const points = [frustum.origin, ...frustum.corners, ...positions];
  const center = mul(frustum.axisEnd, 0.5);
  const radius = Math.max(...points.map((point) => norm(sub(point, center))));
  // Fit the whole frustum in either projection. Zoom changes the framing
  // without moving the perspective eye inside the frustum.
  const distance = 1.65 * radius;
  const eye = sub(center, mul(forward, distance));
  const viewPoint = (point) => {
    const offset = sub(point, center);
    const depth = perspective ? distance + dot(offset, forward) : 1;
    return [dot(offset, right) / depth, dot(offset, down) / depth];
  };
  const projected = points.map(viewPoint);
  const xs = projected.map(([x]) => x), ys = projected.map(([, y]) => y);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMin = Math.min(...ys), yMax = Math.max(...ys);
  const xCenter = (xMin + xMax) / 2, yCenter = (yMin + yMax) / 2;
  const padX = Math.min(46, w * 0.16), padY = Math.min(39, h * 0.17);
  const fit = Math.min((w - 2 * padX) / (xMax - xMin), (h - 2 * padY) / (yMax - yMin));
  const scale = fit * state.zoom;
  return {
    project: (point) => {
      const [x, y] = viewPoint(point);
      return [w / 2 + scale * (x - xCenter), h / 2 + scale * (y - yCenter)];
    },
    viewDirection: perspective ? sub(frustum.origin, eye) : forward,
  };
}

function fillFace(ctx, points, color) {
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function drawFrustum(ctx, frustum, project, viewDirection, target) {
  const { origin, corners, axisEnd } = frustum;
  const eye = project(origin);
  const plane = corners.map(project);
  const visibleSides = corners.map((corner, i) => (
    dot(cross(corner, corners[(i + 1) % corners.length]), viewDirection) > 0
  ));

  fillFace(ctx, plane, "#9faef31a");
  for (let i = 0; i < plane.length; i++) {
    if (visibleSides[i]) fillFace(ctx, [eye, plane[i], plane[(i + 1) % plane.length]], "#9faef311");
  }
  for (let i = 0; i < plane.length; i++) {
    const visible = visibleSides[i] || visibleSides[(i + plane.length - 1) % plane.length];
    path(ctx, [eye, plane[i]], visible ? "#9faef39e" : "#9faef34d", 1, visible ? [] : [3, 5]);
  }
  path(ctx, [...plane, plane[0]], colors.frustum, 1.6);
  path(ctx, [eye, project(axisEnd)], colors.frustum, 1.4, [6, 4]);
  const tick = (corners[1][0] - corners[0][0]) * 0.025;
  for (const axis of [[tick, 0, 0], [0, tick, 0]]) {
    path(ctx, [sub(axisEnd, axis), add(axisEnd, axis)].map(project), colors.frustum, 1.4);
  }
  path(ctx, [eye, project(target)], "#5ee8cfa3", 1.4, [3, 4]);
}

function orbitLabel(ctx, text, point, color, w, h, dy) {
  if (point[0] < 0 || point[0] > w || point[1] < 0 || point[1] > h) return;
  ctx.font = "600 12px system-ui";
  ctx.textBaseline = "middle";
  const x = clamp(point[0] + 9, 7, Math.max(7, w - ctx.measureText(text).width - 7));
  const y = clamp(point[1] + dy, 10, h - 10);
  ctx.lineWidth = 4;
  ctx.strokeStyle = "#0b1016";
  ctx.strokeText(text, x, y);
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
}

function drawGrid(ctx, item, index, project) {
  const [a, b] = rotorBasis(item.gravity_up);
  const origin = sub(item.positions[index], mul(item.gravity_up, 0.85));
  const radius = 3;
  for (let step = -radius; step <= radius; step++) {
    const alongA = add(origin, mul(a, step));
    const alongB = add(origin, mul(b, step));
    path(ctx, [sub(alongA, mul(b, radius)), add(alongA, mul(b, radius))].map(project), "#344253");
    path(ctx, [sub(alongB, mul(a, radius)), add(alongB, mul(a, radius))].map(project), "#344253");
  }
}

function drawOrbit() {
  const { ctx, w, h } = surface(orbitCanvas);
  const item = sample();
  const index = frame().index;
  const mode = $("view-mode").value;
  const basis = orbitBasis();
  const frustum = mode === "overview" ? cameraFrustum(item) : null;
  let project;
  if (frustum) {
    const perspective = $("orbit-projection").value === "perspective";
    const overview = makeOverviewProject(frustum, [...item.positions, ...(item.truth_positions ?? [])], w, h, basis, perspective);
    project = overview.project;
    drawFrustum(ctx, frustum, project, overview.viewDirection, item.positions[index]);
  } else if (mode === "focus") {
    project = makeFocusProject(item, index, w, h, basis);
    drawGrid(ctx, item, index, project);
  } else {
    const coords = cameraTransform(w, h, item, index);
    project = (point) => coords.map(frameProject(point, item));
  }
  if (item.truth_positions) path(ctx, item.truth_positions.map(project), colors.truth, 1.6, [4, 4]);
  path(ctx, item.positions.map(project), "#5ee8cf78", 1.3, [5, 3]);
  path(ctx, item.positions.slice(0, index + 1).map(project), colors.pose, 1.9);
  marker(ctx, project(item.positions[0]), colors.history, 2.5);
  drawBody(ctx, item, index, project, true);
  drawTruth(ctx, item, index, project);
  if (frustum) {
    const eye = project(frustum.origin);
    const target = project(item.positions[index]);
    const topCorner = frustum.corners.map(project).reduce((top, corner) => corner[1] < top[1] ? corner : top);
    marker(ctx, eye, colors.frustum, 4);
    orbitLabel(ctx, frame().camera ? "Anchor camera" : "Event camera", eye, colors.frustum, w, h, 14);
    orbitLabel(ctx, "Image bounds", topCorner, colors.frustum, w, h, -12);
    orbitLabel(ctx, "UAV", target, colors.pose, w, h, 13);
  }
}

function stop() {
  if (state.play !== null) clearTimeout(state.play);
  state.play = null;
  $("play").textContent = "Play";
}

function updateFrame() {
  const item = sample();
  const index = frame().index;
  const up = item.up_over_time[index];
  $("time").value = state.frame;
  $("elapsed").textContent = `${Math.round(item.times[index] * 1000)} ms`;
  $("position").textContent = format(item.positions[index], 2);
  $("up").textContent = format(up, 3);
  $("tilt").textContent = `${degrees(Math.acos(clamp(dot(up, item.gravity_up), -1, 1))).toFixed(1)}°`;
  $("velocity").textContent = format(item.velocity_over_time[index], 2);
  $("acceleration").textContent = format(item.acceleration_over_time[index], 2);
  if (item.truth_positions) {
    const meters = norm(sub(item.positions[index], item.truth_positions[index])) * item.diameter_m;
    const tilt = degrees(Math.acos(clamp(dot(up, item.truth_up[index]), -1, 1)));
    $("truth-error").textContent = `${meters.toFixed(2)} m / ${tilt.toFixed(1)}°`;
  }
  drawCamera();
  drawOrbit();
}

function resetView() {
  const mode = $("view-mode").value;
  const overview = mode === "overview";
  Object.assign(state, { yaw: overview ? -1.08 : -0.75, pitch: overview ? 0.28 : 0.36, zoom: 1 });
  orbitCanvas.classList.toggle("orbital", mode !== "camera");
  $("orbit-projection").hidden = !overview;
  $("orbit-status").textContent = {
    overview: "The purple dashed line is the optical axis. The teal dashed line points to the UAV. Drag to orbit, scroll to zoom.",
    focus: "Drag to orbit, scroll to zoom. The dashed arrow is scene up.",
    camera: "View through the event camera using its focal length and principal point.",
  }[mode];
  drawOrbit();
}

function updateExample() {
  stop();
  state.frame = 0;
  const item = sample();
  $("time").max = item.frames.length - 1;
  $("scene").textContent = `${item.scene.replaceAll("_", " ")} · ${item.annotation_source ?? "cleaned tracks"}`;
  $("angular-velocity").textContent = format(item.angular_velocity, 2);
  $("thrust").textContent = item.specific_thrust.toFixed(2);
  $("error").textContent = `${item.ade_px.toFixed(1)} / ${item.fde_px.toFixed(1)} px`;
  $("intrinsics").textContent = `${format(item.focal, 0)} / ${format(item.principal_point, 0)}`;
  $("truth-legend").hidden = $("truth-metric").hidden = !item.truth_positions;
  $("event-figure").hidden = !item.event_preview;
  if (item.event_preview) $("event-image").src = item.event_preview;
  const context = item.event_context;
  $("event-context-figure").hidden = $("event-crop-control").hidden = !context;
  $("event-label").textContent = context ? `${context.crop_size.join(" × ")} model input` : `${data.event_window_ms} ms event cutout at anchor`;
  if (context) {
    $("event-context-image").src = context.url;
    const duration = (context.window_us[1] - context.window_us[0]) / 1000;
    $("event-context-label").textContent = `${duration} ms before anchor · ${context.sensor_extent.map(Math.round).join(" × ")} sensor px inside crop`;
  }
  resetView();
  updateFrame();
}

function playNext() {
  const frames = sample().frames;
  if (state.frame >= frames.length - 1) { stop(); return; }
  const current = frames[state.frame], next = frames[state.frame + 1];
  const match = next[$("rgb-kind").value];
  if (match) imageFor(match.url);
  state.play = setTimeout(() => { state.frame++; updateFrame(); playNext(); },
    Math.max(20, (next.time_s - current.time_s) * 1000));
}

$("run").textContent = data.run_label ?? `${data.split === "val" ? "Held-out sequences" : "Training sequences"} · ${data.forecast_ms} ms forecast · epoch ${data.epoch}`;
if (data.title) document.title = $("title").textContent = data.title;
if (data.notes) $("notes").textContent = data.notes;
if (data.box_comparison) {
  $("box-comparison").querySelector("a").href = data.box_comparison;
  $("box-comparison").hidden = false;
}
if (data.title) {
  $("pose-heading").textContent = "3D pose and simulator truth";
  $("crop").checked = true;
  $("rgb-kind").options[0].textContent = "RGB + forecast";
  $("rgb-kind").options[1].textContent = data.box_mode === "swept" ? "RGB + swept box" : "RGB + native box";
  if (data.box_mode === "swept") $("rgb-kind").add(new Option("RGB + instantaneous box", "instant_rgb"));
}
for (let i = 0; i < data.examples.length; i++) {
  const item = data.examples[i];
  $("example").add(new Option(item.label ?? `Seq ${item.sequence} · Track ${item.track_id} · ${item.anchor_time_s.toFixed(2)} s`, i));
}
$("example").addEventListener("change", (event) => { state.example = Number(event.target.value); updateExample(); });
$("time").addEventListener("input", (event) => { stop(); state.frame = Number(event.target.value); updateFrame(); });
$("play").addEventListener("click", () => {
  if (state.play !== null) { stop(); return; }
  if (state.frame === sample().frames.length - 1) { state.frame = 0; updateFrame(); }
  $("play").textContent = "Pause";
  playNext();
});
$("rgb-kind").addEventListener("change", drawCamera);
$("overlay").addEventListener("change", drawCamera);
$("history").addEventListener("change", drawCamera);
$("event-crop").addEventListener("change", drawCamera);
$("crop").addEventListener("change", updateFrame);
$("view-mode").addEventListener("change", resetView);
$("orbit-projection").addEventListener("change", drawOrbit);
$("reset").addEventListener("click", resetView);
orbitCanvas.addEventListener("pointerdown", (event) => {
  if ($("view-mode").value === "camera") return;
  state.drag = [event.clientX, event.clientY];
  orbitCanvas.setPointerCapture(event.pointerId);
});
orbitCanvas.addEventListener("pointermove", (event) => {
  if (!state.drag) return;
  state.yaw += (event.clientX - state.drag[0]) * 0.009;
  state.pitch = clamp(state.pitch + (event.clientY - state.drag[1]) * 0.009, -1.5, 1.5);
  state.drag = [event.clientX, event.clientY];
  drawOrbit();
});
orbitCanvas.addEventListener("lostpointercapture", () => { state.drag = null; });
orbitCanvas.addEventListener("wheel", (event) => {
  if ($("view-mode").value === "camera") return;
  event.preventDefault();
  state.zoom = clamp(state.zoom * Math.exp(-0.001 * event.deltaY), 0.35, 3.5);
  drawOrbit();
}, { passive: false });
new ResizeObserver(updateFrame).observe(cameraCanvas);
new ResizeObserver(drawOrbit).observe(orbitCanvas);
updateExample();
