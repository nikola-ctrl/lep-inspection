const btnStart = document.getElementById("btn-start");
const btnStop = document.getElementById("btn-stop");
const btnKill = document.getElementById("btn-kill");
const rosBadge = document.getElementById("ros-badge");
const missionStateEl = document.getElementById("mission-state");
const missionDetailEl = document.getElementById("mission-detail");
const droneCoordsEl = document.getElementById("drone-coords");
const insCountEl = document.getElementById("ins-count");
const tbody = document.getElementById("insulators-tbody");
const canvas = document.getElementById("map-canvas");
const ctx = canvas.getContext("2d");

async function postAction(url) {
  try {
    const res = await fetch(url, { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      missionDetailEl.textContent = data.message || "Ошибка запроса";
    }
    await refreshState();
  } catch (err) {
    missionDetailEl.textContent = "Ошибка связи с сервером";
  }
}

btnStart.addEventListener("click", () => postAction("/api/start"));
btnStop.addEventListener("click", () => postAction("/api/stop"));
btnKill.addEventListener("click", () => postAction("/api/kill"));

function colorStyle(colorRu) {
  const c = (colorRu || "").toLowerCase();
  if (c.includes("красн")) return { fill: "#ef4444", stroke: "#fecaca", pill: "pill-red" };
  if (c.includes("коричн")) return { fill: "#9a4b15", stroke: "#fde68a", pill: "pill-brown" };
  return { fill: "#111827", stroke: "#e2e8f0", pill: "pill-black" };
}

function renderTable(insulators) {
  if (!insulators || insulators.length === 0) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty">Нет данных из топика /insulators</td></tr>';
    return;
  }
  const rows = insulators.map((ins) => {
    const st = colorStyle(ins.color);
    return `
      <tr>
        <td><strong>${ins.pylon_id}</strong></td>
        <td>(${Number(ins.pylon_x).toFixed(2)}, ${Number(ins.pylon_y).toFixed(2)})</td>
        <td><strong>#${ins.insulator_number}</strong></td>
        <td>${ins.color}</td>
        <td><span class="pill ${st.pill}">${ins.state}</span></td>
      </tr>
    `;
  });
  tbody.innerHTML = rows.join("");
}

function drawMap(state) {
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // World range [-9, +9] m mapped cleanly onto canvas
  const worldMin = -9.0;
  const worldMax = 9.0;
  const span = worldMax - worldMin;
  const pad = 34;
  const size = Math.min(W - 2 * pad, H - 2 * pad);
  const offX = (W - size) * 0.5;
  const offY = (H - size) * 0.5;

  const toPx = (wx, wy) => [
    offX + ((wx - worldMin) / span) * size,
    offY + ((worldMax - wy) / span) * size,
  ];

  // 1. Coordinate grid (1 m step)
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let g = -8; g <= 8; g++) {
    const [gx0, gy0] = toPx(g, -8.5);
    const [gx1, gy1] = toPx(g, 8.5);
    ctx.beginPath(); ctx.moveTo(gx0, gy0); ctx.lineTo(gx1, gy1); ctx.stroke();

    const [hx0, hy0] = toPx(-8.5, g);
    const [hx1, hy1] = toPx(8.5, g);
    ctx.beginPath(); ctx.moveTo(hx0, hy0); ctx.lineTo(hx1, hy1); ctx.stroke();
  }

  // 2. ArUco markers from aruco_map
  const markerPx = Math.max(4, (0.36 / span) * size);
  ctx.fillStyle = "rgba(148, 163, 184, 0.28)";
  ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
  ctx.lineWidth = 0.8;
  for (const m of state.aruco_map || []) {
    const [mx, my] = toPx(m.x, m.y);
    ctx.fillRect(mx - markerPx / 2, my - markerPx / 2, markerPx, markerPx);
    ctx.strokeRect(mx - markerPx / 2, my - markerPx / 2, markerPx, markerPx);
  }

  // 3. Origin (0, 0) + X/Y axes of aruco_map
  const [ox, oy] = toPx(0, 0);
  const [ax, ay] = toPx(1.5, 0);
  const [bx, by] = toPx(0, 1.5);
  ctx.lineWidth = 2.2;
  ctx.strokeStyle = "#ef4444";
  ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ax, ay); ctx.stroke();
  ctx.strokeStyle = "#22c55e";
  ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(bx, by); ctx.stroke();
  ctx.fillStyle = "#f8fafc";
  ctx.font = "11px sans-serif";
  ctx.fillText("O(0,0)", ox + 6, oy + 14);
  ctx.fillStyle = "#f87171"; ctx.fillText("+X", ax + 4, ay + 4);
  ctx.fillStyle = "#4ade80"; ctx.fillText("+Y", bx - 8, by - 6);

  // Схема проводов
  ctx.strokeStyle = "rgba(148, 163, 184, 0.72)";
  ctx.lineWidth = 1.6;
  ctx.setLineDash([5, 4]);
  for (const spanObj of state.wire_spans || []) {
    for (const w of spanObj.wires || []) {
      const [sx, sy] = toPx(w.start[0], w.start[1]);
      const [ex, ey] = toPx(w.end[0], w.end[1]);
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
    }
  }
  ctx.setLineDash([]);

  // 5. Group discovered insulators by pylon_id (STRICTLY from /insulators topic!)
  const pylonMap = new Map();
  for (const ins of state.insulators || []) {
    if (!pylonMap.has(ins.pylon_id)) {
      pylonMap.set(ins.pylon_id, {
        id: ins.pylon_id,
        x: Number(ins.pylon_x),
        y: Number(ins.pylon_y),
        insulators: [],
      });
    }
    pylonMap.get(ins.pylon_id).insulators.push(ins);
  }

  // Draw each detected pylon + its numbered/colored/labeled insulators
  const slotOffsetsPx = {
    1: [24, -18],
    2: [-24, -18],
    3: [-24, 18],
    4: [24, 18],
  };

  for (const pylon of pylonMap.values()) {
    const [px, py] = toPx(pylon.x, pylon.y);

    // Pylon base square
    ctx.fillStyle = "#3b82f6";
    ctx.strokeStyle = "#bfdbfe";
    ctx.lineWidth = 2;
    ctx.fillRect(px - 7, py - 7, 14, 14);
    ctx.strokeRect(px - 7, py - 7, 14, 14);

    // Pylon title & coordinates
    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 11px sans-serif";
    ctx.fillText(`${pylon.id} (${pylon.x.toFixed(2)}, ${pylon.y.toFixed(2)})`, px - 36, py - 32);

    for (const ins of pylon.insulators) {
      const [dx, dy] = slotOffsetsPx[ins.insulator_number] || [0, 0];
      const ix = px + dx;
      const iy = py + dy;
      const st = colorStyle(ins.color);

      // Leader line
      ctx.strokeStyle = "rgba(226,232,240,0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ix, iy); ctx.stroke();

      // Insulator badge circle
      ctx.fillStyle = st.fill;
      ctx.strokeStyle = st.stroke;
      ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.arc(ix, iy, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 10px sans-serif";
      ctx.fillText(String(ins.insulator_number), ix - 3, iy + 3.5);

      // State label
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "10px sans-serif";
      const labelX = dx >= 0 ? ix + 11 : ix - 58;
      ctx.fillText(ins.state, labelX, iy + 3);
    }
  }

  // 6. Live drone marker & heading arrow
  if (state.drone_pose) {
    const [dx, dy] = toPx(state.drone_pose.x, state.drone_pose.y);
    const yaw = state.drone_pose.yaw || 0;
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate(-yaw);
    ctx.fillStyle = "#38bdf8";
    ctx.strokeStyle = "#0c4a6e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(11, 0);
    ctx.lineTo(-7, -7);
    ctx.lineTo(-4, 0);
    ctx.lineTo(-7, 7);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
}

async function refreshState() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    const state = await res.json();

    rosBadge.textContent = state.ros2_connected ? "ROS 2 подключён" : "Автономный режим (без ROS 2)";
    rosBadge.className = "badge " + (state.ros2_connected ? "badge-ok" : "badge-muted");

    btnStart.disabled = Boolean(state.mission_running);

    const ms = state.mission_status || {};
    missionStateEl.textContent = ms.state || "idle";
    missionDetailEl.textContent = ms.detail || "—";

    if (state.drone_pose) {
      const p = state.drone_pose;
      droneCoordsEl.textContent = `x=${p.x.toFixed(2)}, y=${p.y.toFixed(2)}, z=${p.z.toFixed(2)} м`;
    } else {
      droneCoordsEl.textContent = "ожидание TF...";
    }

    const insList = state.insulators || [];
    insCountEl.textContent = `${insList.length} / 12`;

    renderTable(insList);
    drawMap(state);
  } catch (err) {
    rosBadge.textContent = "Нет связи с сервером";
    rosBadge.className = "badge badge-muted";
  }
}

refreshState();
setInterval(refreshState, 500);
