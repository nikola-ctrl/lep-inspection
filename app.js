const btnStart = document.getElementById("btn-start");
const btnStop = document.getElementById("btn-stop");
const btnKill = document.getElementById("btn-kill");
const rosStatusEl = document.getElementById("ros-status");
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
    missionDetailEl.textContent = "Нет связи с сервером";
  }
}

btnStart.addEventListener("click", () => postAction("/api/start"));
btnStop.addEventListener("click", () => postAction("/api/stop"));
btnKill.addEventListener("click", () => postAction("/api/kill"));

function colorStyle(colorRu) {
  const c = (colorRu || "").toLowerCase();
  if (c.includes("красн")) return { fill: "#d32f2f", sw: "sw-red" };
  if (c.includes("коричн")) return { fill: "#8b4513", sw: "sw-brown" };
  return { fill: "#222222", sw: "sw-black" };
}

function renderTable(insulators) {
  if (!insulators || insulators.length === 0) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty">Нет данных</td></tr>';
    return;
  }
  const rows = insulators.map((ins) => {
    const st = colorStyle(ins.color);
    return `
      <tr>
        <td>${ins.pylon_id}</td>
        <td>(${Number(ins.pylon_x).toFixed(2)}, ${Number(ins.pylon_y).toFixed(2)})</td>
        <td>${ins.insulator_number}</td>
        <td><i class="swatch ${st.sw}"></i>${ins.color}</td>
        <td>${ins.state}</td>
      </tr>
    `;
  });
  tbody.innerHTML = rows.join("");
}

function drawMap(state) {
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const worldMin = -9.0;
  const worldMax = 9.0;
  const span = worldMax - worldMin;
  const pad = 30;
  const size = Math.min(W - 2 * pad, H - 2 * pad);
  const offX = (W - size) * 0.5;
  const offY = (H - size) * 0.5;

  const toPx = (wx, wy) => [
    offX + ((wx - worldMin) / span) * size,
    offY + ((worldMax - wy) / span) * size,
  ];

  // Сетка 1 м
  ctx.strokeStyle = "#ebebeb";
  ctx.lineWidth = 1;
  for (let g = -8; g <= 8; g++) {
    const [gx0, gy0] = toPx(g, -8.5);
    const [gx1, gy1] = toPx(g, 8.5);
    ctx.beginPath(); ctx.moveTo(gx0, gy0); ctx.lineTo(gx1, gy1); ctx.stroke();

    const [hx0, hy0] = toPx(-8.5, g);
    const [hx1, hy1] = toPx(8.5, g);
    ctx.beginPath(); ctx.moveTo(hx0, hy0); ctx.lineTo(hx1, hy1); ctx.stroke();
  }

  // Маркеры ArUco
  const markerPx = Math.max(4, (0.36 / span) * size);
  ctx.fillStyle = "#e0e0e0";
  ctx.strokeStyle = "#bdbdbd";
  ctx.lineWidth = 0.7;
  for (const m of state.aruco_map || []) {
    const [mx, my] = toPx(m.x, m.y);
    ctx.fillRect(mx - markerPx / 2, my - markerPx / 2, markerPx, markerPx);
    ctx.strokeRect(mx - markerPx / 2, my - markerPx / 2, markerPx, markerPx);
  }

  // Начало координат и оси X/Y
  const [ox, oy] = toPx(0, 0);
  const [ax, ay] = toPx(1.5, 0);
  const [bx, by] = toPx(0, 1.5);
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#c62828";
  ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ax, ay); ctx.stroke();
  ctx.strokeStyle = "#2e7d32";
  ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(bx, by); ctx.stroke();

  ctx.fillStyle = "#222";
  ctx.font = "11px Arial, sans-serif";
  ctx.fillText("0,0", ox + 5, oy + 13);
  ctx.fillStyle = "#c62828"; ctx.fillText("X", ax + 4, ay + 4);
  ctx.fillStyle = "#2e7d32"; ctx.fillText("Y", bx - 4, by - 5);

  // Схема проводов
  ctx.strokeStyle = "#888";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 4]);
  for (const spanObj of state.wire_spans || []) {
    for (const w of spanObj.wires || []) {
      const [sx, sy] = toPx(w.start[0], w.start[1]);
      const [ex, ey] = toPx(w.end[0], w.end[1]);
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
    }
  }
  ctx.setLineDash([]);

  // Группировка найденных изоляторов по опорам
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

  const slotOffsetsPx = {
    1: [24, -18],
    2: [-24, -18],
    3: [-24, 18],
    4: [24, 18],
  };

  for (const pylon of pylonMap.values()) {
    const [px, py] = toPx(pylon.x, pylon.y);

    ctx.fillStyle = "#1976d2";
    ctx.strokeStyle = "#0d47a1";
    ctx.lineWidth = 1.5;
    ctx.fillRect(px - 6, py - 6, 12, 12);
    ctx.strokeRect(px - 6, py - 6, 12, 12);

    ctx.fillStyle = "#111";
    ctx.font = "bold 11px Arial, sans-serif";
    ctx.fillText(`${pylon.id} (${pylon.x.toFixed(2)}, ${pylon.y.toFixed(2)})`, px - 36, py - 30);

    for (const ins of pylon.insulators) {
      const [dx, dy] = slotOffsetsPx[ins.insulator_number] || [0, 0];
      const ix = px + dx;
      const iy = py + dy;
      const st = colorStyle(ins.color);

      ctx.strokeStyle = "#999";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ix, iy); ctx.stroke();

      ctx.fillStyle = st.fill;
      ctx.strokeStyle = "#222";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(ix, iy, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      ctx.fillStyle = "#fff";
      ctx.font = "bold 10px Arial, sans-serif";
      ctx.fillText(String(ins.insulator_number), ix - 3, iy + 3.5);

      ctx.fillStyle = "#222";
      ctx.font = "10px Arial, sans-serif";
      const labelX = dx >= 0 ? ix + 11 : ix - 56;
      ctx.fillText(ins.state, labelX, iy + 3);
    }
  }

  // Положение дрона
  if (state.drone_pose) {
    const [dx, dy] = toPx(state.drone_pose.x, state.drone_pose.y);
    const yaw = state.drone_pose.yaw || 0;
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate(-yaw);
    ctx.fillStyle = "#1565c0";
    ctx.strokeStyle = "#0d47a1";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(10, 0);
    ctx.lineTo(-6, -6);
    ctx.lineTo(-3, 0);
    ctx.lineTo(-6, 6);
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

    rosStatusEl.textContent = state.ros2_connected ? "подключён" : "нет подключения";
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
    rosStatusEl.textContent = "нет связи с сервером";
  }
}

refreshState();
setInterval(refreshState, 500);
