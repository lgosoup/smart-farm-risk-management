(() => {
  const D = window.REPLAY, L = D.layout, $ = id => document.getElementById(id);
  const q = new URLSearchParams(location.search);
  const SIDES = [["baseline", "Conventional control", "fixed thresholds", "#f47230"], ["adaptive", "Adaptive control", "learns the facility, carbon-aware", "#257de0"]];
  const NAMES = { water: "Water temp", air: "Air temp", rh: "Humidity", do: "Dissolved O₂" };
  const h = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
  const sgn = x => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(0);

  // the heat pump's two modes are one machine: one marker, two colours
  const units = [];
  for (const id of Object.keys(L.devices)) {
    const d = L.devices[id], u = d.unit && units.find(x => x.unit === d.unit);
    if (u) u.ids.push(id); else units.push({ ids: [id], unit: d.unit, n: String(units.length + 1), name: d.unit === "heat_pump" ? "Heat pump" : d.label });
  }
  const COLOR = { heat_pump_cool: "#5cc8f2", heat_pump_heat: "#ff8a5c", fuel_heater: "#ff8a5c" };

  let sc, step = 0, view = q.get("view") || "3d", playing = false, acc = 0, prev = 0;
  const N = () => sc.runs.baseline.kwh.length;
  const panels = {};

  function band(key, i) {
    const B = D.bounds, light = sc.solar[Math.floor(i / 4)] > 0;
    return key === "water" ? B.water_temperature : key === "air" ? (light ? B.air_day : B.air_night) : key === "rh" ? B.humidity : B.do;
  }
  function waterColor(t) {            // blue up to 25 °C, red at 32 °C
    const k = Math.min(1, Math.max(0, (t - 25) / 7)), a = [59, 130, 196], b = [214, 72, 60];
    return "#" + a.map((v, i) => Math.round(v + (b[i] - v) * k).toString(16).padStart(2, "0")).join("");
  }

  for (const [side, title, sub, color] of SIDES) {
    const view = h("div", { className: "view" }), ev = h("div", { className: "event", hidden: true });
    const devs = h("div", { className: "devs" }), reads = h("dl", { className: "reads" }); reads.style.margin = 0;
    const sw = h("i"); sw.style.background = color;
    $("panels").append(h("section", { className: "panel" }, h("h2", {}, sw, title, h("small", {}, sub)), view, devs, reads));
    const chips = units.map(u => { const t = h("span", {}), c = h("span", {}, h("b", {}, u.n), t); devs.append(c); return { c, t }; });
    const cell = (name) => { const v = h("dd"), s = h("div", { className: "state" }); reads.append(h("div", {}, h("dt", {}, name), v, s)); return { v, s }; };
    const cells = {}; for (const k in NAMES) cells[k] = cell(NAMES[k]);
    cells.power = cell("Power"); cells.kwh = cell("Electricity"); cells.co2 = cell("CO₂");
    let three = null; try { three = make3D(view, L, units); } catch (e) { console.warn("3D is not available, showing the floor plan", e); }
    const plan = makePlan(view, L, units);
    view.append(ev);
    panels[side] = { three, plan, ev, chips, cells };
  }
  if (view === "3d" && !panels.baseline.three) view = "plan";

  // ---- charts
  const NS = "http://www.w3.org/2000/svg";
  const svg = (t, a, p, txt) => { const n = document.createElementNS(NS, t); for (const k in a) n.setAttribute(k, a[k]); if (txt != null) n.textContent = txt; p.append(n); return n; };
  const CH = [["kwh", "Electricity used", "kWh"], ["co2", "CO₂ emitted", "kg"], ["water", "Water temperature", "°C"], ["air", "Air temperature, hourly mean", "°C"]];
  let charts = [];
  // cooling switches every few steps; the hourly mean keeps the air-temperature chart readable
  const trace = (side, key) => { const v = sc.runs[side][key]; return key !== "air" ? v : v.map((_, i) => { const w = v.slice(Math.max(0, i - 3), i + 1); return w.reduce((a, b) => a + b) / w.length; }); };
  function buildCharts() {
    $("charts").replaceChildren();
    charts = CH.map(([key, name, unit]) => {
      const legend = h("span");
      const card = h("div", { className: "chart" }, h("h3", {}, `${name} (${unit})`, legend)); $("charts").append(card);
      const W = Math.max(200, card.clientWidth - 22), H = Math.max(80, card.clientHeight - 32), l = 30, r = 4, t = 6, b = 16;
      const s = svg("svg", { viewBox: `0 0 ${W} ${H}` }, card), all = SIDES.flatMap(([x]) => trace(x, key));
      const banded = key === "water" || key === "air", limits = !banded ? [0] : key === "water" ? D.bounds.water_temperature : [...D.bounds.air_day, ...D.bounds.air_night];
      let lo = Math.min(...all, ...limits), hi = Math.max(...all, ...limits); const pad = (hi - lo) * .06; hi += pad; if (banded) lo -= pad;
      const X = i => l + i / (N() - 1) * (W - l - r), Y = v => H - b - (v - lo) / (hi - lo) * (H - t - b);
      if (banded) {
        let i0 = 0;
        for (let i = 1; i <= N(); i++) if (i === N() || band(key, i)[0] !== band(key, i0)[0]) {
          const [a, z] = band(key, i0); svg("rect", { x: X(i0), width: X(Math.min(i, N() - 1)) - X(i0), y: Y(z), height: Y(a) - Y(z), fill: "#dff0dc" }, s); i0 = i;
        }
      }
      const raw = (hi - lo) / 3, mag = 10 ** Math.floor(Math.log10(raw)), inc = [1, 2, 5, 10].map(k => k * mag).find(k => k >= raw);
      for (let v = Math.ceil(lo / inc) * inc; v <= hi; v += inc) {
        svg("line", { x1: l, x2: W - r, y1: Y(v), y2: Y(v), stroke: "#e3e5e1" }, s); svg("text", { x: l - 4, y: Y(v) + 4, "text-anchor": "end" }, s, String(+v.toFixed(2)));
      }
      for (let d = 0; d < N() / 96; d++) svg("text", { x: X(d * 96) + 2, y: H - 3 }, s, `Day ${d + 1}`);
      for (const m of sc.marks) svg("line", { x1: X(m.step), x2: X(m.step), y1: t, y2: H - b, stroke: "#191919", "stroke-dasharray": "3 3" }, s);
      const lines = SIDES.map(([side, , , c]) => {
        const p = trace(side, key).map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`);
        svg("polyline", { points: p.join(" "), fill: "none", stroke: c, "stroke-width": 1.5, opacity: .25 }, s);
        return { p, side, dot: null, line: svg("polyline", { fill: "none", stroke: c, "stroke-width": 2, "stroke-linejoin": "round" }, s), c };
      });
      const cur = svg("line", { y1: t, y2: H - b, stroke: "#5c5f5b" }, s), hov = svg("line", { y1: t, y2: H - b, stroke: "#5c5f5b", visibility: "hidden" }, s);
      lines.forEach(o => { o.dot = svg("circle", { r: 4, fill: o.c, stroke: "#fff", "stroke-width": 2 }, s); });
      const at = e => { const R = s.getBoundingClientRect(), x = (e.clientX - R.left) / R.width * W; return Math.max(0, Math.min(N() - 1, Math.round((x - l) / (W - l - r) * (N() - 1)))); };
      s.addEventListener("pointermove", e => {
        const i = at(e); hov.setAttribute("x1", X(i)); hov.setAttribute("x2", X(i)); hov.setAttribute("visibility", "visible");
        const tip = $("tip"); tip.replaceChildren(h("p", {}, clock(i)), ...SIDES.map(([side, nm, , c]) => { const k = h("i"); k.style.background = c; return h("p", {}, k, h("b", {}, `${trace(side, key)[i].toFixed(1)} ${unit}`), nm); }));
        tip.hidden = false; tip.style.left = Math.min(innerWidth - tip.offsetWidth - 8, e.clientX + 14) + "px"; tip.style.top = e.clientY - tip.offsetHeight - 10 + "px";
      });
      s.addEventListener("pointerleave", () => { $("tip").hidden = true; hov.setAttribute("visibility", "hidden"); });
      s.addEventListener("click", e => { step = at(e); render(); });
      if (banded) legend.textContent = "green = target range";
      return { key, lines, cur, X, legend, banded };
    });
  }

  function clock(i) {
    const m = i * D.step_minutes; return `Day ${Math.floor(m / 1440) + 1}, ${String(Math.floor(m / 60) % 24).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
  }

  function render() {
    const solar = sc.solar[Math.floor(step / 4)], out = sc.outdoor[Math.floor(step / 4)];
    const active = sc.marks.filter(m => step >= m.step).pop();
    for (const [side] of SIDES) {
      const R = sc.runs[side], P = panels[side];
      const f = { solar, waterColor: waterColor(R.water[step]), units: units.map(u => {
        const id = u.ids.reduce((a, b) => (R.output[b][step] > R.output[a][step] ? b : a)), level = Math.min(1, R.output[id][step]);
        return { id, level, on: level > .02, color: COLOR[id] || "#ffd23f" };
      }) };
      f.units.forEach((s, i) => {
        P.chips[i].c.className = s.on ? "on" : "";
        const mode = units[i].ids.length > 1 && s.on ? (s.id.endsWith("cool") ? " cooling" : " heating") : "";
        P.chips[i].t.textContent = units[i].name + mode + (s.on ? (s.level < .98 ? ` ${Math.round(s.level * 100)}%` : " on") : " off");
      });
      for (const k in NAMES) {
        const [lo, hi] = band(k, step), bad = R.outside[k][step], c = P.cells[k];
        c.v.textContent = R[k][step].toFixed(1) + ({ rh: "%", do: " mg/L" }[k] || " °C");
        c.s.className = "state " + (bad ? "out" : "in");
        c.s.textContent = bad ? (lo != null && R[k][step] < lo ? `▼ below ${lo}` : `▲ above ${hi}`) : "✓ in range";
      }
      P.cells.power.v.textContent = Math.round(R.power[step]) + " W";
      P.cells.kwh.v.textContent = R.kwh[step].toFixed(1) + " kWh"; P.cells.co2.v.textContent = R.co2[step].toFixed(1) + " kg";
      if (side === "adaptive") for (const k of ["kwh", "co2"]) {
        const b = sc.runs.baseline[k][step]; d = R[k][step] - b;
        // a ratio of two near-zero totals means nothing: show the plain difference on day 1
        P.cells[k].s.textContent = step < 96 ? `${d < 0 ? "−" : "+"}${Math.abs(d).toFixed(1)} vs conv.` : `${sgn(100 * d / b)}% vs conv.`;
      }
      P.ev.hidden = !active; if (active) P.ev.textContent = active.text;
      P.three?.update(f); P.plan.update(f);
    }
    for (const c of charts) {
      c.cur.setAttribute("x1", c.X(step)); c.cur.setAttribute("x2", c.X(step));
      for (const o of c.lines) { o.line.setAttribute("points", o.p.slice(0, step + 1).join(" ")); const [x, y] = o.p[step].split(","); o.dot.setAttribute("cx", x); o.dot.setAttribute("cy", y); }
    }
    $("time").value = step; $("clock").textContent = `${clock(step)}  ·  ${out.toFixed(0)} °C outside`;
  }

  function buildTable() {
    const pc = x => `${Math.round(x * 100)}%`, row = (tag, cells) => h("tr", {}, ...cells.map(c => h(tag, {}, c))), T = h("table");
    T.append(row("th", ["Scenario", "Controller", "Electricity", "CO₂", "Water temp in range", "Hottest water", "Air temp in range", "Humidity in range", "Dissolved O₂ in range"]));
    for (const s of D.scenarios) for (const [side, name] of SIDES) {
      const r = s.runs[side], m = r.summary, b = s.runs.baseline.summary, d = k => side === "adaptive" ? ` (${sgn(100 * (m[k] / b[k] - 1))}%)` : "";
      T.append(row("td", [s.title, name, `${m.kwh.toFixed(1)} kWh${d("kwh")}`, `${m.co2.toFixed(1)} kg${d("co2")}`, pc(m.in_range.water), `${Math.max(...r.water).toFixed(1)} °C`, pc(m.in_range.air), pc(m.in_range.rh), pc(m.in_range.do)]));
    }
    const [lo] = D.bounds.dli;
    $("table").replaceChildren(T,
      h("p", {}, "3-day runs, basil, same weather, equipment and starting state for both controllers. Percentages in range count 15-minute steps inside the crop's target range."),
      h("p", {}, `No run meets every crop criterion, so these are energy differences, not verified savings. The greenhouse has no lamps or dehumidifier: daily light stays below ${lo} mol/m² and humidity is high at night with either controller.`),
      h("p", {}, "EC and pH are held constant in this model, so dosing and fresh water do not run and are not scored here."));
  }

  function setView(v) {
    view = v; const table = v === "table";
    $("panels").hidden = table; $("table").hidden = !table;
    for (const p of Object.values(panels)) { if (p.three) p.three.root.style.display = v === "3d" ? "" : "none"; p.plan.root.style.display = v === "plan" ? "" : "none"; }
    for (const b of $("views").children) b.setAttribute("aria-pressed", b.value === v);
  }
  function setScenario(id) {
    sc = D.scenarios.find(s => s.id === id) || D.scenarios[0]; step = 0; acc = 0;
    for (const b of $("scenarios").children) b.setAttribute("aria-pressed", b.value === sc.id);
    $("note").textContent = sc.note + " Basil, 3 days. Same weather, equipment and starting state on both sides.";
    $("time").max = N() - 1;
    $("marks").replaceChildren(...sc.marks.map(m => { const s = h("span", {}, m.text); s.style.left = m.step / (N() - 1) * 100 + "%"; return s; }));
    buildCharts(); render();
  }
  function play(on) { playing = on; $("play").textContent = on ? "Pause" : "Play"; if (on && step >= N() - 1) step = 0; }

  D.scenarios.forEach(s => $("scenarios").append(h("button", { type: "button", value: s.id, onclick: () => setScenario(s.id) }, s.title)));
  [["3d", "3D"], ["plan", "Floor plan"], ["table", "Results table"]].forEach(([v, t]) => $("views").append(h("button", { type: "button", value: v, disabled: v === "3d" && !panels.baseline.three, onclick: () => setView(v) }, t)));
  $("play").onclick = () => play(!playing);
  $("time").oninput = e => { step = +e.target.value; render(); };
  addEventListener("keydown", e => { if (e.code === "Space" && !/BUTTON|SELECT|INPUT/.test(e.target.tagName)) { e.preventDefault(); play(!playing); } });
  let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { buildCharts(); render(); }, 150); });
  buildTable(); setView(view); setScenario(q.get("s"));
  if (q.has("t")) { step = Math.min(N() - 1, +q.get("t") || 0); render(); }
  play(q.get("play") === "1");
  requestAnimationFrame(function loop(now) {
    const dt = Math.min(.25, (now - prev) / 1000); prev = now;
    if (playing) {
      acc += dt * 4 / +$("speed").value;             // 4 steps are one simulated hour
      const k = Math.floor(acc); if (k) { acc -= k; step = Math.min(N() - 1, step + k); render(); if (step === N() - 1) play(false); }
    }
    if (view === "3d") for (const p of Object.values(panels)) p.three.draw(now);
    requestAnimationFrame(loop);
  });
})();
