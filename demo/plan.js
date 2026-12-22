// Floor plan: devices light up when they run. Display only.
window.makePlan = function (host, layout, units) {
  const NS = "http://www.w3.org/2000/svg", S = 100;
  const el = (name, attrs, parent, text) => {
    const n = document.createElementNS(NS, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    parent.append(n);
    return n;
  };
  const H = layout.house, o = layout.outdoor_unit, r = layout.reservoir, d = layout.door;
  const svg = el("svg", { viewBox: `-35 -40 ${(H.length + 1.0) * S} ${H.width * S + 75}`, role: "img", "aria-label": "Greenhouse floor plan" }, host);
  const box = (b, attrs) => el("rect", { x: b.x * S, y: b.y * S, width: b.w * S, height: b.d * S, ...attrs }, svg);
  el("rect", { x: 0, y: 0, width: H.length * S, height: H.width * S, fill: "#fbfcfa", stroke: "#3c423c", "stroke-width": 4 }, svg);
  el("line", { x1: d.x * S, x2: (d.x + d.w) * S, y1: 0, y2: 0, stroke: "#fbfcfa", "stroke-width": 6 }, svg);
  el("text", { x: (d.x + d.w / 2) * S, y: -8, "text-anchor": "middle", "font-size": 11, fill: "#5c5f5b" }, svg, "door");
  layout.benches.forEach(b => {
    box(b, { fill: "#dcebd6", stroke: "#8fae84" });
    for (let i = 0; i < 12; i++) for (let j = 0; j < 5; j++)
      el("circle", { cx: (b.x + (i + .5) * b.w / 12) * S, cy: (b.y + (j + .5) * b.d / 5) * S, r: 5, fill: "#7fb069" }, svg);
  });
  el("text", { x: 160, y: 154, "text-anchor": "middle", "font-size": 11, fill: "#5c5f5b" }, svg, "aisle 0.5 m");
  const tank = box(r, { stroke: "#2b5d86", "stroke-width": 2, "stroke-dasharray": "5 3" });
  box(o, { fill: "#eceeeb", stroke: "#6b716a" });
  el("text", { x: (o.x + o.w / 2) * S, y: (o.y + o.d) * S + 14, "text-anchor": "middle", "font-size": 11, fill: "#5c5f5b" }, svg, "outdoor unit");
  el("text", { x: H.length * S / 2, y: H.width * S + 24, "text-anchor": "middle", "font-size": 12, fill: "#5c5f5b" }, svg,
    `${H.length} m × ${H.width} m × ${H.height} m, 8 m² growing area (layout draft)`);
  const marks = units.map(u => {
    const p = layout.devices[u.ids[0]], cx = (p.x + p.w / 2) * S, cy = (p.y + p.d / 2) * S;
    const halo = el("circle", { cx, cy, r: 24, fill: "#ffd23f", opacity: 0 }, svg);
    const dot = el("circle", { cx, cy, r: 13, stroke: "#191919", "stroke-width": 1.5 }, svg);
    el("text", { x: cx, y: cy + 4.5, "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: "#191919" }, svg, u.n);
    return { halo, dot };
  });
  return {
    root: svg,
    update(f) {
      tank.setAttribute("fill", f.waterColor);
      f.units.forEach((s, i) => {
        marks[i].halo.setAttribute("opacity", s.on ? .25 + .5 * s.level : 0);
        marks[i].dot.setAttribute("fill", s.on ? s.color : "#d9dcd8");
      });
    },
    draw() {},
  };
};
