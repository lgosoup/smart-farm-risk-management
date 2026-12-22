// 3D view: display only, no physics. Geometry comes from layout.json.
// Layout axes (x length, y width, z height) map to three.js (x, z, y).
window.camState = { yaw: -0.62, pitch: 0.52, dist: 7.6 };   // shared, so both panels turn together
window.make3D = function (host, layout, units) {
  const T = window.THREE, H = layout.house;
  const renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  host.append(renderer.domElement);
  const scene = new T.Scene(), cam = new T.PerspectiveCamera(38, 1, .1, 60);
  const sky = new T.HemisphereLight(0xffffff, 0x8a8f7d, 1.2), sun = new T.DirectionalLight(0xfff2d8, 1);
  sun.position.set(4, 7, 3); scene.add(sky, sun);
  const root = new T.Group(); root.position.set(-H.length / 2, 0, -H.width / 2); scene.add(root);
  const mat = (color, extra) => new T.MeshStandardMaterial({ color, roughness: .8, ...extra });
  const box = (x, y, z, w, d, h, m) => {
    const b = new T.Mesh(new T.BoxGeometry(w, h, d), m);
    b.position.set(x + w / 2, z + h / 2, y + d / 2); root.add(b); return b;
  };
  box(-1.5, -1.5, -.06, H.length + 3, H.width + 3, .05, mat(0xb9c2ad));
  box(0, 0, -.01, H.length, H.width, .02, mat(0xd8d8d0));

  // frame and film
  const wall = 1.95, steel = mat(0x9aa39c, { metalness: .4 });
  const bar = (a, b) => {
    const A = new T.Vector3(...a), B = new T.Vector3(...b), v = B.clone().sub(A);
    const m = new T.Mesh(new T.CylinderGeometry(.018, .018, v.length(), 6), steel);
    m.position.copy(A).addScaledVector(v, .5);
    m.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), v.normalize()); root.add(m);
  };
  for (let i = 0; i <= 4; i++) {
    const x = i * H.length / 4;
    bar([x, 0, 0], [x, wall, 0]); bar([x, 0, H.width], [x, wall, H.width]);
    bar([x, wall, 0], [x, H.height, H.width / 2]); bar([x, wall, H.width], [x, H.height, H.width / 2]);
  }
  bar([0, wall, 0], [H.length, wall, 0]); bar([0, wall, H.width], [H.length, wall, H.width]);
  bar([0, H.height, H.width / 2], [H.length, H.height, H.width / 2]);
  const film = new T.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .1, side: T.DoubleSide, depthWrite: false });
  const quad = (...p) => {
    const g = new T.BufferGeometry().setFromPoints([0, 1, 2, 0, 2, 3].map(i => new T.Vector3(...p[i])));
    root.add(new T.Mesh(g, film));
  };
  quad([0, 0, 0], [H.length, 0, 0], [H.length, wall, 0], [0, wall, 0]);
  quad([0, 0, H.width], [H.length, 0, H.width], [H.length, wall, H.width], [0, wall, H.width]);
  quad([0, wall, 0], [H.length, wall, 0], [H.length, H.height, H.width / 2], [0, H.height, H.width / 2]);
  quad([0, wall, H.width], [H.length, wall, H.width], [H.length, H.height, H.width / 2], [0, H.height, H.width / 2]);

  // benches and plants
  const white = mat(0xf2f3ef), leg = mat(0x8d938c);
  const leaf = new T.InstancedMesh(new T.SphereGeometry(.085, 7, 5), mat(0x4f9a43, { flatShading: true }), layout.benches.length * 12 * 5 * 3);
  const M = new T.Matrix4(); let n = 0;
  layout.benches.forEach(b => {
    box(b.x + .03, b.y + .03, b.z - .08, b.w - .06, b.d - .06, .08, white);
    [[.1, .1], [b.w - .16, .1], [.1, b.d - .16], [b.w - .16, b.d - .16]].forEach(([dx, dy]) => box(b.x + dx, b.y + dy, 0, .05, .05, b.z - .08, leg));
    for (let i = 0; i < 12; i++) for (let j = 0; j < 5; j++) for (let k = 0; k < 3; k++) {
      const a = i * 1.7 + j * 2.3 + k * 2.1;
      M.makeScale(1, .75, 1);
      M.setPosition(b.x + (i + .5) * b.w / 12 + .045 * Math.cos(a), b.z + .06 + .045 * k, b.y + (j + .5) * b.d / 5 + .045 * Math.sin(a));
      leaf.setMatrixAt(n++, M);
    }
  });
  root.add(leaf);

  // reservoir: water colour follows water temperature
  const r = layout.reservoir, water = mat(0x3b82c4, { roughness: .3 });
  box(r.x, r.y, 0, r.w, r.d, r.h, water); box(r.x - .02, r.y - .02, r.h, r.w + .04, r.d + .04, .03, white);
  const o = layout.outdoor_unit; box(o.x, o.y, 0, o.w, o.d, o.h, white);
  const od = new T.Mesh(new T.CylinderGeometry(.24, .24, .02, 24), leg);
  od.rotation.z = Math.PI / 2; od.position.set(o.x + o.w + .01, o.h / 2, o.y + o.d / 2); root.add(od);

  // devices with numbered labels
  const label = text => {
    const c = document.createElement("canvas"); c.width = c.height = 64;
    const tex = new T.CanvasTexture(c), s = new T.Sprite(new T.SpriteMaterial({ map: tex, depthTest: false }));
    s.scale.set(.27, .27, 1); s.renderOrder = 9;
    let last;
    s.userData.paint = col => {
      if (col === last) return; last = col;
      const g = c.getContext("2d"); g.clearRect(0, 0, 64, 64);
      g.beginPath(); g.arc(32, 32, 28, 0, 7); g.fillStyle = col; g.fill(); g.lineWidth = 3; g.strokeStyle = "#191919"; g.stroke();
      g.fillStyle = "#191919"; g.font = "bold 36px Segoe UI, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, 32, 34);
      tex.needsUpdate = true;
    };
    return s;
  };
  const devs = units.map(u => {
    const p = layout.devices[u.ids[0]], m = mat(0xc9cdc8);
    const body = box(p.x, p.y, p.z, p.w, p.d, p.h, m), tag = label(u.n);
    tag.position.set(p.x + p.w / 2, p.z + p.h + .2, p.y + p.d / 2); root.add(tag);
    return { m, body, tag, fan: null };
  });
  const fi = units.findIndex(u => u.ids[0] === "vent_fan"), fp = layout.devices.vent_fan, blades = new T.Group();
  for (let i = 0; i < 4; i++) { const b = new T.Mesh(new T.BoxGeometry(.02, .4, .09), leg); b.rotation.x = i * Math.PI / 4; blades.add(b); }
  blades.position.set(fp.x + fp.w + .03, fp.z + fp.h / 2, fp.y + fp.d / 2); root.add(blades);

  // moving dots: air from the heat pump, air through the fan
  const stream = (count, size) => {
    const g = new T.BufferGeometry(); g.setAttribute("position", new T.BufferAttribute(new Float32Array(count * 3), 3));
    const pts = new T.Points(g, new T.PointsMaterial({ size, transparent: true, opacity: .75, depthWrite: false }));
    pts.frustumCulled = false; root.add(pts); return pts;
  };
  const hi = units.findIndex(u => u.ids[0].startsWith("heat_pump")), hp = layout.devices.heat_pump_cool;
  const hpAir = stream(70, .06), fanAir = stream(30, .05);
  fanAir.material.color.set(0x7b8f86);
  const flow = (pts, t, fn) => {
    const a = pts.geometry.attributes.position;
    for (let i = 0; i < a.count; i++) a.setXYZ(i, ...fn(i, (t + i * .618034) % 1));
    a.needsUpdate = true;
  };

  let drag = null; const dom = renderer.domElement, C = window.camState;
  dom.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; dom.setPointerCapture(e.pointerId); });
  dom.addEventListener("pointermove", e => {
    if (!drag) return;
    C.yaw -= (e.clientX - drag[0]) * .006;
    C.pitch = Math.min(1.45, Math.max(.08, C.pitch + (e.clientY - drag[1]) * .005)); drag = [e.clientX, e.clientY];
  });
  dom.addEventListener("pointerup", () => { drag = null; });
  dom.addEventListener("wheel", e => { e.preventDefault(); C.dist = Math.min(14, Math.max(4, C.dist * (1 + e.deltaY * .001))); }, { passive: false });

  let frame = null, spin = 0, last = 0, W = 0, Hh = 0;
  const day = new T.Color(0xdcebf3), night = new T.Color(0x3a4a5e), bg = new T.Color();
  return {
    root: dom,
    update(f) {
      frame = f; water.color.set(f.waterColor);
      const s = Math.min(1, f.solar / 700);
      scene.background = bg.lerpColors(night, day, Math.min(1, s * 2.5));
      sky.intensity = 1.1 + 1.1 * s; sun.intensity = .3 + 2.2 * s;
      f.units.forEach((u, i) => {
        devs[i].tag.userData.paint(u.on ? u.color : "#d9dcd8");
        devs[i].m.color.set(u.on ? u.color : 0xc9cdc8);
        devs[i].m.emissive.set(u.on ? u.color : 0); devs[i].m.emissiveIntensity = u.on ? .15 + .45 * u.level : 0;
      });
    },
    draw(now) {
      if (!frame) return;
      const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return;
      if (w !== W || h !== Hh) { renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); W = w; Hh = h; }
      const dt = Math.min(.1, (now - last) / 1000); last = now;
      const fan = frame.units[fi], pump = frame.units[hi], t = now / 2600;
      if (fan.on) spin += dt * 14 * fan.level;
      blades.rotation.x = spin;
      hpAir.visible = pump.on; fanAir.visible = fan.on;
      if (pump.on) {
        hpAir.material.color.set(pump.color);
        flow(hpAir, t, (i, k) => [hp.x - k * 2.6, hp.z - .02 - k * k * .75, hp.y + hp.d / 2 + (((i * 37) % 70) / 70 - .5) * (.7 + 1.6 * k)]);
      }
      if (fan.on) flow(fanAir, t, (i, k) => [.75 - k * 1.7, fp.z + fp.h / 2 + (((i * 17) % 30) / 30 - .5) * .4, fp.y + fp.d / 2 + (((i * 11) % 30) / 30 - .5) * .4]);
      const fit = C.dist * Math.max(1, 1.45 / cam.aspect), cp = Math.cos(C.pitch);
      cam.position.set(Math.sin(C.yaw) * cp * fit, 1 + Math.sin(C.pitch) * fit, Math.cos(C.yaw) * cp * fit);
      cam.lookAt(.1, .85, 0);
      renderer.render(scene, cam);
    },
  };
};
