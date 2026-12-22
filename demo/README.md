# Demo replay

Open `demo/index.html` in a browser (no server or internet needed). Space plays and pauses, drag turns the 3D view, the wheel zooms.
Direct links: `index.html?s=heatwave&view=plan&t=96&play=1` (`s`: danang_summer, heatwave, degraded; `view`: 3d, plan, table; `t`: 15-minute step).
If the browser has no WebGL, the floor plan is shown instead.

- `export_replay.py` runs the physical simulator and writes `replay_data.js`. Run it again after any model or controller change.
- `layout.json` is the layout draft. Positions are for display only; run the exporter after editing it.
- The left side is controller A (threshold), the right side is controller D (carbon-aware adaptive).
- The numbers are energy differences, not verified savings: no run passes every crop criterion.
- Jeju, January is computed and printed but not on the page (`on_page=False`): the adaptive run needs retuning first.
- `vendor/three.min.js` is three.js r158 (MIT licence).
