using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.UI;

// Left: standard control. Right: our adaptive control (saving or protecting). Same weather, greenhouse and devices.
// Keys: Space play or pause, arrows step a day, 1 saving, 2 protecting, N next file, L language, drag orbit, wheel zoom.
// Command line for checks: -shot FILE -at STEP -mode saving -data NAME -lang en
public class Main : MonoBehaviour
{
    static readonly Color Standard = new Color32(0xf4, 0x72, 0x30, 255), Ours = new Color32(0x25, 0x7d, 0xe0, 255);
    static readonly Color Ink = new Color32(0x19, 0x19, 0x19, 255), Ink2 = new Color32(0x5c, 0x5f, 0x5b, 255), Panel = new Color(1, 1, 1, .93f);
    const int LeftLayer = 8, RightLayer = 9;
    static readonly (string id, string ko, string en)[] Devices = {
        ("heat_pump_cool", "냉방", "Cooling"), ("heat_pump_heat", "난방", "Heating"), ("dehumidifier", "제습", "Dehumidifier"),
        ("grow_light", "LED", "LED lamps"), ("vent_fan", "환기", "Ventilation"), ("shade_curtain", "차광", "Shade") };

    Replay data; string[] files; int file;
    readonly Greenhouse[] houses = new Greenhouse[2]; readonly Camera[] cams = new Camera[2]; readonly Light[] suns = new Light[2];
    readonly Text[] names = new Text[2], reads = new Text[2]; readonly Image[][] chips = new Image[2][];
    readonly List<Text[]> scales = new List<Text[]>();
    readonly List<(LineChart chart, Text title, Func<Replay.Run, float[]> pick, string ko, string en)> charts = new List<(LineChart, Text, Func<Replay.Run, float[]>, string, string)>();
    Text clock, badge, head; Slider slider; Font font; RectTransform canvas;
    string mode = "saving"; bool korean = true, playing = true; float t, yaw = 38, pitch = 24, distance = 8.6f, hold, speed = 8; // steps per second
    string shot; int shotFrames;

    string S(string ko, string en) => korean ? ko : en;
    Replay.Run Run(int side) => data.Find(side == 0 ? "standard" : mode);

    void Start()
    {
        Application.targetFrameRate = 60;
        font = Font.CreateDynamicFontFromOSFont(new[] { "Malgun Gothic", "Segoe UI", "Arial" }, 24);
        files = Directory.GetFiles(Application.streamingAssetsPath, "*.json").OrderBy(x => x).ToArray();
        if (files.Length == 0) throw new FileNotFoundException("no playback file in " + Application.streamingAssetsPath);
        var args = Environment.GetCommandLineArgs();
        string Arg(string k) { int i = Array.IndexOf(args, k); return i >= 0 && i + 1 < args.Length ? args[i + 1] : null; }
        shot = Arg("-shot"); if (Arg("-mode") != null) mode = Arg("-mode"); korean = Arg("-lang") != "en";
        if (Arg("-data") != null) file = Array.FindIndex(files, f => Path.GetFileNameWithoutExtension(f) == Arg("-data"));
        if (file < 0) throw new FileNotFoundException("no playback file called " + Arg("-data"));
        for (int i = 0; i < 2; i++) World(i);
        Ui();
        Open(file);
        if (Arg("-at") != null) { t = float.Parse(Arg("-at"), System.Globalization.CultureInfo.InvariantCulture); }
        if (shot != null) playing = false;
    }

    void World(int i)
    {
        int layer = i == 0 ? LeftLayer : RightLayer;
        var g = new GameObject(i == 0 ? "standard" : "ours") { layer = layer };
        houses[i] = g.AddComponent<Greenhouse>(); houses[i].Build();
        var c = new GameObject("camera " + i).AddComponent<Camera>(); cams[i] = c;
        c.rect = new Rect(i * .5f, .3f, .5f, .64f); c.cullingMask = 1 << layer; c.fieldOfView = 40; c.clearFlags = CameraClearFlags.SolidColor;
        UnityEngine.Rendering.Universal.CameraExtensions.GetUniversalAdditionalCameraData(c).renderPostProcessing = true;
        suns[i] = new GameObject("sun " + i).AddComponent<Light>(); suns[i].type = LightType.Directional; suns[i].cullingMask = 1 << layer;
        suns[i].shadows = i == 0 ? LightShadows.Soft : LightShadows.Soft;
    }

    RectTransform Rect(string name, Transform parent, float x0, float y0, float x1, float y1)
    {
        var r = new GameObject(name, typeof(RectTransform)).GetComponent<RectTransform>();
        r.SetParent(parent, false); r.anchorMin = new Vector2(x0, y0); r.anchorMax = new Vector2(x1, y1); r.offsetMin = r.offsetMax = Vector2.zero;
        return r;
    }

    Image Fill(RectTransform r, Color c) { var i = r.gameObject.AddComponent<Image>(); i.color = c; return i; }

    Text Label(Transform parent, float x0, float y0, float x1, float y1, int size, Color c, TextAnchor a = TextAnchor.MiddleLeft, bool bold = false)
    {
        var x = Rect("text", parent, x0, y0, x1, y1).gameObject.AddComponent<Text>();
        x.font = font; x.fontSize = size; x.color = c; x.alignment = a; x.fontStyle = bold ? FontStyle.Bold : FontStyle.Normal;
        x.horizontalOverflow = HorizontalWrapMode.Overflow; x.verticalOverflow = VerticalWrapMode.Overflow; x.raycastTarget = false;
        return x;
    }

    void Ui()
    {
        var g = new GameObject("canvas", typeof(Canvas), typeof(CanvasScaler), typeof(GraphicRaycaster));
        g.GetComponent<Canvas>().renderMode = RenderMode.ScreenSpaceOverlay; canvas = g.GetComponent<RectTransform>();
        var s = g.GetComponent<CanvasScaler>(); s.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize; s.referenceResolution = new Vector2(1920, 1080);
        new GameObject("events", typeof(UnityEngine.EventSystems.EventSystem), typeof(UnityEngine.EventSystems.StandaloneInputModule));

        var top = Rect("top", canvas, 0, .94f, 1, 1); Fill(top, Color.white);
        head = Label(top, .015f, 0, .4f, 1, 30, Ink, bold: true);
        clock = Label(top, .35f, 0, .65f, 1, 30, Ink, TextAnchor.MiddleCenter, true);
        badge = Label(top, .7f, 0, .985f, 1, 22, Ink2, TextAnchor.MiddleRight);

        for (int i = 0; i < 2; i++)
        {
            var card = Rect("card", canvas, i * .5f + .008f, .845f, i * .5f + .30f, .93f); Fill(card, Panel);
            Fill(Rect("key", card, .02f, .62f, .05f, .84f), i == 0 ? Standard : Ours);
            names[i] = Label(card, .07f, .5f, 1, .96f, 26, Ink, bold: true);
            reads[i] = Label(card, .02f, .04f, 1, .5f, 21, Ink);
            chips[i] = new Image[Devices.Length];
            for (int k = 0; k < Devices.Length; k++)
            {
                var chip = Rect("chip", canvas, i * .5f + .008f + k * .08f, .31f, i * .5f + .084f + k * .08f, .345f);
                chips[i][k] = Fill(chip, Panel); Label(chip, 0, 0, 1, 1, 20, Ink, TextAnchor.MiddleCenter);
            }
        }
        Fill(Rect("divider", canvas, .4995f, .3f, .5005f, .94f), Color.white);

        var bottom = Rect("bottom", canvas, 0, 0, 1, .3f); Fill(bottom, new Color32(0xf4, 0xf5, 0xf3, 255));
        Chart(bottom, 0, r => r.cumulative["co2e_kg"], "누적 탄소 배출 (kg)", "Carbon emitted so far (kg)");
        Chart(bottom, 1, r => Smooth(r.state["air_c"], 4), "온실 기온 (°C), 3일 구간, 초록은 목표", "Air (°C), 3 days, green: target");
        Chart(bottom, 2, r => Smooth(r.state["rh_pct"], 4), "온실 습도 (%), 3일 구간, 초록은 목표", "Humidity (%), 3 days, green: target");
        Chart(bottom, 3, r => r.cumulative["danger_h"], "누적 작물 위험 시간 (시간)", "Hours of crop danger so far");

        var bar = Rect("time", bottom, .015f, .035f, .985f, .1f); slider = bar.gameObject.AddComponent<Slider>();
        Fill(Rect("track", bar, 0, .35f, 1, .65f), new Color32(0xdc, 0xdf, 0xda, 255));
        var area = Rect("area", bar, 0, 0, 1, 1); var fill = Rect("fill", Rect("fill area", bar, 0, .35f, 1, .65f), 0, 0, 0, 1); Fill(fill, Ink); slider.fillRect = fill;
        var knob = Rect("knob", area, 0, 0, 0, 1); knob.sizeDelta = new Vector2(12, 0); var ki = Fill(knob, Ink); slider.handleRect = knob; slider.targetGraphic = ki;
        slider.onValueChanged.AddListener(v => t = v);
    }

    static float[] Smooth(float[] v, int w) => v.Select((_, i) => { int a = Math.Max(0, i - w + 1); float s = 0; for (int k = a; k <= i; k++) s += v[k]; return s / (i - a + 1); }).ToArray();

    void Chart(Transform parent, int k, Func<Replay.Run, float[]> pick, string ko, string en)
    {
        var box = Rect("chart", parent, .008f + k * .247f, .14f, .25f + k * .247f, .96f); Fill(box, Color.white);
        var title = Label(box, .03f, .83f, 1, 1, 21, Ink, bold: true);
        var chart = Rect("lines", box, .12f, .14f, .96f, .79f).gameObject.AddComponent<LineChart>(); chart.raycastTarget = false;
        charts.Add((chart, title, pick, ko, en));
        var row = new Text[5];   // left scale: low, middle, high; below: first and last day shown
        for (int g = 0; g < 3; g++) { float y = .14f + .325f * g; row[g] = Label(box, 0, y - .05f, .105f, y + .05f, 16, Ink, TextAnchor.MiddleRight); }
        row[3] = Label(box, .12f, .01f, .5f, .12f, 16, Ink); row[4] = Label(box, .5f, .01f, .96f, .12f, 16, Ink, TextAnchor.MiddleRight);
        scales.Add(row);
    }

    void Open(int i)
    {
        file = i; data = Replay.Load(files[i]); t = 0; slider.minValue = 0; slider.maxValue = data.steps; Words();
    }

    void Words()
    {
        head.text = "GROOT  " + S("같은 온실, 다른 제어", "Same greenhouse, different control");
        badge.text = Place() + "  |  " + S("시뮬레이션 재생", "Simulation playback");
        names[0].text = S("일반 방식", "Standard control");
        names[1].text = mode == "saving" ? S("우리 방식: 절약", "Ours: saving") : S("우리 방식: 보호", "Ours: protecting");
        foreach (var row in chips) for (int k = 0; k < Devices.Length; k++) row[k].GetComponentInChildren<Text>().text = S(Devices[k].ko, Devices[k].en);
        for (int k = 0; k < charts.Count; k++)
        {
            var (chart, title, pick, ko, en) = charts[k]; title.text = S(ko, en);
            chart.lines.Clear();
            for (int side = 0; side < 2; side++) chart.lines.Add(new LineChart.Line { y = pick(Run(side)), colour = side == 0 ? Standard : Ours });
            chart.lo = chart.hi = null; chart.window = k == 1 || k == 2 ? 288 : 0;
            if (k == 1) { chart.lo = data.air_schedule.lo; chart.hi = data.air_schedule.hi; }
            if (k == 2) { chart.lo = data.targets["rh_pct"].lo.Select(x => x ?? 0f).ToArray(); chart.hi = data.targets["rh_pct"].hi.Select(x => x ?? 100f).ToArray(); }
            var all = chart.lines.SelectMany(l => l.y).Concat(chart.lo ?? new float[0]).Concat(chart.hi ?? new float[0]).ToArray();
            float unit = k == 0 || k == 3 ? 20 : 10;
            chart.min = k == 0 || k == 3 ? 0 : Mathf.Floor(all.Min() / unit) * unit; chart.max = Mathf.Max(Mathf.Ceil(all.Max() / unit) * unit, chart.min + unit);
            for (int g = 0; g < 3; g++) scales[k][g].text = Mathf.Lerp(chart.min, chart.max, g / 2f).ToString("0.#");
        }
    }

    string Place()
    {
        var month = data.TimeAt(0).Month; bool jeju = Path.GetFileName(files[file]).StartsWith("jeju");
        return S((jeju ? "제주 " : "다낭 ") + month + "월", (jeju ? "Jeju, " : "Da Nang, ") + data.TimeAt(0).ToString("MMMM", System.Globalization.CultureInfo.InvariantCulture));
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.Space)) playing = !playing;
        if (Input.GetKeyDown(KeyCode.RightArrow)) t += 96;
        if (Input.GetKeyDown(KeyCode.LeftArrow)) t -= 96;
        if (Input.GetKeyDown(KeyCode.UpArrow)) speed = Mathf.Min(96, speed * 2);
        if (Input.GetKeyDown(KeyCode.DownArrow)) speed = Mathf.Max(1, speed / 2);
        if (Input.GetKeyDown(KeyCode.Alpha1)) { mode = "saving"; Words(); }
        if (Input.GetKeyDown(KeyCode.Alpha2)) { mode = "protecting"; Words(); }
        if (Input.GetKeyDown(KeyCode.L)) { korean = !korean; Words(); }
        if (Input.GetKeyDown(KeyCode.N)) Open((file + 1) % files.Length);
        if (Input.GetKeyDown(KeyCode.Escape)) Application.Quit();
        if (Input.GetMouseButton(0) && Input.mousePosition.y > Screen.height * .3f) { yaw += Input.GetAxis("Mouse X") * 3; pitch = Mathf.Clamp(pitch - Input.GetAxis("Mouse Y") * 3, 4, 80); }
        distance = Mathf.Clamp(distance - Input.mouseScrollDelta.y * .4f, 3.5f, 14);

        if (Input.GetKeyDown(KeyCode.Home)) { t = 0; hold = 0; }
        if (playing) t += Time.deltaTime * speed;
        if (t < data.steps - 1) hold = 0;
        else if (playing && (hold += Time.deltaTime) > 5) { t = 0; hold = 0; }   // the totals stay for 5 s, then it plays again
        t = Mathf.Clamp(t, 0, data.steps - .001f);
        slider.SetValueWithoutNotify(t);
        Show();
        if (shot != null && ++shotFrames == 40) ScreenCapture.CaptureScreenshot(shot);
        if (shot != null && shotFrames > 60) Application.Quit();
    }

    void Show()
    {
        var when = data.TimeAt(t); float hour = when.Hour + when.Minute / 60f, sun = data.Held(data.weather["solar_w_m2"], t);
        string date = S($"{when.Month}월 {when.Day}일", when.ToString("MMM d", System.Globalization.CultureInfo.InvariantCulture));
        clock.text = date + $"  {when:HH:mm}" + S($"  ({(int)(t / 96) + 1}일째)", $"  (day {(int)(t / 96) + 1})");
        badge.text = Place() + "  |  " + S($"바깥 {data.Held(data.weather["air_c"], t):0} °C  |  하루 = {96 / speed:0.#}초  |  시뮬레이션", $"outside {data.Held(data.weather["air_c"], t):0} °C  |  1 day = {96 / speed:0.#} s  |  simulation");
        float light = Mathf.Clamp01(sun / 700f), dusk = Mathf.Clamp01(sun / 120f);
        var sky = Color.Lerp(new Color(.05f, .07f, .14f), Color.Lerp(new Color(.85f, .62f, .5f), new Color(.62f, .78f, .92f), Mathf.Clamp01(sun / 250f)), dusk);
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
        RenderSettings.ambientLight = Color.Lerp(new Color(.12f, .14f, .22f), new Color(.55f, .58f, .62f), dusk);
        var look = Quaternion.Euler(pitch, yaw, 0); var target = new Vector3(2f, 1.55f, 1.5f);
        for (int i = 0; i < 2; i++)
        {
            var run = Run(i);
            houses[i].Show(data, run, t, dusk);
            cams[i].transform.SetPositionAndRotation(target - look * Vector3.forward * distance, look); cams[i].backgroundColor = sky;
            suns[i].transform.rotation = Quaternion.Euler(Mathf.Max(12, 75 * Mathf.Sin(Mathf.PI * Mathf.Clamp01((hour - 5.5f) / 13f))), -90 + 180 * (hour - 5.5f) / 13f, 0);
            suns[i].intensity = .12f + 1.5f * light; suns[i].color = dusk < .05f ? new Color(.6f, .7f, 1f) : Color.Lerp(new Color(1f, .75f, .5f), new Color(1f, .97f, .9f), Mathf.Clamp01(sun / 300f));
            reads[i].text = S($"기온 {data.State(run, "air_c", t):0.0} °C   습도 {data.State(run, "rh_pct", t):0} %   탄소 {data.Total(run, "co2e_kg", t):0.0} kg",
                              $"Air {data.State(run, "air_c", t):0.0} °C   Humidity {data.State(run, "rh_pct", t):0} %   Carbon {data.Total(run, "co2e_kg", t):0.0} kg");
            for (int k = 0; k < Devices.Length; k++)
            {
                bool on = run.device_output.TryGetValue(Devices[k].id, out var v) && data.Held(v, t) > .01f;
                chips[i][k].color = on ? new Color32(0xff, 0xd2, 0x3f, 255) : new Color(1, 1, 1, .6f);
            }
        }
        for (int k = 0; k < charts.Count; k++)
        {
            var c = charts[k].chart; c.now = t; c.SetVerticesDirty();
            var (from, span) = c.Shown(); int perDay = data.steps / Math.Max(1, data.steps * data.step_minutes / 1440);
            int a = (int)from / perDay + 1, b = Mathf.Min(data.steps - 1, (int)(from + span)) / perDay + 1;
            scales[k][3].text = S(a + "일째", "Day " + a); scales[k][4].text = S(b + "일째", "Day " + b);
        }
    }
}
