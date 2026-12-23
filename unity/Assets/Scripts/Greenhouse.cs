using System.Collections.Generic;
using UnityEngine;

// One greenhouse, built from simple shapes. Layout in metres as in demo/layout.json: x length, y up, z width.
public class Greenhouse : MonoBehaviour
{
    const float L = 4f, W = 3f, H = 2.5f, Ridge = 3.2f;
    static readonly Color Metal = new Color(.78f, .8f, .82f), White = new Color(.93f, .94f, .95f), Dark = new Color(.2f, .22f, .24f);

    readonly List<Transform> plants = new List<Transform>();
    readonly List<Material> lamps = new List<Material>();
    readonly List<Light> lampLights = new List<Light>();
    Transform fanBlades, curtainA, curtainB;
    ParticleSystem air, mist, bubbles;
    Material glass, coolLed, dryLed, heaterGlow, pumpLed, fanLed;
    float fanSpeed;

    static Material Mat(string kind, Color c)
    {
        var m = new Material(Resources.Load<Material>(kind));
        m.SetColor("_BaseColor", c);
        return m;
    }

    Transform Box(string name, Vector3 centre, Vector3 size, Material m, Transform parent = null)
    {
        var g = GameObject.CreatePrimitive(PrimitiveType.Cube);
        Destroy(g.GetComponent<Collider>());
        g.name = name; g.layer = gameObject.layer;
        g.transform.SetParent(parent ? parent : transform, false);
        g.transform.localPosition = centre; g.transform.localScale = size;
        g.GetComponent<Renderer>().sharedMaterial = m;
        return g.transform;
    }

    void Beam(Vector3 a, Vector3 b, float w, Material m)
    {
        var t = Box("beam", (a + b) / 2, new Vector3(w, w, (b - a).magnitude), m);
        t.localRotation = Quaternion.LookRotation(b - a);
    }

    void Pane(Vector3 a, Vector3 b, Vector3 c, Vector3 d, Material m)
    {
        var g = new GameObject("glass"); g.layer = gameObject.layer; g.transform.SetParent(transform, false);
        var mesh = new Mesh { vertices = new[] { a, b, c, d }, triangles = new[] { 0, 1, 2, 0, 2, 3, 2, 1, 0, 3, 2, 0 } };
        mesh.RecalculateNormals();
        g.AddComponent<MeshFilter>().sharedMesh = mesh;
        var r = g.AddComponent<MeshRenderer>(); r.sharedMaterial = m; r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
    }

    Material Led(Vector3 at)
    {
        var m = Mat("Glow", Color.black);
        Box("led", at, new Vector3(.05f, .05f, .05f), m);
        return m;
    }

    public void Build()
    {
        glass = new Material(Resources.Load<Material>("Glass"));
        Material frame = Mat("Solid", Metal), white = Mat("Solid", White), dark = Mat("Solid", Dark);
        Box("ground", new Vector3(L / 2, -.06f, W / 2), new Vector3(30, .1f, 30), Mat("Solid", new Color(.42f, .5f, .33f)));
        Box("floor", new Vector3(L / 2, 0, W / 2), new Vector3(L + .3f, .06f, W + .3f), Mat("Solid", new Color(.72f, .72f, .7f)));

        for (int i = 0; i <= 4; i++)
        {
            float x = i;
            Vector3 a = new Vector3(x, 0, 0), b = new Vector3(x, H, 0), c = new Vector3(x, Ridge, W / 2), d = new Vector3(x, H, W), e = new Vector3(x, 0, W);
            Beam(a, b, .05f, frame); Beam(b, c, .05f, frame); Beam(c, d, .05f, frame); Beam(d, e, .05f, frame);
        }
        foreach (var p in new[] { new Vector2(H, 0), new Vector2(H, W), new Vector2(Ridge, W / 2), new Vector2(1.1f, 0), new Vector2(1.1f, W) })
            Beam(new Vector3(0, p.x, p.y), new Vector3(L, p.x, p.y), .04f, frame);
        Pane(new Vector3(0, 0, 0), new Vector3(0, H, 0), new Vector3(L, H, 0), new Vector3(L, 0, 0), glass);
        Pane(new Vector3(0, 0, W), new Vector3(0, H, W), new Vector3(L, H, W), new Vector3(L, 0, W), glass);
        Pane(new Vector3(0, H, 0), new Vector3(0, Ridge, W / 2), new Vector3(L, Ridge, W / 2), new Vector3(L, H, 0), glass);
        Pane(new Vector3(0, H, W), new Vector3(0, Ridge, W / 2), new Vector3(L, Ridge, W / 2), new Vector3(L, H, W), glass);
        Pane(new Vector3(0, 0, 0), new Vector3(0, H, 0), new Vector3(0, H, W), new Vector3(0, 0, W), glass);
        Pane(new Vector3(L, 0, 0), new Vector3(L, H, 0), new Vector3(L, H, W), new Vector3(L, 0, W), glass);

        var leaf = PlantMesh();
        var greens = new[] { Mat("Leaf", new Color(.25f, .55f, .2f)), Mat("Leaf", new Color(.3f, .62f, .24f)), Mat("Leaf", new Color(.21f, .5f, .19f)) };
        var rng = new System.Random(7);
        foreach (float z0 in new[] { 0f, 1.75f })
        {
            Box("bench", new Vector3(1.65f, .7f, z0 + .625f), new Vector3(3.2f, .1f, 1.15f), white);
            foreach (float x in new[] { .2f, 1.65f, 3.1f }) foreach (float z in new[] { .15f, 1.1f })
                Box("leg", new Vector3(x, .33f, z0 + z), new Vector3(.05f, .66f, .05f), frame);
            for (int i = 0; i < 13; i++) for (int j = 0; j < 5; j++)
            {
                var g = new GameObject("basil"); g.layer = gameObject.layer; g.transform.SetParent(transform, false);
                g.transform.localPosition = new Vector3(.2f + i * .242f, .75f, z0 + .145f + j * .24f);
                g.transform.localRotation = Quaternion.Euler(0, rng.Next(360), 0);
                g.AddComponent<MeshFilter>().sharedMesh = leaf;
                g.AddComponent<MeshRenderer>().sharedMaterial = greens[rng.Next(3)];
                plants.Add(g.transform);
            }
            for (int k = 0; k < 2; k++)
            {
                float z = z0 + .35f + k * .55f;
                Box("lamp housing", new Vector3(1.65f, 1.93f, z), new Vector3(3f, .05f, .12f), dark);
                var m = Mat("Glow", Color.black); lamps.Add(m);
                Box("lamp", new Vector3(1.65f, 1.9f, z), new Vector3(2.95f, .05f, .14f), m);
            }
            foreach (float x in new[] { .9f, 2.4f })
            {
                var l = new GameObject("lamp light").AddComponent<Light>(); l.transform.SetParent(transform, false);
                l.transform.localPosition = new Vector3(x, 1.85f, z0 + .625f); l.transform.localRotation = Quaternion.Euler(90, 0, 0);
                l.type = LightType.Spot; l.spotAngle = 125; l.range = 3; l.color = new Color(1f, .72f, .95f); l.cullingMask = 1 << gameObject.layer;
                lampLights.Add(l);
            }
        }

        Box("heat pump", new Vector3(3.88f, 2.1f, 1.5f), new Vector3(.2f, .3f, .9f), white); coolLed = Led(new Vector3(3.77f, 2.05f, 1.15f));
        Box("outdoor unit", new Vector3(4.45f, .35f, 1.4f), new Vector3(.35f, .65f, .8f), white);
        Box("heater", new Vector3(3.68f, .42f, 2.62f), new Vector3(.45f, .8f, .45f), Mat("Solid", new Color(.62f, .3f, .22f)));
        heaterGlow = Mat("Glow", Color.black); Box("heater mouth", new Vector3(3.44f, .5f, 2.62f), new Vector3(.02f, .25f, .3f), heaterGlow);
        Box("dehumidifier", new Vector3(3.68f, .4f, .5f), new Vector3(.4f, .75f, .4f), Mat("Solid", new Color(.55f, .68f, .75f))); dryLed = Led(new Vector3(3.47f, .65f, .5f));
        Box("reservoir", new Vector3(2.7f, .25f, 2.2f), new Vector3(.7f, .4f, .5f), Mat("Solid", new Color(.2f, .38f, .6f))); pumpLed = Led(new Vector3(2.7f, .48f, 1.98f));

        var hub = new GameObject("fan").transform; hub.SetParent(transform, false); hub.localPosition = new Vector3(.06f, 2.05f, 1.5f);
        foreach (var (p, s) in new[] { (new Vector3(0, .33f, 0), new Vector3(.1f, .05f, .7f)), (new Vector3(0, -.33f, 0), new Vector3(.1f, .05f, .7f)),
                                       (new Vector3(0, 0, .33f), new Vector3(.1f, .7f, .05f)), (new Vector3(0, 0, -.33f), new Vector3(.1f, .7f, .05f)) })
            Box("fan frame", p, s, dark, hub);
        fanBlades = new GameObject("blades").transform; fanBlades.SetParent(hub, false);
        for (int i = 0; i < 4; i++)
        {
            var arm = new GameObject("arm").transform; arm.SetParent(fanBlades, false); arm.localRotation = Quaternion.Euler(i * 90, 0, 0);
            Box("blade", new Vector3(0, .16f, 0), new Vector3(.02f, .28f, .12f), white, arm).localRotation = Quaternion.Euler(0, 28, 0);
        }
        fanLed = Led(new Vector3(.12f, 2.42f, 1.5f));

        var cloth = Resources.Load<Material>("Cloth");
        curtainA = Box("shade", Vector3.zero, Vector3.one, cloth); curtainB = Box("shade", Vector3.zero, Vector3.one, cloth);

        air = Particles("cool or warm air", new Vector3(3.75f, 2.0f, 1.5f), Quaternion.Euler(20, -90, 0), new Vector3(.8f, .1f, .1f), 1.1f, .05f, 2.2f);
        mist = Particles("exhaust", new Vector3(-.05f, 2.05f, 1.5f), Quaternion.Euler(0, -90, 0), new Vector3(.4f, .4f, .1f), 1.5f, .08f, 1.2f);
        bubbles = Particles("bubbles", new Vector3(2.7f, .46f, 2.2f), Quaternion.Euler(-90, 0, 0), new Vector3(.5f, .3f, .05f), .15f, .025f, .8f);
    }

    ParticleSystem Particles(string name, Vector3 at, Quaternion turn, Vector3 size, float speed, float grain, float life)
    {
        var g = new GameObject(name); g.layer = gameObject.layer; g.transform.SetParent(transform, false);
        g.transform.localPosition = at; g.transform.localRotation = turn;
        var p = g.AddComponent<ParticleSystem>(); p.Stop();
        var main = p.main; main.startSpeed = speed; main.startSize = grain; main.startLifetime = life; main.maxParticles = 300;
        var shape = p.shape; shape.shapeType = ParticleSystemShapeType.Box; shape.scale = size;
        var emission = p.emission; emission.rateOverTime = 0;
        var fade = p.colorOverLifetime; fade.enabled = true;
        var gr = new Gradient(); gr.SetKeys(new[] { new GradientColorKey(Color.white, 0) }, new[] { new GradientAlphaKey(.6f, 0), new GradientAlphaKey(0, 1) }); fade.color = gr;
        g.GetComponent<ParticleSystemRenderer>().sharedMaterial = Resources.Load<Material>("Particle");
        p.Play();
        return p;
    }

    // a basil plant: opposite pairs of cupped leaves around a short stem, about 0.24 m wide at scale 1
    static Mesh PlantMesh()
    {
        var v = new List<Vector3>(); var t = new List<int>();
        for (int layer = 0; layer < 5; layer++) for (int k = 0; k < 4; k++)
        {
            float f = layer / 4f, len = Mathf.Lerp(.13f, .05f, f), wide = len * .42f, y = .03f + .16f * f;
            var turn = Quaternion.Euler(0, k * 90 + layer * 45, 0) * Quaternion.Euler(Mathf.Lerp(-8, -48, f), 0, 0);
            int n = v.Count;
            foreach (var p in new[] { new Vector3(0, 0, 0), new Vector3(-wide * .8f, .012f, len * .25f), new Vector3(-wide, .016f, len * .55f), new Vector3(-wide * .55f, .008f, len * .85f), new Vector3(0, -.015f, len),
                                      new Vector3(wide * .55f, .008f, len * .85f), new Vector3(wide, .016f, len * .55f), new Vector3(wide * .8f, .012f, len * .25f), new Vector3(0, -.008f, len * .5f) })
                v.Add(new Vector3(0, y, 0) + turn * p);
            for (int i = 0; i < 8; i++) { t.Add(n + 8); t.Add(n + i); t.Add(n + (i + 1) % 8); }
        }
        var m = new Mesh { vertices = v.ToArray(), triangles = t.ToArray() };
        m.RecalculateNormals(); return m;
    }

    static void Glow(Material m, Color c, float strength) => m.SetColor("_EmissionColor", c * strength);

    public void Show(Replay r, Replay.Run run, float t, float daylight)
    {
        glass.SetColor("_BaseColor", Color.Lerp(new Color(.25f, .35f, .5f, .035f), new Color(.75f, .9f, 1f, .06f), daylight));
        float Out(string id) => run.device_output.TryGetValue(id, out var v) ? Mathf.Clamp01(r.Held(v, t)) : 0f;
        float size = Mathf.Lerp(.3f, 1.35f, Mathf.Sqrt(Mathf.Clamp01(r.State(run, "lai", t) / 4f)));
        foreach (var p in plants) p.localScale = Vector3.one * size;

        float lamp = Out("grow_light");
        foreach (var m in lamps) Glow(m, new Color(1f, .45f, .9f), 5f * lamp);
        foreach (var l in lampLights) l.intensity = 5f * lamp;

        float cool = Out("heat_pump_cool"), heat = Mathf.Max(Out("heat_pump_heat"), Out("fuel_heater"));
        Glow(coolLed, cool > 0 ? new Color(.2f, .6f, 1f) : new Color(1f, .4f, .1f), 3f * Mathf.Max(cool, Out("heat_pump_heat")));
        Glow(heaterGlow, new Color(1f, .35f, .08f), 4f * Out("fuel_heater"));
        var main = air.main; main.startColor = cool > 0 ? new Color(.45f, .8f, 1f, .7f) : new Color(1f, .55f, .3f, .7f);
        var e = air.emission; e.rateOverTime = 90 * Mathf.Max(cool, heat);
        fanSpeed = Out("vent_fan"); e = mist.emission; e.rateOverTime = 70 * fanSpeed;
        Glow(fanLed, Color.green, 3f * (fanSpeed > 0 ? 1 : 0));
        Glow(dryLed, new Color(.3f, 1f, .9f), 3f * Out("dehumidifier"));
        Glow(pumpLed, Color.green, 2f * Out("main_pump"));
        e = bubbles.emission; e.rateOverTime = 30 * Out("oxygen_pump");

        float shut = Mathf.Max(.03f, Out("shade_curtain")), slope = Mathf.Atan2(Ridge - H, W / 2) * Mathf.Rad2Deg, len = Mathf.Sqrt((Ridge - H) * (Ridge - H) + W * W / 4);
        Place(curtainA, 1, shut, slope, len); Place(curtainB, -1, shut, slope, len);
    }

    // the cloth runs from the ridge down each roof side, just outside the glass
    void Place(Transform c, int side, float shut, float slope, float len)
    {
        var down = new Vector3(0, -(Ridge - H), side * W / 2).normalized;
        c.localPosition = new Vector3(L / 2, Ridge + .06f, W / 2) + down * (len * shut / 2);
        c.localRotation = Quaternion.Euler(side * slope, 0, 0);
        c.localScale = new Vector3(L, .015f, len * shut);
    }

    void Update() { if (fanBlades) fanBlades.Rotate(fanSpeed * 900f * Time.deltaTime, 0, 0, Space.Self); }
}
