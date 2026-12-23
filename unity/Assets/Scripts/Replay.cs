using System;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;

// The playback file (groot-screen/1 with `mode`). Nothing is computed here: values come from the simulator.
public class Replay
{
    public string title, start;
    public int days, step_minutes, steps;
    public Dictionary<string, float> initial;
    public Dictionary<string, float[]> weather;
    public Dictionary<string, Range> targets;
    public Schedule air_schedule;
    public List<Run> runs;

    public class Schedule { public float[] lo, hi; }
    public class Range { public float?[] lo, hi; }   // null: no limit on that side
    public class Run
    {
        public string mode;
        public Dictionary<string, float[]> state, device_output, cumulative;
        public Dictionary<string, int[]> device_on;
        public Summary summary;
    }
    public class Summary { public float co2e_kg, electricity_kwh, danger_h, supplied_co2_kg; }

    public static Replay Load(string path)
    {
        var r = JsonConvert.DeserializeObject<Replay>(File.ReadAllText(path));
        foreach (var run in r.runs)
            foreach (var v in run.state.Values)
                if (v.Length != r.steps) throw new InvalidDataException(path + ": a series does not have " + r.steps + " steps");
        return r;
    }

    public Run Find(string mode) => runs.Find(x => x.mode == mode) ?? throw new InvalidDataException("no run called " + mode);
    public DateTime TimeAt(float step) => DateTimeOffset.Parse(start).DateTime.AddMinutes(step * step_minutes);

    // state[i] is the value at the END of step i; `initial` is the value at time 0
    public float State(Run run, string key, float t) => Between(run.state[key], initial.TryGetValue(key, out var v) ? v : run.state[key][0], t);
    public float Total(Run run, string key, float t) => Between(run.cumulative[key], 0f, t);
    public float Held(float[] values, float t) => values[Math.Min(steps - 1, Math.Max(0, (int)t))];

    static float Between(float[] v, float first, float t)
    {
        int i = Math.Min(v.Length, Math.Max(0, (int)t));
        float a = i == 0 ? first : v[i - 1], b = v[Math.Min(v.Length - 1, i)];
        return a + (b - a) * Math.Min(1f, t - i);
    }
}
