using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

// Lines over the whole period; the part after `now` is faint. An optional band shows the target range.
[RequireComponent(typeof(CanvasRenderer))]
public class LineChart : MaskableGraphic
{
    public struct Line { public float[] y; public Color colour; }
    public readonly List<Line> lines = new List<Line>();
    public float[] lo, hi;
    public float min, max, now, window;   // window: steps shown up to now; 0 shows the whole period

    protected override void OnPopulateMesh(VertexHelper vh)
    {
        vh.Clear();
        if (lines.Count == 0) return;
        var r = rectTransform.rect;
        int n = lines[0].y.Length;
        var (from, span) = Shown();
        int first = (int)from, last = Mathf.Min(n - 1, Mathf.CeilToInt(from + span)), stride = Mathf.Max(1, (int)span / 400);
        Vector2 At(int i, float v) => new Vector2(r.xMin + r.width * Mathf.Clamp01((i - from) / span), r.yMin + r.height * Mathf.InverseLerp(min, max, v));
        if (lo != null)
            for (int i = first; i + stride <= last; i += stride)
                Quad(vh, At(i, lo[i]), At(i, hi[i]), At(i + stride, hi[i]), At(i + stride, lo[i]), new Color(.2f, .7f, .3f, .16f));
        for (int g = 0; g < 3; g++) { float y = r.yMin + r.height * g / 2f; Quad(vh, new Vector2(r.xMin, y - .5f), new Vector2(r.xMin, y + .5f), new Vector2(r.xMax, y + .5f), new Vector2(r.xMax, y - .5f), new Color(.1f, .1f, .1f, .16f)); }
        foreach (var line in lines)
            for (int i = first; i + stride <= last; i += stride)
            {
                Vector2 a = At(i, line.y[i]), b = At(i + stride, line.y[i + stride]), side = Vector2.Perpendicular((b - a).normalized) * 1.3f;
                var c = line.colour; if (i > now) c.a = .22f;
                Quad(vh, a - side, a + side, b + side, b - side, c);
            }
        float x = r.xMin + r.width * Mathf.Clamp01((now - from) / span);
        Quad(vh, new Vector2(x - .8f, r.yMin), new Vector2(x - .8f, r.yMax), new Vector2(x + .8f, r.yMax), new Vector2(x + .8f, r.yMin), new Color(.1f, .1f, .1f, .8f));
    }

    // first step on the chart and how many steps it spans
    public (float from, float span) Shown()
    {
        int n = lines[0].y.Length;
        return window > 0 ? (Mathf.Clamp(now - window * .8f, 0, Mathf.Max(0, n - 1 - window)), Mathf.Min(window, n - 1)) : (0, n - 1);
    }

    static void Quad(VertexHelper vh, Vector2 a, Vector2 b, Vector2 c, Vector2 d, Color colour)
    {
        int k = vh.currentVertCount;
        foreach (var p in new[] { a, b, c, d }) vh.AddVert(p, colour, Vector2.zero);
        vh.AddTriangle(k, k + 1, k + 2); vh.AddTriangle(k, k + 2, k + 3);
    }
}
