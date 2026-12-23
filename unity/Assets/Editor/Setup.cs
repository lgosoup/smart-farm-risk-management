using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

// Unity.exe -batchmode -quit -projectPath C:\groot-unity -executeMethod Setup.Build
public static class Setup
{
    [MenuItem("GROOT/Set up the project")]
    public static void Prepare()
    {
        Directory.CreateDirectory("Assets/Settings"); Directory.CreateDirectory("Assets/Scenes");
        const string pipe = "Assets/Settings/Pipeline.asset", rend = "Assets/Settings/Renderer.asset";
        var asset = AssetDatabase.LoadAssetAtPath<UniversalRenderPipelineAsset>(pipe);
        if (!asset)
        {
            var renderer = ScriptableObject.CreateInstance<UniversalRendererData>();
            AssetDatabase.CreateAsset(renderer, rend); ResourceReloader.ReloadAllNullIn(renderer, UniversalRenderPipelineAsset.packagePath);
            renderer.postProcessData = AssetDatabase.LoadAssetAtPath<PostProcessData>("Packages/com.unity.render-pipelines.universal/Runtime/Data/PostProcessData.asset");
            asset = UniversalRenderPipelineAsset.Create(renderer);
            asset.msaaSampleCount = 4; asset.supportsHDR = true; asset.shadowDistance = 25; asset.maxAdditionalLightsCount = 8;
            AssetDatabase.CreateAsset(asset, pipe);
        }
        GraphicsSettings.defaultRenderPipeline = asset;
        for (int q = 0; q < QualitySettings.names.Length; q++) { QualitySettings.SetQualityLevel(q); QualitySettings.renderPipeline = asset; }

        Lit("Solid", Color.white, .25f); Lit("Leaf", new Color(.25f, .55f, .2f), .3f, twoSided: true);
        Lit("Glow", new Color(.12f, .12f, .12f), .4f, glow: true); See("Glass", new Color(.7f, .88f, 1f, .07f));
        See("Cloth", new Color(.16f, .18f, .2f, .62f));
        See("Particle", new Color(1, 1, 1, .55f));

        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        new GameObject("Main").AddComponent<Main>();
        var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>("Assets/Settings/Look.asset");
        if (!profile)
        {
            profile = ScriptableObject.CreateInstance<VolumeProfile>(); AssetDatabase.CreateAsset(profile, "Assets/Settings/Look.asset");
            var bloom = profile.Add<Bloom>(true); bloom.intensity.value = .8f; bloom.threshold.value = 1.1f; AssetDatabase.AddObjectToAsset(bloom, profile);
        }
        var volume = new GameObject("Look").AddComponent<Volume>(); volume.isGlobal = true; volume.sharedProfile = profile;
        EditorSceneManager.SaveScene(scene, "Assets/Scenes/Main.unity");
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene("Assets/Scenes/Main.unity", true) };
        PlayerSettings.productName = "GROOT"; PlayerSettings.companyName = "GROOT";
        PlayerSettings.defaultScreenWidth = 1920; PlayerSettings.defaultScreenHeight = 1080; PlayerSettings.colorSpace = ColorSpace.Linear;
        PlayerSettings.fullScreenMode = FullScreenMode.FullScreenWindow; PlayerSettings.runInBackground = true; PlayerSettings.SplashScreen.show = false;
        AssetDatabase.SaveAssets();
    }

    public static void Build()
    {
        Prepare();
        var report = BuildPipeline.BuildPlayer(EditorBuildSettings.scenes, "Build/GROOT.exe", BuildTarget.StandaloneWindows64, BuildOptions.None);
        Debug.Log("GROOT build " + report.summary.result + ", " + report.summary.totalErrors + " errors");
        if (report.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded) EditorApplication.Exit(1);
    }

    static Material Material(string name, string shader)
    {
        string path = "Assets/Resources/" + name + ".mat"; var m = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (m && m.shader.name != shader) m.shader = Shader.Find(shader);
        if (!m) { m = new Material(Shader.Find(shader)); AssetDatabase.CreateAsset(m, path); }
        return m;
    }

    static void Lit(string name, Color c, float smooth, bool twoSided = false, bool glow = false)
    {
        var m = Material(name, "Universal Render Pipeline/Lit"); m.SetColor("_BaseColor", c); m.SetFloat("_Smoothness", smooth);
        if (twoSided) { m.SetFloat("_Cull", 0); m.doubleSidedGI = true; }
        if (glow) { m.EnableKeyword("_EMISSION"); m.globalIlluminationFlags = MaterialGlobalIlluminationFlags.RealtimeEmissive; m.SetColor("_EmissionColor", Color.white); }
        EditorUtility.SetDirty(m);
    }

    // see-through and unlit: glass, shade cloth, moving air
    static void See(string name, Color c)
    {
        var m = Material(name, "Universal Render Pipeline/Particles/Unlit"); m.SetColor("_BaseColor", c); m.SetFloat("_Cull", 0);
        m.SetFloat("_Surface", 1); m.SetFloat("_Blend", 0); m.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha); m.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
        m.SetFloat("_ZWrite", 0); m.EnableKeyword("_SURFACE_TYPE_TRANSPARENT"); m.SetOverrideTag("RenderType", "Transparent"); m.renderQueue = (int)RenderQueue.Transparent;
        EditorUtility.SetDirty(m);
    }
}
