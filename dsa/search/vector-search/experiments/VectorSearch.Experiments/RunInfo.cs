using System.Numerics;
using System.Runtime.InteropServices;

namespace VectorSearch.Experiments;

/// <summary>The line every report starts with: when, on what machine, which OS, runtime and vector width.</summary>
public static class RunInfo
{
    public static string MachineLine(ExperimentSettings s)
    {
        var cpus = CpuPin.Processors();
        string classes = cpus.Count == 0
            ? "efficiency classes unknown"
            : string.Join(", ", cpus.GroupBy(c => c.Class).OrderByDescending(g => g.Key).Select(g => $"class {g.Key}: {g.Count()} logical processors"));
        return $"Run {DateTime.Now:yyyy-MM-dd HH:mm}. Machine: {s.Machine}, {Environment.ProcessorCount} logical processors ({classes}), " +
               $"{RuntimeInformation.OSDescription}, {RuntimeInformation.FrameworkDescription}, Vector<float>.Count = {Vector<float>.Count}.";
    }
}
