using System.Diagnostics;

namespace VectorSearch.Experiments;

/// <summary>
/// Runs one part of an experiment in a fresh process of this same program, and logs with a time stamp.
///
/// Why fresh processes: timed inside one long sweep, IVF scanning every list took 228-235 ms per query, while
/// the same code timed in a fresh process took 25-30 ms, the same as exact search (same work). So every timed
/// part runs in its own process, which also gives each part a clean heap.
///
/// The cause, found 2026-12-10, was not the process: the search was still running .NET's first, unoptimized
/// compile. After a refactor the fresh processes showed it too: IVF scanning every list of SIFT1M took 182 ms,
/// the build from before the refactor 40 ms, and the same code with tiering off (DOTNET_TieredCompilation=0)
/// 29 ms. Most likely the background recompile could not keep up while the timed thread held its one pinned core
/// at high priority; that part is our reading, not measured. Timing now warms every search up unpinned until
/// steady first (Timing.WarmUntilSteady), and the IVF part stops at once if its cost per distance drifts from
/// exact search's (IvfExperiment.RequireNearExactCost).
/// </summary>
public static class ChildRunner
{
    public static void Run(IEnumerable<string> childArgs)
    {
        var info = new ProcessStartInfo(Environment.ProcessPath!) { UseShellExecute = false };
        foreach (var a in childArgs) info.ArgumentList.Add(a);
        Log($"start: {string.Join(' ', info.ArgumentList.Skip(1))}");
        using var p = Process.Start(info)!;
        p.WaitForExit();
        if (p.ExitCode != 0) throw new InvalidOperationException($"part failed ({p.ExitCode}): {string.Join(' ', info.ArgumentList)}");
    }

    public static void Log(string line) => Console.WriteLine($"[{DateTime.Now:HH:mm:ss}] {line}");
}
