using System.Diagnostics;

namespace VectorSearch.Experiments;

/// <summary>
/// Runs one part of an experiment in a fresh process of this same program, and logs with a time stamp.
///
/// Why fresh processes: timed inside one long sweep, IVF scanning every list took 228-235 ms per query, while
/// the same code timed in a fresh process took 25-30 ms, the same as exact search (same work). The cause was
/// not found. So every timed part runs in its own process.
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
