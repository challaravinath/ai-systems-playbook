using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using KvCache.Sweep;
using KvCache.Traces;

// Replays the Mooncake FAST'25 traces through every sweep case and writes the results.
//
//   dotnet run -c Release --project experiments/KvCache.Experiments -- <data folder> [--out dir] [--quick]
//
// The data folder holds conversation_trace.jsonl and toolagent_trace.jsonl (not in this repo; see the README).
// --quick runs one GPU size (5% of unique blocks, plus the room-for-all control) and one window (8), for a short check.
// --out defaults to experiments/KvCache.Experiments/results, relative to the current folder: run it from the kv-cache
// folder, or pass --out. Every number is a count, not a time, so the CSV is the same on any machine and any run.
// Exit code: 0 when every check passes, 1 when any fails, 2 on bad arguments or missing trace files.
// With --scheduler it runs Part B's scheduler sweep instead, and with --scheduler --swap-space its swap space check
// (see SchedulerExperiment.cs).

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
const string usage = "Usage: KvCache.Experiments [--scheduler [--swap-space]] <data folder> [--out dir] [--quick]";

string? dataDir = null;
string outDir = Path.Combine("experiments", "KvCache.Experiments", "results");
bool quick = false;
bool scheduler = false;
bool swapSpace = false;
for (int a = 0; a < args.Length; a++)
{
    if (args[a] == "--quick")
        quick = true;
    else if (args[a] == "--scheduler")
        scheduler = true;
    else if (args[a] == "--swap-space")
        swapSpace = true;
    else if (args[a] == "--out" && a + 1 < args.Length && !args[a + 1].StartsWith("--", StringComparison.Ordinal))
        outDir = args[++a];
    else if (dataDir is null && !args[a].StartsWith("--", StringComparison.Ordinal))
        dataDir = args[a];
    else
    {
        Console.Error.WriteLine($"Unexpected argument \"{args[a]}\". {usage}");
        return 2;
    }
}
if (dataDir is null || (swapSpace && !scheduler))
{
    Console.Error.WriteLine(usage);
    return 2;
}
if (scheduler)
    return SchedulerExperiment.Run(dataDir, outDir, quick, swapSpace);

var traces = new (string Name, string File)[]
{
    ("conversation", "conversation_trace.jsonl"),
    ("toolagent", "toolagent_trace.jsonl"),
};
foreach (var (_, file) in traces)
{
    if (!File.Exists(Path.Combine(dataDir, file)))
    {
        Console.Error.WriteLine($"Trace file not found: {Path.GetFullPath(Path.Combine(dataDir, file))}");
        return 2;
    }
}
Directory.CreateDirectory(outDir);
IReadOnlyList<double>? shares = quick ? [0.05] : null;
IReadOnlyList<int>? windows = quick ? [8] : null;
const int blockSize = MooncakeTrace.BlockSize;

var clock = Stopwatch.StartNew();
var header = new List<string>
{
    $"Run {DateTimeOffset.Now:yyyy-MM-dd HH:mm zzz}{(quick ? ", quick" : "")}. {RuntimeInformation.OSDescription}, {RuntimeInformation.FrameworkDescription}. "
        + $"Block size {blockSize} tokens. All numbers are blocks.",
    "",
};
var rows = new List<SweepRow>();

foreach (var (name, file) in traces)
{
    var requests = MooncakeTrace.Read(Path.Combine(dataDir, file)).ToList();
    var cases = SweepGrid.Cases(name, requests, blockSize, shares, windows);
    int unique = SweepGrid.UniqueBlocks(requests);
    long keys = requests.Sum(r => (long)r.FullBlockKeys.Count);
    long ceiling = PrefixBound.Hits(requests);
    header.Add($"- {name}: {requests.Count} requests, {keys} full blocks, {unique} unique. Ceiling with every request "
        + $"run: {ceiling} hit blocks ({SweepReport.Percent(ceiling, keys)} of full blocks). "
        + $"GPU sizes: {string.Join(", ", SweepGrid.GpuSizes(requests, blockSize, shares))} (the last is room for all, a control).");

    // Cases share nothing, and every number is a count, so they can run in parallel and still give the same rows.
    var results = new SweepRow[cases.Count];
    int done = 0;
    Parallel.For(0, cases.Count, i =>
    {
        results[i] = SweepRunner.Run(requests, blockSize, cases[i]);
        int n = Interlocked.Increment(ref done);
        Console.Error.WriteLine($"[{clock.Elapsed:hh\\:mm\\:ss}] {name} {n}/{cases.Count}: {cases[i]}");
    });
    rows.AddRange(results);

    // The header's ceiling counts every request; each row's counts only the requests that fit its GPU. Say which.
    long skippedSomewhere = results.Count(r => r.Ceiling != ceiling);
    header.Add(skippedSomewhere == 0
        ? "  Nothing was skipped at any GPU size, so this ceiling is every row's ceiling."
        : $"  {skippedSomewhere} rows skipped requests too big for their GPU; their ceiling is lower (see the Ceiling column).");
}

var (failures, findings) = SweepChecks.Check(rows);
header.Add("");
header.Add($"Ran in {clock.Elapsed:hh\\:mm\\:ss}.");
header.Add("");

string stem = quick ? "results-quick" : "results";
File.WriteAllText(Path.Combine(outDir, stem + ".csv"), SweepReport.Csv(rows));
File.WriteAllText(Path.Combine(outDir, stem + ".md"),
    "# KV cache sweep on the Mooncake traces\n\n" + string.Join('\n', header) + "\n" + SweepReport.Markdown(rows, failures, findings));

Console.WriteLine($"{rows.Count} cases, {failures.Count} failures, {findings.Count} findings. Written to {Path.GetFullPath(outDir)}.");
foreach (var f in failures)
    Console.WriteLine("FAIL " + f);
foreach (var f in findings)
    Console.WriteLine("FINDING " + f);
return failures.Count == 0 ? 0 : 1;
