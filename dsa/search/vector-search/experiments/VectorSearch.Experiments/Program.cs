using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using VectorSearch;
using VectorSearch.Experiments;

// IVF on SIFT1M: recall@10 and time vs nprobe (decisions P4-1..P4-6 in the topic doc).
//
//   dotnet run -c Release --project experiments/VectorSearch.Experiments -- <folder with sift_*.fvecs> [--out dir] [--machine "cpu name"] [--quick]
//
// Why separate processes: timed inside one long sweep, IVF scanning every list took 228-235 ms per query, while the same
// code timed in a fresh process took 25-30 ms, the same as exact search (same work). The cause was not found. So each
// part runs in its own fresh process, started by this driver:
//   recall      recall@10 and share scanned for every nlist and nprobe (counting only, run in parallel)
//   time-exact  exact search time
//   time N      contiguous (A) and ids-only (B) IVF time for nlist N, every nprobe
// Same-work check: at nprobe = nlist, IVF scores every vector, like exact search, so its time must be within 20% of
// exact's. If not, that nlist's times are marked unreliable and not reported as numbers.
//
// Timing: first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority (CpuPin),
// 50 warm-up queries, Stopwatch; 3 repeats with A and B interleaved; median and spread = (max - min) / median.

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
const int K = 10, Seed = 1, WarmUp = 50, Repeats = 3;
const double SpreadLimit = 0.10, SameWorkLimit = 0.20;

if (args.Length < 1) { Console.Error.WriteLine("usage: <sift folder> [--out dir] [--machine name] [--quick]"); return 2; }
string folder = args[0];
string outDir = Arg("--out") ?? Path.Combine(AppContext.BaseDirectory, "results");
string machine = Arg("--machine") ?? "not given";
bool quick = args.Contains("--quick");
string mode = Arg("--part") ?? "driver";
int[] nlists = quick ? [256] : [256, 512, 1024, 2048];
int timedQueries = quick ? 200 : 1000;
string parts = Path.Combine(outDir, "parts");
Directory.CreateDirectory(parts);

return mode switch
{
    "recall" => RunRecall(),
    "time-exact" => RunTimeExact(),
    "time" => RunTime(int.Parse(Arg("--nlist")!)),
    _ => RunDriver(),
};

// ---------- driver ----------
int RunDriver()
{
    var total = Stopwatch.StartNew();
    var common = new List<string> { folder, "--out", outDir };
    if (quick) common.Add("--quick");

    Child([.. common, "--part", "recall"]);
    Child([.. common, "--part", "time-exact"]);
    foreach (int nlist in nlists) Child([.. common, "--part", "time", "--nlist", nlist.ToString()]);

    var exact = File.ReadAllLines(Path.Combine(parts, "exact.csv"))[1].Split(',');
    double exactRecall = double.Parse(exact[0]), exactMs = double.Parse(exact[1]), exactSpread = double.Parse(exact[2]);
    var cpus = CpuPin.Processors();
    string cpuLine = cpus.Count == 0 ? "efficiency classes unknown" : string.Join(", ", cpus.GroupBy(c => c.Class).OrderByDescending(g => g.Key).Select(g => $"class {g.Key}: {g.Count()} logical processors"));

    var md = new StringBuilder();
    var csv = new StringBuilder("nlist,nprobe,recall_at_10,scanned_pct,ms_contiguous,spread_contiguous,ms_ids_only,spread_ids_only,time_status\n");
    md.AppendLine("# IVF on SIFT1M: recall@10 and time vs nprobe").AppendLine();
    md.AppendLine($"Run {DateTime.Now:yyyy-MM-dd HH:mm}. Machine: {machine}, {Environment.ProcessorCount} logical processors ({cpuLine}), {RuntimeInformation.OSDescription}, {RuntimeInformation.FrameworkDescription}, Vector<float>.Count = {Vector<float>.Count}.");
    md.AppendLine($"Data: SIFT1M (TEXMEX, CC0): base 1,000,000 x 128, learn 100,000, queries 10,000{(quick ? " (quick run: first 1,000)" : "")}. Squared L2, k = {K}. k-means on the learn set, seed {Seed}, at most 20 rounds.");
    md.AppendLine($"Recall@10 by ids against the shipped ground truth, over all queries. Time: first {timedQueries:N0} queries, one at a time, one thread pinned to a fastest-class core at high priority, {WarmUp} warm-up queries, Stopwatch, median of {Repeats} repeats with A and B interleaved; spread = (max - min) / median, above {SpreadLimit:P0} marked *. Each part ran in its own fresh process (see the note in Program.cs).");
    md.AppendLine($"A = contiguous lists (the index). B = ids only, pointing back into the base set (same results, checked).").AppendLine();
    md.AppendLine($"**Exact search:** recall@10 {exactRecall:F4}, {exactMs:F3} ms per query (spread {exactSpread:P1}{Flag(exactSpread)}).").AppendLine();

    foreach (int nlist in nlists)
    {
        var meta = File.ReadAllText(Path.Combine(parts, $"meta-{nlist}.txt")).Trim();
        var recallRows = File.ReadAllLines(Path.Combine(parts, $"recall-{nlist}.csv")).Skip(1).Select(l => l.Split(',')).ToArray();
        var timeRows = File.ReadAllLines(Path.Combine(parts, $"time-{nlist}.csv")).Skip(1).Select(l => l.Split(',')).ToDictionary(r => r[0]);

        double fullA = double.Parse(timeRows[nlist.ToString()][1]);
        double gap = Math.Abs(fullA - exactMs) / exactMs;
        bool trusted = gap <= SameWorkLimit;

        md.AppendLine($"## nlist = {nlist}").AppendLine();
        md.AppendLine(meta).AppendLine();
        md.AppendLine(trusted
            ? $"Same-work check passed: at nprobe = {nlist}, IVF took {fullA:F3} ms vs exact {exactMs:F3} ms ({gap:P0} apart, limit {SameWorkLimit:P0})."
            : $"**Same-work check FAILED:** at nprobe = {nlist}, IVF took {fullA:F3} ms vs exact {exactMs:F3} ms ({gap:P0} apart, limit {SameWorkLimit:P0}). Times for this nlist are not reported.").AppendLine();
        md.AppendLine("| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |");
        md.AppendLine("|---|---|---|---|---|---|");
        foreach (var r in recallRows)
        {
            string nprobe = r[1];
            var t = timeRows[nprobe];
            double msA = double.Parse(t[1]), spA = double.Parse(t[2]), msB = double.Parse(t[3]), spB = double.Parse(t[4]);
            string status = !trusted ? "same_work_failed" : spA > SpreadLimit || spB > SpreadLimit ? "spread_high" : "ok";
            string aCell = trusted ? $"{msA:F3} ({spA:P0}{Flag(spA)})" : "not reported";
            string bCell = trusted ? $"{msB:F3} ({spB:P0}{Flag(spB)})" : "not reported";
            string ratio = trusted ? $"{msB / msA:F2}" : "-";
            md.AppendLine($"| {nprobe} | {double.Parse(r[2]):F4} | {double.Parse(r[3]):F2}% | {aCell} | {bCell} | {ratio} |");
            csv.AppendLine($"{nlist},{nprobe},{r[2]},{r[3]},{(trusted ? t[1] : "")},{(trusted ? t[2] : "")},{(trusted ? t[3] : "")},{(trusted ? t[4] : "")},{status}");
        }
        md.AppendLine();
    }
    md.AppendLine($"Total run time {total.Elapsed.TotalMinutes:F1} min.");
    File.WriteAllText(Path.Combine(outDir, "results.md"), md.ToString());
    File.WriteAllText(Path.Combine(outDir, "results.csv"), csv.ToString());
    Log($"wrote {Path.Combine(outDir, "results.md")}; total {total.Elapsed.TotalMinutes:F1} min");
    return 0;
}

void Child(string[] childArgs)
{
    var info = new ProcessStartInfo(Environment.ProcessPath!) { UseShellExecute = false };
    foreach (var a in childArgs) info.ArgumentList.Add(a);
    Log($"start: {string.Join(' ', childArgs.Skip(1))}");
    using var p = Process.Start(info)!;
    p.WaitForExit();
    if (p.ExitCode != 0) throw new InvalidOperationException($"part failed ({p.ExitCode}): {string.Join(' ', childArgs)}");
}

// ---------- parts ----------
int RunRecall()
{
    var (learn, baseSet, queries, truth) = Load();
    foreach (int nlist in nlists)
    {
        var sw = Stopwatch.StartNew();
        var km = KMeans.Train(learn, nlist, Seed);
        double trainS = sw.Elapsed.TotalSeconds;
        sw.Restart();
        var index = IvfIndex.Build(baseSet, km, Metric.SquaredL2);
        double buildS = sw.Elapsed.TotalSeconds;
        var idsOnly = IdsOnlyIvf.Build(baseSet, km);
        var sizes = Enumerable.Range(0, nlist).Select(index.ListSize).ToArray();
        double mean = sizes.Average(), sd = Math.Sqrt(sizes.Average(s => (s - mean) * (s - mean)));
        File.WriteAllText(Path.Combine(parts, $"meta-{nlist}.txt"),
            $"k-means: {km.Rounds} rounds, converged {km.Converged}, empty-cluster reseeds {km.EmptyReseeds}, cost {km.Costs[0]:E3} -> {km.Costs[^1]:E3}, {trainS:F1} s. Build: {buildS:F1} s. List sizes: min {sizes.Min():N0}, max {sizes.Max():N0}, mean {mean:N0}, standard deviation {sd:N0}.");

        var rows = new StringBuilder("nlist,nprobe,recall_at_10,scanned_pct\n");
        for (int nprobe = 1; nprobe <= nlist; nprobe *= 2)
        {
            long scannedSum = 0;
            var perQuery = new double[queries.Count];
            int np = nprobe;
            Parallel.For(0, queries.Count, q =>
            {
                var r = index.Search(queries[q], K, np, out int scanned);
                Interlocked.Add(ref scannedSum, scanned);
                perQuery[q] = Recall.AtK(r, truth[q], K);
            });
            // Same lists, same order, same heap: B must return exactly what A returns.
            Parallel.For(0, timedQueries, q =>
            {
                if (!index.Search(queries[q], K, np).AsSpan().SequenceEqual(idsOnly.Search(queries[q], K, np)))
                    throw new InvalidOperationException($"ids-only result differs at nlist {nlist}, nprobe {np}, query {q}");
            });
            double recall = perQuery.Average(), scannedPct = 100.0 * scannedSum / queries.Count / baseSet.Count;
            rows.AppendLine($"{nlist},{nprobe},{recall:F4},{scannedPct:F3}");
            Log($"recall nlist {nlist} nprobe {nprobe,4}: {recall:F4}, scanned {scannedPct:F2}%");
        }
        File.WriteAllText(Path.Combine(parts, $"recall-{nlist}.csv"), rows.ToString());
    }
    return 0;
}

int RunTimeExact()
{
    var (_, baseSet, queries, truth) = Load();
    var exact = new ExactSearch(baseSet, Metric.SquaredL2);
    var runs = new double[Repeats];
    CpuPin.RunPinned(() => { for (int r = 0; r < Repeats; r++) runs[r] = TimePerQuery(q => exact.Search(queries[q], K)); });
    var perQuery = new double[queries.Count];
    Parallel.For(0, queries.Count, q => perQuery[q] = Recall.AtK(exact.Search(queries[q], K), truth[q], K));
    File.WriteAllText(Path.Combine(parts, "exact.csv"), $"recall_at_10,ms,spread\n{perQuery.Average():F4},{Median(runs):F4},{Spread(runs):F4}\n");
    Log($"exact: {Median(runs):F3} ms (spread {Spread(runs):P1}), recall {perQuery.Average():F4}");
    return 0;
}

int RunTime(int nlist)
{
    var (learn, baseSet, queries, _) = Load();
    var km = KMeans.Train(learn, nlist, Seed);
    var index = IvfIndex.Build(baseSet, km, Metric.SquaredL2);
    var idsOnly = IdsOnlyIvf.Build(baseSet, km);
    var rows = new StringBuilder("nprobe,ms_a,spread_a,ms_b,spread_b\n");
    for (int nprobe = 1; nprobe <= nlist; nprobe *= 2)
    {
        int np = nprobe;
        var runsA = new double[Repeats];
        var runsB = new double[Repeats];
        CpuPin.RunPinned(() =>
        {
            for (int r = 0; r < Repeats; r++)
                if (r % 2 == 0) { runsA[r] = TimePerQuery(q => index.Search(queries[q], K, np)); runsB[r] = TimePerQuery(q => idsOnly.Search(queries[q], K, np)); }
                else { runsB[r] = TimePerQuery(q => idsOnly.Search(queries[q], K, np)); runsA[r] = TimePerQuery(q => index.Search(queries[q], K, np)); }
        });
        rows.AppendLine($"{nprobe},{Median(runsA):F4},{Spread(runsA):F4},{Median(runsB):F4},{Spread(runsB):F4}");
        Log($"time nlist {nlist} nprobe {nprobe,4}: A {Median(runsA):F3} ms ({Spread(runsA):P0})  B {Median(runsB):F3} ms ({Spread(runsB):P0})");
    }
    File.WriteAllText(Path.Combine(parts, $"time-{nlist}.csv"), rows.ToString());
    return 0;
}

// ---------- helpers ----------
(VectorSet Learn, VectorSet Base, VectorSet Queries, IdRows Truth) Load()
{
    var learn = Texmex.ReadFvecs(Path.Combine(folder, "sift_learn.fvecs"));
    var baseSet = Texmex.ReadFvecs(Path.Combine(folder, "sift_base.fvecs"));
    var queries = Texmex.ReadFvecs(Path.Combine(folder, "sift_query.fvecs"), quick ? 1000 : int.MaxValue);
    var truth = Texmex.ReadIvecs(Path.Combine(folder, "sift_groundtruth.ivecs"), queries.Count);
    return (learn, baseSet, queries, truth);
}

// Mean ms per query. Each query is timed on its own (Latency.Measure); the mean of those is the same work as
// timing the whole batch, plus about two Stopwatch reads per query.
double TimePerQuery(Func<int, Neighbor[]> search) => Latency.Summarize(Latency.Measure(search, WarmUp, timedQueries)).Mean;

static double Median(double[] xs) { var s = xs.Order().ToArray(); return s.Length % 2 == 1 ? s[s.Length / 2] : (s[s.Length / 2 - 1] + s[s.Length / 2]) / 2; }
static double Spread(double[] xs) => (xs.Max() - xs.Min()) / Median(xs);
static string Flag(double spread) => spread > SpreadLimit ? " *" : "";

string? Arg(string name)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
}

static void Log(string line) => Console.WriteLine($"[{DateTime.Now:HH:mm:ss}] {line}");
