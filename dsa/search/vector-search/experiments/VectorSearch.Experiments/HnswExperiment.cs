using System.Diagnostics;
using System.Text;

namespace VectorSearch.Experiments;

/// <summary>
/// HNSW on SIFT (Part B): for each build setting (M, efConstruction), build time and memory, then recall@10,
/// distances and time (mean, p50, p95, p99) for every efSearch.
///
/// Parts, each in a fresh process (see <see cref="ChildRunner"/>): time-exact (<see cref="ExactBaseline"/>),
/// then "hnsw" once per build setting. Sanity check (ours, reported, not a gate): ns per distance for HNSW
/// vs exact search. HNSW jumps around memory, so it should cost more per distance than exact's straight scan,
/// but not wildly more; a big gap means look before trusting the row.
/// </summary>
public static class HnswExperiment
{
    const int K = ExperimentSettings.K, Seed = ExperimentSettings.Seed;
    const string CountFile = "hnsw-n.txt";

    public static int RunDriver(ExperimentSettings s)
    {
        var total = Stopwatch.StartNew();
        var common = s.ChildArgs();
        ChildRunner.Run([.. common, "--part", "time-exact"]);
        foreach (var (m, efc) in s.HnswConfigs) ChildRunner.Run([.. common, "--part", "hnsw", "--m", m.ToString(), "--efc", efc.ToString()]);

        var (_, exactMs, _) = ExactBaseline.Read(s);
        int n = int.Parse(File.ReadAllText(Path.Combine(s.PartsDir, CountFile)).Trim());
        double exactNsPerDistance = exactMs * 1e6 / n;

        var md = new StringBuilder();
        var csv = new StringBuilder("m,ef_construction,ef_search,recall_at_10,distances_per_query,ms_mean,ms_p50,ms_p95,ms_p99,spread_mean,ns_per_distance\n");
        md.AppendLine("# HNSW on SIFT: recall@10, work and time vs efSearch").AppendLine();
        md.AppendLine(RunInfo.MachineLine(s));
        md.AppendLine($"Data: SIFT1M (TEXMEX, CC0), first {n:N0} base vectors x 128{(n < 1_000_000 ? " (answer key computed by exact search)" : " (shipped ground truth)")}, queries {(s.Quick ? "first 1,000" : "10,000")}. Squared L2, k = {K}. Heuristic neighbour selection, Mmax0 = 2M, mL = 1/ln M, seed {Seed}, built single-threaded on the same pinned core as the searches.");
        md.AppendLine($"Time: first {s.TimedQueries:N0} queries, one at a time, pinned, {ExperimentSettings.WarmUp} warm-up, each query timed on its own; mean, p50, p95, p99 are medians over {ExperimentSettings.Repeats} repeats; spread = (max - min) / median of the mean, above {ExperimentSettings.SpreadLimit:P0} marked *. Each build setting ran in its own fresh process.").AppendLine();
        md.AppendLine($"**Exact search:** {exactMs:F3} ms per query = {exactNsPerDistance:F1} ns per distance (straight scan).").AppendLine();

        foreach (var (m, efc) in s.HnswConfigs) AppendConfig(s, m, efc, exactNsPerDistance, md, csv);

        md.AppendLine($"Total run time {total.Elapsed.TotalMinutes:F1} min.");
        File.WriteAllText(Path.Combine(s.OutDir, "results-hnsw.md"), md.ToString());
        File.WriteAllText(Path.Combine(s.OutDir, "results-hnsw.csv"), csv.ToString());
        ChildRunner.Log($"wrote {Path.Combine(s.OutDir, "results-hnsw.md")}; total {total.Elapsed.TotalMinutes:F1} min");
        return 0;
    }

    static void AppendConfig(ExperimentSettings s, int m, int efc, double exactNsPerDistance, StringBuilder md, StringBuilder csv)
    {
        string tag = $"{m}-{efc}";
        md.AppendLine($"## M = {m}, efConstruction = {efc}").AppendLine();
        md.AppendLine(File.ReadAllText(Path.Combine(s.PartsDir, $"hnsw-meta-{tag}.txt")).Trim()).AppendLine();
        md.AppendLine($"| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: {exactNsPerDistance:F1}) |");
        md.AppendLine("|---|---|---|---|---|---|---|---|");
        foreach (var r in File.ReadAllLines(Path.Combine(s.PartsDir, $"hnsw-{tag}.csv")).Skip(1).Select(l => l.Split(',')))
        {
            double recall = double.Parse(r[1]), dist = double.Parse(r[2]);
            double mean = double.Parse(r[3]), p50 = double.Parse(r[4]), p95 = double.Parse(r[5]), p99 = double.Parse(r[6]), spread = double.Parse(r[7]);
            double nsPerDistance = mean * 1e6 / dist;
            md.AppendLine($"| {r[0]} | {recall:F4} | {dist:F0} | {mean:F3} ({spread:P0}{Timing.Flag(spread)}) | {p50:F3} | {p95:F3} | {p99:F3} | {nsPerDistance:F1} |");
            csv.AppendLine($"{m},{efc},{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]},{r[7]},{nsPerDistance:F2}");
        }
        md.AppendLine();
    }

    public static int RunPart(ExperimentSettings s, int m, int efc)
    {
        var data = SiftData.Load(s, withLearn: false);
        File.WriteAllText(Path.Combine(s.PartsDir, CountFile), data.Base.Count.ToString());

        var build = HnswBuildReport.Measure(data.Base, m, efc, Seed);
        File.WriteAllText(Path.Combine(s.PartsDir, $"hnsw-meta-{m}-{efc}.txt"), build.Describe());
        ChildRunner.Log($"hnsw M {m} efC {efc}: build {build.Seconds:F1} s, heap +{build.HeapAddedMb:F1} MB");

        var index = build.Index;
        var rows = new StringBuilder("ef_search,recall_at_10,distances_per_query,ms_mean,ms_p50,ms_p95,ms_p99,spread_mean\n");
        foreach (int ef in ExperimentSettings.EfSearches)
        {
            var runs = Timing.RepeatPinned(q => index.Search(data.Queries[q], K, ef, out _), s.TimedQueries);
            var (recall, distances) = RecallAndWork(index, data, ef);
            double meanMs = Timing.Median(runs, x => x.Mean), p99 = Timing.Median(runs, x => x.P99);
            rows.AppendLine($"{ef},{recall:F4},{distances:F1},{meanMs:F4},{Timing.Median(runs, x => x.P50):F4},{Timing.Median(runs, x => x.P95):F4},{p99:F4},{Timing.Spread(runs.Select(x => x.Mean).ToArray()):F4}");
            ChildRunner.Log($"hnsw M {m} efC {efc} ef {ef,3}: recall {recall:F4}, {distances:F0} distances, mean {meanMs:F3} ms, p99 {p99:F3} ms");
        }
        File.WriteAllText(Path.Combine(s.PartsDir, $"hnsw-{m}-{efc}.csv"), rows.ToString());
        return 0;
    }

    /// <summary>Recall@10 and distances per query over all queries, in parallel (counting only, not timed).</summary>
    static (double Recall, double Distances) RecallAndWork(HnswIndex index, SiftData data, int ef)
    {
        long distSum = 0;
        var perQuery = new double[data.Queries.Count];
        Parallel.For(0, data.Queries.Count, q =>
        {
            var found = index.Search(data.Queries[q], K, ef, out int d);
            Interlocked.Add(ref distSum, d);
            perQuery[q] = Recall.AtK(found, data.Truth[q], K);
        });
        return (perQuery.Average(), (double)distSum / data.Queries.Count);
    }
}
