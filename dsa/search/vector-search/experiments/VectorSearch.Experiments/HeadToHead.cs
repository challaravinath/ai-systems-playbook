using System.Diagnostics;
using System.Text;

namespace VectorSearch.Experiments;

/// <summary>
/// IVF vs HNSW at the same recall. For each target recall (<see cref="OperatingPoints.Targets"/>), the setting each
/// index needs is read from its own sweep (<see cref="OperatingPoints"/>); both indexes are then rebuilt at those
/// settings in one fresh process and timed in turns, so they share the same machine state:
///   build      each on the same pinned core (IVF's k-means and list assignment are parallel elsewhere; here both
///              get one core, so build times compare like for like)
///   memory     managed heap the build added. IVF stores its own copy of the vectors in list order; HNSW reads the
///              shared base set, so its figure is the graph only. The report says so.
///   recall     recall@10 and distances per query over all queries, re-measured (not copied from the sweep)
///   latency    the same Latency code for both, pinned, warm-up first; repeats alternate which index goes first
///
///   &lt;data folder&gt; [--data name] --part compare --sweeps &lt;folder with the sweep csv files&gt; [--out dir]
/// </summary>
public static class HeadToHead
{
    const int K = ExperimentSettings.K, Seed = ExperimentSettings.Seed;
    const double Mb = 1024 * 1024;
    const string Header = "index,setting,recall_at_10,distances_per_query,ms_mean,ms_p50,ms_p95,ms_p99,spread_mean,build_s,heap_added_mb";

    public static int RunDriver(ExperimentSettings s)
    {
        var total = Stopwatch.StartNew();
        string sweeps = Sweeps(s);
        foreach (double target in OperatingPoints.Targets)
            ChildRunner.Run([.. s.ChildArgs(), "--part", "compare-target", "--target", target.ToString("F2"), "--sweeps", sweeps]);

        var md = new StringBuilder();
        var csv = new StringBuilder("target," + Header + "\n");
        md.AppendLine($"# IVF vs HNSW on {Dataset.Title(s)} at the same recall").AppendLine();
        md.AppendLine(RunInfo.MachineLine(s));
        md.AppendLine($"Data: {Dataset.Describe(s)} Squared L2, k = {K}, seed {Seed}.");
        md.AppendLine($"Settings: for each target, the setting with the lowest mean time in that index's own sweep whose recall@10 reaches the target (IVF rows whose sweep time was not trusted are skipped). Sweeps read from results{s.ResultsSuffix}.csv and results-hnsw{s.ResultsSuffix}.csv.");
        md.AppendLine($"Both indexes rebuilt in one fresh process per target and built on the same pinned core. Recall@10 and distances per query re-measured over all queries. Time: first {s.TimedQueries:N0} queries, one at a time, pinned, {ExperimentSettings.WarmUp} warm-up, each query timed on its own; medians over {ExperimentSettings.Repeats} repeats, alternating which index goes first; spread = (max - min) / median of the mean, above {ExperimentSettings.SpreadLimit:P0} marked *.");
        md.AppendLine("Memory: managed heap added by the build. IVF keeps its own copy of the vectors in list order, so its figure includes them; HNSW reads the shared base vectors, so its figure is the graph only.").AppendLine();

        foreach (double target in OperatingPoints.Targets)
        {
            md.AppendLine($"## Recall@10 at least {target:F2}").AppendLine();
            md.AppendLine("| index | setting | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | build s | memory MB |");
            md.AppendLine("|---|---|---|---|---|---|---|---|---|---|");
            foreach (var line in File.ReadAllLines(PartFile(s, target)).Skip(1))
            {
                var c = line.Split(',');
                double spread = double.Parse(c[8]);
                md.AppendLine($"| {c[0]} | {c[1]} | {double.Parse(c[2]):F4} | {double.Parse(c[3]):N0} | {double.Parse(c[4]):F3} ({spread:P0}{Timing.Flag(spread)}) | {double.Parse(c[5]):F3} | {double.Parse(c[6]):F3} | {double.Parse(c[7]):F3} | {double.Parse(c[9]):F1} | {double.Parse(c[10]):F1} |");
                csv.AppendLine($"{target:F2},{line}");
            }
            md.AppendLine();
        }

        md.AppendLine($"Total run time {total.Elapsed.TotalMinutes:F1} min.");
        File.WriteAllText(Path.Combine(s.OutDir, $"comparison{s.ResultsSuffix}.md"), md.ToString());
        File.WriteAllText(Path.Combine(s.OutDir, $"comparison{s.ResultsSuffix}.csv"), csv.ToString());
        ChildRunner.Log($"wrote {Path.Combine(s.OutDir, $"comparison{s.ResultsSuffix}.md")}; total {total.Elapsed.TotalMinutes:F1} min");
        return 0;
    }

    /// <summary>One target recall: pick, rebuild, re-measure and time both indexes. Writes parts/compare-{target}.csv.</summary>
    public static int RunTarget(ExperimentSettings s, double target)
    {
        var data = Dataset.Load(s, withLearn: true);
        string sweeps = Sweeps(s);
        var ivfPick = OperatingPoints.Fastest(OperatingPoints.ReadIvf(File.ReadLines(Path.Combine(sweeps, $"results{s.ResultsSuffix}.csv")), data.Base.Count), target)
            ?? throw new InvalidOperationException($"No trusted IVF setting in the sweep reaches recall {target}.");
        var hnswPick = OperatingPoints.Fastest(OperatingPoints.ReadHnsw(File.ReadLines(Path.Combine(sweeps, $"results-hnsw{s.ResultsSuffix}.csv"))), target)
            ?? throw new InvalidOperationException($"No HNSW setting in the sweep reaches recall {target}.");

        var (nlist, nprobe) = ivfPick.Ivf;
        long heapBefore = GC.GetTotalMemory(forceFullCollection: true);
        IvfIndex ivf = null!;
        var clock = Stopwatch.StartNew();
        CpuPin.RunPinned(() => ivf = IvfIndex.Build(data.Base, KMeans.Train(data.Learn!, nlist, Seed), Metric.SquaredL2));
        double ivfBuildS = clock.Elapsed.TotalSeconds;
        long ivfHeap = GC.GetTotalMemory(forceFullCollection: true) - heapBefore;
        ChildRunner.Log($"compare {target:F2}: IVF {ivfPick.Setting} built in {ivfBuildS:F1} s, +{ivfHeap / Mb:F1} MB");

        var (m, efc, ef) = hnswPick.Hnsw;
        var hnsw = HnswBuildReport.Measure(data.Base, m, efc, Seed);
        ChildRunner.Log($"compare {target:F2}: HNSW {hnswPick.Setting} built in {hnsw.Seconds:F1} s, +{hnsw.HeapAddedMb:F1} MB");

        Func<int, Neighbor[]> ivfSearch = q => ivf.Search(data.Queries[q], K, nprobe);
        Func<int, Neighbor[]> hnswSearch = q => hnsw.Index.Search(data.Queries[q], K, ef, out _);
        var (ivfRecall, ivfWork) = RecallAndWork(data, q => (ivf.Search(data.Queries[q], K, nprobe, out int scanned), nlist + scanned));
        var (hnswRecall, hnswWork) = RecallAndWork(data, q => (hnsw.Index.Search(data.Queries[q], K, ef, out int d), d));

        var ivfRuns = new LatencySummary[ExperimentSettings.Repeats];
        var hnswRuns = new LatencySummary[ExperimentSettings.Repeats];
        CpuPin.RunPinned(() =>
        {
            for (int r = 0; r < ExperimentSettings.Repeats; r++)
                if (r % 2 == 0) { ivfRuns[r] = Once(ivfSearch, s); hnswRuns[r] = Once(hnswSearch, s); }
                else { hnswRuns[r] = Once(hnswSearch, s); ivfRuns[r] = Once(ivfSearch, s); }
        });

        var rows = new StringBuilder(Header + "\n");
        rows.AppendLine(Row("IVF", ivfPick.Setting, ivfRecall, ivfWork, ivfRuns, ivfBuildS, ivfHeap / Mb));
        rows.AppendLine(Row("HNSW", hnswPick.Setting, hnswRecall, hnswWork, hnswRuns, hnsw.Seconds, hnsw.HeapAddedMb));
        File.WriteAllText(PartFile(s, target), rows.ToString());
        ChildRunner.Log($"compare {target:F2}: IVF recall {ivfRecall:F4}, mean {Timing.Median(ivfRuns, x => x.Mean):F3} ms; HNSW recall {hnswRecall:F4}, mean {Timing.Median(hnswRuns, x => x.Mean):F3} ms");
        return 0;
    }

    static LatencySummary Once(Func<int, Neighbor[]> search, ExperimentSettings s) =>
        Latency.Summarize(Latency.Measure(search, ExperimentSettings.WarmUp, s.TimedQueries));

    /// <summary>Recall@10 and distances per query over all queries, in parallel (counting only, not timed).</summary>
    static (double Recall, double Work) RecallAndWork(Dataset data, Func<int, (Neighbor[] Found, int Work)> search)
    {
        long work = 0;
        var perQuery = new double[data.Queries.Count];
        Parallel.For(0, data.Queries.Count, q =>
        {
            var (found, w) = search(q);
            Interlocked.Add(ref work, w);
            perQuery[q] = Recall.AtK(found, data.Truth[q], K);
        });
        return (perQuery.Average(), (double)work / data.Queries.Count);
    }

    static string Row(string index, string setting, double recall, double work, LatencySummary[] runs, double buildS, double heapMb) =>
        $"{index},{setting.Replace(",", ";")},{recall:F4},{work:F1},{Timing.Median(runs, x => x.Mean):F4},{Timing.Median(runs, x => x.P50):F4}," +
        $"{Timing.Median(runs, x => x.P95):F4},{Timing.Median(runs, x => x.P99):F4},{Timing.Spread(runs.Select(x => x.Mean).ToArray()):F4},{buildS:F1},{heapMb:F1}";

    static string PartFile(ExperimentSettings s, double target) => Path.Combine(s.PartsDir, $"compare-{target:F2}.csv");

    static string Sweeps(ExperimentSettings s) => s.Arg("--sweeps") ?? throw new ArgumentException("--sweeps <folder with the sweep csv files> is needed.");
}
