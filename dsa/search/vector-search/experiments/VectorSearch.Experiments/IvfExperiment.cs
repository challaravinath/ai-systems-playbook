using System.Diagnostics;
using System.Text;

namespace VectorSearch.Experiments;

/// <summary>
/// IVF on a dataset: recall@10 and time vs nprobe (Part A).
///
/// Parts, each in a fresh process (see <see cref="ChildRunner"/>):
///   recall      recall@10 and share scanned for every nlist and nprobe (counting only, run in parallel)
///   time-exact  exact search time (<see cref="ExactBaseline"/>)
///   time N      contiguous (A) and ids-only (B) IVF time for nlist N, every nprobe
/// Same-work check: at nprobe = nlist, IVF scores every vector, like exact search, so its time must be within
/// 20% of exact's. If not, that nlist's times are marked unreliable and not reported as numbers.
/// </summary>
public static class IvfExperiment
{
    const int K = ExperimentSettings.K, Seed = ExperimentSettings.Seed;

    /// <summary>
    /// Most A may cost per distance, as a multiple of exact search per vector. Healthy runs on 2026-12-10 sat at
    /// 1.01x-1.28x (more lists, smaller lists, cost a little more). 3x was too loose: a scan loop that PGO compiled
    /// badly ran at 1.95x and passed. 1.6x stops that and leaves room for noise.
    /// </summary>
    public const double MaxCostVsExact = 1.6;

    /// <summary>Queries used to time exact search as the cost reference.</summary>
    const int ReferenceQueries = 20;

    public static int RunDriver(ExperimentSettings s)
    {
        var total = Stopwatch.StartNew();
        var common = s.ChildArgs();
        ChildRunner.Run([.. common, "--part", "recall"]);
        ChildRunner.Run([.. common, "--part", "time-exact"]);
        foreach (int nlist in s.Nlists) ChildRunner.Run([.. common, "--part", "time", "--nlist", nlist.ToString()]);

        var (exactRecall, exactMs, exactSpread) = ExactBaseline.Read(s);
        var md = new StringBuilder();
        var csv = new StringBuilder("nlist,nprobe,recall_at_10,scanned_pct,ms_contiguous,spread_contiguous,ms_ids_only,spread_ids_only,time_status\n");
        md.AppendLine($"# IVF on {Dataset.Title(s)}: recall@10 and time vs nprobe").AppendLine();
        md.AppendLine(RunInfo.MachineLine(s));
        md.AppendLine($"Data: {Dataset.Describe(s)} Squared L2, k = {K}. k-means on the learn set, seed {Seed}, at most 20 rounds.");
        md.AppendLine($"Recall@10 by ids against the answer key, over all queries. {Timing.Method(s.TimedQueries)} A and B timed together. Cost check: A's time per distance (centroids plus vectors scanned) must stay within {MaxCostVsExact}x exact search's time per vector, or the run stops. Each part ran in its own fresh process.");
        md.AppendLine("A = contiguous lists (the index). B = ids only, pointing back into the base set (same results, checked).").AppendLine();
        md.AppendLine($"**Exact search:** recall@10 {exactRecall:F4}, {exactMs:F3} ms per query (spread {exactSpread:P1}{Timing.Flag(exactSpread)}).").AppendLine();

        foreach (int nlist in s.Nlists) AppendNlist(s, nlist, exactMs, md, csv);

        md.AppendLine($"Total run time {total.Elapsed.TotalMinutes:F1} min.");
        File.WriteAllText(Path.Combine(s.OutDir, $"results{s.ResultsSuffix}.md"), md.ToString());
        File.WriteAllText(Path.Combine(s.OutDir, $"results{s.ResultsSuffix}.csv"), csv.ToString());
        ChildRunner.Log($"wrote {Path.Combine(s.OutDir, $"results{s.ResultsSuffix}.md")}; total {total.Elapsed.TotalMinutes:F1} min");
        return 0;
    }

    static void AppendNlist(ExperimentSettings s, int nlist, double exactMs, StringBuilder md, StringBuilder csv)
    {
        var meta = File.ReadAllText(Path.Combine(s.PartsDir, $"meta-{nlist}.txt")).Trim();
        var recallRows = File.ReadAllLines(Path.Combine(s.PartsDir, $"recall-{nlist}.csv")).Skip(1).Select(l => l.Split(',')).ToArray();
        var timeRows = File.ReadAllLines(Path.Combine(s.PartsDir, $"time-{nlist}.csv")).Skip(1).Select(l => l.Split(',')).ToDictionary(r => r[0]);

        double fullA = double.Parse(timeRows[nlist.ToString()][1]);
        double gap = Math.Abs(fullA - exactMs) / exactMs;
        bool trusted = gap <= ExperimentSettings.SameWorkLimit;

        md.AppendLine($"## nlist = {nlist}").AppendLine();
        md.AppendLine(meta).AppendLine();
        md.AppendLine(trusted
            ? $"Same-work check passed: at nprobe = {nlist}, IVF took {fullA:F3} ms vs exact {exactMs:F3} ms ({gap:P0} apart, limit {ExperimentSettings.SameWorkLimit:P0})."
            : $"**Same-work check FAILED:** at nprobe = {nlist}, IVF took {fullA:F3} ms vs exact {exactMs:F3} ms ({gap:P0} apart, limit {ExperimentSettings.SameWorkLimit:P0}). Times for this nlist are not reported.").AppendLine();
        md.AppendLine("| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |");
        md.AppendLine("|---|---|---|---|---|---|");
        foreach (var r in recallRows)
        {
            string nprobe = r[1];
            var t = timeRows[nprobe];
            double msA = double.Parse(t[1]), spA = double.Parse(t[2]), msB = double.Parse(t[3]), spB = double.Parse(t[4]);
            string status = !trusted ? "same_work_failed" : spA > ExperimentSettings.SpreadLimit || spB > ExperimentSettings.SpreadLimit ? "spread_high" : "ok";
            string aCell = trusted ? $"{msA:F3} ({spA:P0}{Timing.Flag(spA)})" : "not reported";
            string bCell = trusted ? $"{msB:F3} ({spB:P0}{Timing.Flag(spB)})" : "not reported";
            string ratio = trusted ? $"{msB / msA:F2}" : "-";
            md.AppendLine($"| {nprobe} | {double.Parse(r[2]):F4} | {double.Parse(r[3]):F2}% | {aCell} | {bCell} | {ratio} |");
            csv.AppendLine($"{nlist},{nprobe},{r[2]},{r[3]},{(trusted ? t[1] : "")},{(trusted ? t[2] : "")},{(trusted ? t[3] : "")},{(trusted ? t[4] : "")},{status}");
        }
        md.AppendLine();
    }

    public static int RunRecall(ExperimentSettings s)
    {
        var data = Dataset.Load(s, withLearn: true);
        foreach (int nlist in s.Nlists)
        {
            var sw = Stopwatch.StartNew();
            var km = KMeans.Train(data.Learn!, nlist, Seed);
            double trainS = sw.Elapsed.TotalSeconds;
            sw.Restart();
            var index = IvfIndex.Build(data.Base, km, Metric.SquaredL2);
            double buildS = sw.Elapsed.TotalSeconds;
            var idsOnly = IdsOnlyIvf.Build(data.Base, km);
            var sizes = Enumerable.Range(0, nlist).Select(index.ListSize).ToArray();
            double mean = sizes.Average(), sd = Math.Sqrt(sizes.Average(x => (x - mean) * (x - mean)));
            File.WriteAllText(Path.Combine(s.PartsDir, $"meta-{nlist}.txt"),
                $"k-means: {km.Rounds} rounds, converged {km.Converged}, empty-cluster reseeds {km.EmptyReseeds}, cost {km.Costs[0]:E3} in round 1, {km.Costs[^1]:E3} in the last round, {trainS:F1} s. Build: {buildS:F1} s. List sizes: min {sizes.Min():N0}, max {sizes.Max():N0}, mean {mean:N0}, standard deviation {sd:N0}.");

            var rows = new StringBuilder("nlist,nprobe,recall_at_10,scanned_pct\n");
            for (int nprobe = 1; nprobe <= nlist; nprobe *= 2)
            {
                long scannedSum = 0;
                var perQuery = new double[data.Queries.Count];
                int np = nprobe;
                Parallel.For(0, data.Queries.Count, q =>
                {
                    var r = index.Search(data.Queries[q], K, np, out int scanned);
                    Interlocked.Add(ref scannedSum, scanned);
                    perQuery[q] = Recall.AtK(r, data.Truth[q], K);
                });
                // Same lists, same order, same heap: B must return exactly what A returns.
                Parallel.For(0, s.TimedQueries, q =>
                {
                    if (!index.Search(data.Queries[q], K, np).AsSpan().SequenceEqual(idsOnly.Search(data.Queries[q], K, np)))
                        throw new InvalidOperationException($"ids-only result differs at nlist {nlist}, nprobe {np}, query {q}");
                });
                double recall = perQuery.Average(), scannedPct = 100.0 * scannedSum / data.Queries.Count / data.Base.Count;
                rows.AppendLine($"{nlist},{nprobe},{recall:F4},{scannedPct:F3}");
                ChildRunner.Log($"recall nlist {nlist} nprobe {nprobe,4}: {recall:F4}, scanned {scannedPct:F2}%");
            }
            File.WriteAllText(Path.Combine(s.PartsDir, $"recall-{nlist}.csv"), rows.ToString());
        }
        return 0;
    }

    public static int RunTime(ExperimentSettings s, int nlist)
    {
        var data = Dataset.Load(s, withLearn: true);
        var km = KMeans.Train(data.Learn!, nlist, Seed);
        var index = IvfIndex.Build(data.Base, km, Metric.SquaredL2);
        var idsOnly = IdsOnlyIvf.Build(data.Base, km);

        // The reference for the cost check: exact search on the same data, timed the same way.
        var exact = new ExactSearch(data.Base, Metric.SquaredL2);
        var exactRuns = Timing.RepeatPinned(q => exact.Search(data.Queries[q], K), Math.Min(ReferenceQueries, s.TimedQueries));
        double exactNs = Timing.Median(exactRuns, x => x.Mean) * 1e6 / data.Base.Count;
        ChildRunner.Log($"time nlist {nlist}: exact search {exactNs:F1} ns per vector (reference for the cost check)");

        var rows = new StringBuilder("nprobe,ms_a,spread_a,ms_b,spread_b\n");
        for (int nprobe = 1; nprobe <= nlist; nprobe *= 2)
        {
            int np = nprobe;
            Func<int, Neighbor[]> a = q => index.Search(data.Queries[q], K, np), b = q => idsOnly.Search(data.Queries[q], K, np);
            var runs = Timing.Interleaved([a, b], s.TimedQueries);
            double msA = Timing.Median(runs[0], x => x.Mean), msB = Timing.Median(runs[1], x => x.Mean);
            double spA = Timing.Spread(runs[0]), spB = Timing.Spread(runs[1]);

            long distances = 0;
            Parallel.For(0, s.TimedQueries, q =>
            {
                index.Search(data.Queries[q], K, np, out int scanned);
                Interlocked.Add(ref distances, nlist + scanned);
            });
            double ratio = CostVsExact(msA, distances / (double)s.TimedQueries, exactNs);
            rows.AppendLine($"{nprobe},{msA:F4},{spA:F4},{msB:F4},{spB:F4}");
            ChildRunner.Log($"time nlist {nlist} nprobe {nprobe,4}: A {msA:F3} ms ({spA:P0})  B {msB:F3} ms ({spB:P0})  A cost {ratio:F2}x exact per distance");
            RequireNearExactCost(ratio, $"nlist {nlist}, nprobe {nprobe}");
        }
        File.WriteAllText(Path.Combine(s.PartsDir, $"time-{nlist}.csv"), rows.ToString());
        return 0;
    }

    /// <summary>
    /// A's time per distance over exact search's time per vector. Both run the same distance code and the same
    /// heap over contiguous rows, so a healthy run is near 1. Distances = the nlist centroids plus the vectors scanned.
    /// </summary>
    internal static double CostVsExact(double msPerQuery, double distancesPerQuery, double exactNsPerVector) =>
        msPerQuery * 1e6 / distancesPerQuery / exactNsPerVector;

    /// <summary>
    /// Stops the run when A costs more than <see cref="MaxCostVsExact"/> times exact search per distance. On
    /// 2026-12-10 a harness refactor left A's scan loop several times slower per distance than exact search
    /// (dynamic PGO compiled it badly, see ChildRunner), and hours of sweeps ran before the report-time
    /// same-work check could say so; this check says it at the first nprobe.
    /// </summary>
    internal static void RequireNearExactCost(double ratio, string where)
    {
        if (!(ratio <= MaxCostVsExact))
            throw new InvalidOperationException(
                $"IVF cost check failed at {where}: {ratio:F2}x exact search per distance (limit {MaxCostVsExact}x). " +
                "Same distance code, so the timing is wrong, not the index. Stopping before more times are written.");
    }
}
