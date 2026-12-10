namespace VectorSearch.Experiments;

/// <summary>
/// Why a full IVF scan (nprobe = nlist) costs more than exact search as nlist grows (clustered run 2026-12-10:
/// 5, 12, 15, 25 % over exact for nlist 256..2048). Times five full scans of the same vectors in one process,
/// interleaved: exact; the real index; and a copy of the index's layout scanned three ways: lists in centroid
/// order (what the index does), lists in storage order, and one flat loop with no lists at all.
/// All five score every vector, so all must return exactly exact search's answer; checked first.
///   copy centroid ~ real index, copy storage ~ exact  -> the jumps between lists are the cost
///   copy storage ~ copy centroid > flat ~ exact      -> the per-list loop is the cost
///
/// Result 2026-12-10, clustered, nlist 2048, 200 queries, ms per query (x exact):
///                      Dynamic PGO on    off (DOTNET_TieredPGO=0)
///   exact              22.4 (1.00)       23.8 (1.00)
///   index full scan    43.7 (1.95)       29.8 (1.26)
///   copy, centroid     29.2 (1.30)       29.2 (1.23)
///   copy, storage      26.0 (1.16)       25.9 (1.09)
///   copy, flat loop    25.1 (1.12)       25.8 (1.08)
/// So the 25 % same-work gap at nlist 2048 is about 12 % from jumping between small lists in memory
/// (centroid vs storage order) plus about 10 % from the scan's per-vector id lookup and span slicing
/// (flat loop vs exact); the per-list loop itself costs little. Separately, with PGO on, the JIT gave the
/// index's own search much slower code in this process than the identical copy: the scan loop is open to
/// PGO choices, the same kind of effect Distance had (see its remarks). Fixed by a scan loop generic over the
/// metric (IvfIndex.ScanLists): after it, index full scan 1.20x-1.25x with PGO on (3 runs), 1.19x off.
/// </summary>
public static class ScanOrderCheck
{
    const int K = ExperimentSettings.K, Queries = 200;

    public static int Run(ExperimentSettings s, int nlist)
    {
        var data = Dataset.Load(s, withLearn: true);
        var km = KMeans.Train(data.Learn!, nlist, ExperimentSettings.Seed);
        var index = IvfIndex.Build(data.Base, km, Metric.SquaredL2);
        var exact = new ExactSearch(data.Base, Metric.SquaredL2);
        var centroids = new ExactSearch(index.Centroids, Metric.SquaredL2);

        // Copy of the index layout: vectors list by list, original ids, list starts.
        int d = data.Base.Dimension, n = data.Base.Count;
        var vectors = new float[n * d];
        var ids = new int[n];
        var listStart = new int[nlist + 1];
        int pos = 0;
        for (int c = 0; c < nlist; c++)
        {
            listStart[c] = pos;
            foreach (int id in index.IdsInList(c)) { ids[pos] = id; data.Base[id].CopyTo(vectors.AsSpan(pos * d, d)); pos++; }
        }
        listStart[nlist] = pos;
        var storageOrder = Enumerable.Range(0, nlist).ToArray();

        Neighbor[] ScanLists(ReadOnlySpan<float> query, int[] order)
        {
            var best = new KBest(K);
            foreach (int list in order)
                for (int p = listStart[list]; p < listStart[list + 1]; p++)
                    best.Offer(new Neighbor(ids[p], ExactSearch.CheckedScore(Metric.SquaredL2, query, vectors.AsSpan(p * d, d), ids[p])));
            return best.Sorted();
        }
        Neighbor[] Flat(ReadOnlySpan<float> query)
        {
            var best = new KBest(K);
            for (int p = 0; p < n; p++)
                best.Offer(new Neighbor(ids[p], ExactSearch.CheckedScore(Metric.SquaredL2, query, vectors.AsSpan(p * d, d), ids[p])));
            return best.Sorted();
        }
        int[] CentroidOrder(ReadOnlySpan<float> query) => [.. centroids.Search(query, nlist).Select(x => x.Id)];

        var names = new[] { "exact", "index full scan", "copy, centroid order", "copy, storage order", "copy, one flat loop" };
        var searches = new Func<int, Neighbor[]>[]
        {
            q => exact.Search(data.Queries[q], K),
            q => index.Search(data.Queries[q], K, nlist),
            q => ScanLists(data.Queries[q], CentroidOrder(data.Queries[q])),
            q => ScanLists(data.Queries[q], storageOrder),
            q => Flat(data.Queries[q]),
        };

        for (int q = 0; q < Queries; q++)
        {
            var want = searches[0](q);
            for (int i = 1; i < searches.Length; i++)
                if (!searches[i](q).AsSpan().SequenceEqual(want))
                    throw new InvalidOperationException($"{names[i]} differs from exact at query {q}");
        }
        ChildRunner.Log($"scan order nlist {nlist}: all five return exact's answer on {Queries} queries");

        var runs = Timing.Interleaved(searches, Queries);
        double exactMs = Timing.Median(runs[0], x => x.Mean);
        for (int i = 0; i < searches.Length; i++)
        {
            double ms = Timing.Median(runs[i], x => x.Mean);
            ChildRunner.Log($"scan order nlist {nlist}: {names[i],-22} {ms:F3} ms (spread {Timing.Spread(runs[i]):P0})  {ms / exactMs:F2}x exact");
        }
        return 0;
    }
}
