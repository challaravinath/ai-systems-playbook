namespace VectorSearch;

/// <summary>
/// IVF (inverted file) index. Every vector goes into the list of its nearest k-means centroid. A query ranks
/// the centroids, scans only the nprobe nearest lists, and keeps the best k. Jegou et al. 2011: "To avoid
/// exhaustive search we combine an inverted file system [26] with the asymmetric distance computation".
///
/// It can miss: "The failure case appears when the cell of the nearest neighbor of a given query is not
/// selected" (FAISS wiki). Scanning every list (nprobe = nlist) gives exactly the brute-force result.
///
/// Storage: one array with the vectors reordered list by list, a start offset per list, and each vector's
/// original id. Same memory as the input, and each list is one contiguous block. Built with a counting sort.
/// Within a list, vectors keep their original id order.
///
/// Metric: lists are always chosen by squared L2 to the centroids, the same rule that filled them. Inside the
/// lists, vectors are scored with the index metric. Dot is allowed only for unit-length vectors (data and
/// query): for those, FAISS notes ||x - y||^2 = 2 - 2<x, y>, so L2 and dot rank alike. Dot on vectors that are
/// not unit length is left out on purpose.
///
/// Search only reads, so many threads can search at once.
/// </summary>
public sealed class IvfIndex
{
    /// <summary>How far |v|^2 may be from 1 for a vector to count as unit length. Ours: float normalization lands well inside it.</summary>
    public const float UnitTolerance = 1e-3f;

    readonly float[] vectors;   // reordered: list 0's vectors, then list 1's, ...
    readonly int[] ids;         // ids[p] = original id of the vector at position p
    readonly int[] listStart;   // list c holds positions listStart[c] .. listStart[c+1]-1
    readonly ExactSearch centroidSearch;

    public Metric Metric { get; }
    public int Dimension { get; }
    public int Count => ids.Length;
    public int ListCount => listStart.Length - 1;
    public VectorSet Centroids => centroidSearch.Vectors;

    IvfIndex(float[] vectors, int[] ids, int[] listStart, VectorSet centroids, Metric metric)
    {
        this.vectors = vectors;
        this.ids = ids;
        this.listStart = listStart;
        centroidSearch = new ExactSearch(centroids, Metric.SquaredL2);
        Metric = metric;
        Dimension = centroids.Dimension;
    }

    /// <summary>Puts every vector of <paramref name="data"/> into the list of its nearest centroid.</summary>
    public static IvfIndex Build(VectorSet data, KMeans quantizer, Metric metric)
    {
        ArgumentNullException.ThrowIfNull(data);
        ArgumentNullException.ThrowIfNull(quantizer);
        int d = data.Dimension, n = data.Count, lists = quantizer.Centroids.Count;
        if (quantizer.Centroids.Dimension != d)
            throw new ArgumentException($"Centroids have dimension {quantizer.Centroids.Dimension}; data has {d}.", nameof(quantizer));
        if (metric is not (Metric.SquaredL2 or Metric.Dot))
            throw new ArgumentOutOfRangeException(nameof(metric), metric, null);
        if (metric == Metric.Dot)
            for (int i = 0; i < n; i++) RequireUnit(data[i], $"Vector {i}", nameof(data));

        // Which list each vector goes to. Independent per vector, so in parallel.
        var listOf = new int[n];
        Parallel.For(0, n, i => listOf[i] = quantizer.Nearest(data[i]));

        // Counting sort: count per list, prefix sums give each list's start, then place in id order.
        var listStart = new int[lists + 1];
        foreach (int c in listOf) listStart[c + 1]++;
        for (int c = 0; c < lists; c++) listStart[c + 1] += listStart[c];

        var next = listStart[..lists];
        var ids = new int[n];
        var vectors = new float[n * d];
        for (int i = 0; i < n; i++)
        {
            int p = next[listOf[i]]++;
            ids[p] = i;
            data[i].CopyTo(vectors.AsSpan(p * d, d));
        }
        return new IvfIndex(vectors, ids, listStart, quantizer.Centroids, metric);
    }

    /// <summary>Number of vectors in list <paramref name="list"/>.</summary>
    public int ListSize(int list) => listStart[list + 1] - listStart[list];

    /// <summary>Original ids of the vectors in list <paramref name="list"/>, in id order.</summary>
    public ReadOnlySpan<int> IdsInList(int list) => ids.AsSpan(listStart[list], ListSize(list));

    /// <summary>The k nearest among the vectors in the <paramref name="nprobe"/> lists nearest the query.</summary>
    public Neighbor[] Search(ReadOnlySpan<float> query, int k, int nprobe) => Search(query, k, nprobe, out _);

    /// <summary>
    /// Same, and reports how many vectors were scored. Can return fewer than k if the scanned lists hold
    /// fewer than k vectors. nprobe above the number of lists is capped at the number of lists.
    /// </summary>
    public Neighbor[] Search(ReadOnlySpan<float> query, int k, int nprobe, out int scanned)
    {
        if (query.Length != Dimension)
            throw new ArgumentException($"Query has length {query.Length}; vectors have dimension {Dimension}.", nameof(query));
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), k, "Must be at least 1.");
        if (nprobe < 1) throw new ArgumentOutOfRangeException(nameof(nprobe), nprobe, "Must be at least 1.");
        VectorSet.RequireFinite(query, nameof(query));
        if (Metric == Metric.Dot) RequireUnit(query, "Query", nameof(query));

        // Step 1: the nprobe nearest centroids, by exact search over the centroids.
        var probes = centroidSearch.Search(query, Math.Min(nprobe, ListCount));

        // Step 2: scan only those lists, keep the best k.
        var best = new KBest(Math.Min(k, Count));
        scanned = Metric == Metric.SquaredL2
            ? ScanLists<SquaredL2Score>(query, probes, best)
            : ScanLists<NegativeDotScore>(query, probes, best);
        return best.Sorted();
    }

    /// <summary>
    /// Scans the probed lists; returns how many vectors were scored. Generic over the metric, so the JIT compiles
    /// one loop per metric with the distance call fixed, and no metric choice is left inside the loop.
    /// </summary>
    /// <remarks>
    /// Measured 2026-12-10 on the clustered set, nlist 2048, full scan, with dynamic PGO on (the default): the
    /// earlier loop, which read the Metric property and sliced the vector array on every vector, cost 1.95x exact
    /// search in one process, while an identical copy with the metric fixed cost 1.30x. With PGO off both cost
    /// about 1.25x, so the scan code was open to PGO choices. Written this way, three runs with PGO on gave
    /// 1.20x-1.25x and one with PGO off 1.19x: the same code either way. Same results (tests and the check agree).
    /// See experiments ScanOrderCheck.
    /// </remarks>
    int ScanLists<TScore>(ReadOnlySpan<float> query, Neighbor[] probes, KBest best) where TScore : struct, IScore
    {
        int d = Dimension, scanned = 0;
        ReadOnlySpan<float> all = vectors;
        ReadOnlySpan<int> allIds = ids;
        foreach (var probe in probes)
        {
            int start = listStart[probe.Id], size = listStart[probe.Id + 1] - start;
            ScanRows<TScore>(query, all.Slice(start * d, size * d), allIds.Slice(start, size), best);
            scanned += size;
        }
        return scanned;
    }

    /// <summary>Scores each row (one list, contiguous) against the query and offers it to the heap.</summary>
    static void ScanRows<TScore>(ReadOnlySpan<float> query, ReadOnlySpan<float> rows, ReadOnlySpan<int> rowIds, KBest best)
        where TScore : struct, IScore
    {
        int d = query.Length;
        for (int i = 0; i < rowIds.Length; i++)
        {
            float score = TScore.Score(query, rows.Slice(i * d, d));
            if (float.IsNaN(score)) ExactSearch.ThrowNaN(rowIds[i]);
            best.Offer(new Neighbor(rowIds[i], score));
        }
    }

    interface IScore { static abstract float Score(ReadOnlySpan<float> query, ReadOnlySpan<float> vector); }

    readonly struct SquaredL2Score : IScore
    {
        public static float Score(ReadOnlySpan<float> query, ReadOnlySpan<float> vector) => Distance.SquaredL2(query, vector);
    }

    readonly struct NegativeDotScore : IScore
    {
        public static float Score(ReadOnlySpan<float> query, ReadOnlySpan<float> vector) => -Distance.Dot(query, vector);
    }

    /// <summary>A view with a fixed nprobe, so the index fits <see cref="IVectorIndex"/>.</summary>
    public IVectorIndex WithProbes(int nprobe)
    {
        if (nprobe < 1) throw new ArgumentOutOfRangeException(nameof(nprobe), nprobe, "Must be at least 1.");
        return new Probed(this, nprobe);
    }

    sealed class Probed(IvfIndex index, int nprobe) : IVectorIndex
    {
        public int Dimension => index.Dimension;
        public Neighbor[] Search(ReadOnlySpan<float> query, int k) => index.Search(query, k, nprobe);
    }

    static void RequireUnit(ReadOnlySpan<float> v, string what, string paramName)
    {
        float norm2 = Distance.Dot(v, v);
        if (MathF.Abs(norm2 - 1f) > UnitTolerance)
            throw new ArgumentException($"{what} has squared length {norm2}; Dot in IVF needs unit-length vectors (normalize first).", paramName);
    }
}
