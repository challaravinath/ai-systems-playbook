namespace VectorSearch.Tests.Hnsw;

/// <summary>Three kinds of made-up data, so no result rests on one input: uniform, clustered, and many exact ties.</summary>
internal static class TestData
{
    /// <summary>Every value uniform in [-1, 1).</summary>
    public static VectorSet Uniform(int n, int d, int seed)
    {
        var r = new Random(seed);
        var a = new float[n * d];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(r.NextDouble() * 2 - 1);
        return new VectorSet(a, d);
    }

    /// <summary>
    /// Points around <paramref name="clusters"/> centres drawn in [-10, 10)^d, with a normal spread of
    /// <paramref name="spread"/>. The first <paramref name="n"/> are the data, the next <paramref name="queries"/>
    /// the queries: same centres, but none of them is a data point.
    /// </summary>
    public static (VectorSet Data, VectorSet Queries) Clustered(int n, int queries, int d, int clusters, double spread, int seed)
    {
        var r = new Random(seed);
        var centres = new double[clusters * d];
        for (int i = 0; i < centres.Length; i++) centres[i] = r.NextDouble() * 20 - 10;
        var data = new float[n * d];
        var q = new float[queries * d];
        for (int i = 0; i < n + queries; i++)
        {
            var target = i < n ? data.AsSpan(i * d, d) : q.AsSpan((i - n) * d, d);
            int c = r.Next(clusters);
            for (int j = 0; j < d; j++)
            {
                // Box-Muller: a standard normal from two uniforms.
                double normal = Math.Sqrt(-2 * Math.Log(1 - r.NextDouble())) * Math.Cos(2 * Math.PI * r.NextDouble());
                target[j] = (float)(centres[c * d + j] + spread * normal);
            }
        }
        return (new VectorSet(data, d), new VectorSet(q, d));
    }

    /// <summary>Whole numbers 0..3 only: many points share a distance to the query, and some are equal.</summary>
    public static VectorSet Ties(int n, int d, int seed)
    {
        var r = new Random(seed);
        var a = new float[n * d];
        for (int i = 0; i < a.Length; i++) a[i] = r.Next(4);
        return new VectorSet(a, d);
    }

    /// <summary>The same vectors scaled to length 1.</summary>
    public static VectorSet UnitLength(VectorSet v)
    {
        int d = v.Dimension;
        var a = new float[v.Count * d];
        for (int i = 0; i < v.Count; i++)
        {
            var x = v[i];
            double norm = Math.Sqrt(Distance.DotScalar(x, x));
            for (int j = 0; j < d; j++) a[i * d + j] = (float)(x[j] / norm);
        }
        return new VectorSet(a, d);
    }

    /// <summary>
    /// Id-based recall@k against exact search, and the average distances per query. Every result list is also
    /// checked on its own: no NaN, each score is exactly the distance to that id, ids are distinct, and the list
    /// is nearest first with the lower id first on a tie (checked here, not with the comparator under test).
    /// </summary>
    public static (double Recall, double Distances) Measure(HnswIndex index, VectorSet data, VectorSet queries, int k, int ef)
    {
        var exact = new ExactSearch(data, index.Metric);
        long hits = 0, distances = 0;
        for (int i = 0; i < queries.Count; i++)
        {
            var truth = exact.Search(queries[i], k).Select(x => x.Id).ToHashSet();
            var found = index.Search(queries[i], k, ef, out int count);
            distances += count;
            CheckList(found, data, queries[i], index.Metric);
            hits += found.Count(x => truth.Contains(x.Id));
        }
        return ((double)hits / (queries.Count * k), (double)distances / queries.Count);
    }

    /// <summary>Fails unless the list is a valid answer: real scores, distinct ids, nearest first, lower id on a tie.</summary>
    public static void CheckList(Neighbor[] found, VectorSet data, ReadOnlySpan<float> query, Metric metric)
    {
        var ids = new HashSet<int>();
        for (int j = 0; j < found.Length; j++)
        {
            var (id, score) = found[j];
            Assert.False(float.IsNaN(score), $"NaN score at {j}");
            Assert.Equal(Distance.Score(metric, query, data[id]), score);
            Assert.True(ids.Add(id), $"id {id} twice");
            if (j > 0)
            {
                var (prevId, prevScore) = found[j - 1];
                Assert.True(prevScore < score || (prevScore == score && prevId < id),
                    $"out of order at {j}: ({prevId}, {prevScore}) before ({id}, {score})");
            }
        }
    }

    /// <summary>How many nodes can be reached from the entry point using layer-0 links only.</summary>
    public static int ReachableOnLayer0(HnswGraph g)
    {
        if (g.Count == 0) return 0;
        var seen = new bool[g.Count];
        var stack = new Stack<int>();
        stack.Push(g.EntryPoint);
        seen[g.EntryPoint] = true;
        int count = 1;
        while (stack.Count > 0)
            foreach (int next in g.Neighbors(stack.Pop(), 0))
                if (!seen[next]) { seen[next] = true; count++; stack.Push(next); }
        return count;
    }
}
