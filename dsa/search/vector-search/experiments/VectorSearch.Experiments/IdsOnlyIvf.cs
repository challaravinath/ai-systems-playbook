namespace VectorSearch.Experiments;

/// <summary>
/// Storage option B, kept here only to measure it against the real index (decision P4-6).
/// The lists hold ids only and point back into the original VectorSet, so nothing is copied,
/// but a scan jumps around memory instead of reading one block. Same lists, same order, same
/// heap as <see cref="IvfIndex"/>, so it must return exactly the same results; a test checks that.
/// Squared L2 only, which is all the SIFT experiments use.
/// </summary>
public sealed class IdsOnlyIvf
{
    readonly VectorSet data;
    readonly int[] ids;
    readonly int[] listStart;
    readonly ExactSearch centroidSearch;

    public int ListCount => listStart.Length - 1;

    IdsOnlyIvf(VectorSet data, int[] ids, int[] listStart, VectorSet centroids)
    {
        this.data = data;
        this.ids = ids;
        this.listStart = listStart;
        centroidSearch = new ExactSearch(centroids, Metric.SquaredL2);
    }

    public static IdsOnlyIvf Build(VectorSet data, KMeans quantizer)
    {
        int n = data.Count, lists = quantizer.Centroids.Count;
        var listOf = new int[n];
        Parallel.For(0, n, i => listOf[i] = quantizer.Nearest(data[i]));
        var listStart = new int[lists + 1];
        foreach (int c in listOf) listStart[c + 1]++;
        for (int c = 0; c < lists; c++) listStart[c + 1] += listStart[c];
        var next = listStart[..lists];
        var ids = new int[n];
        for (int i = 0; i < n; i++) ids[next[listOf[i]]++] = i;
        return new IdsOnlyIvf(data, ids, listStart, quantizer.Centroids);
    }

    public Neighbor[] Search(ReadOnlySpan<float> query, int k, int nprobe)
    {
        var probes = centroidSearch.Search(query, Math.Min(nprobe, ListCount));
        var best = new KBest(Math.Min(k, data.Count));
        foreach (var probe in probes)
            for (int p = listStart[probe.Id]; p < listStart[probe.Id + 1]; p++)
                best.Offer(new Neighbor(ids[p], ExactSearch.CheckedScore(Metric.SquaredL2, query, data[ids[p]], ids[p])));
        return best.Sorted();
    }
}
