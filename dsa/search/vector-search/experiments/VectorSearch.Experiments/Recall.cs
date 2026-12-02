namespace VectorSearch.Experiments;

/// <summary>
/// Recall@k by ids: of the true k nearest, how many did the search return in its first k, divided by k.
/// This is the id-based form big-ann-benchmarks uses ("len(set(true_ids) &amp; set(run_ids))"). Other
/// definitions exist (ann-benchmarks counts results within the true k-th distance), so we name ours.
/// Ties at the k-th place are not given credit: a result with the same distance as the true k-th but a
/// different id counts as a miss.
/// </summary>
public static class Recall
{
    public static double AtK(ReadOnlySpan<Neighbor> found, ReadOnlySpan<int> truth, int k)
    {
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), k, "Must be at least 1.");
        if (truth.Length < k) throw new ArgumentException($"Ground truth has {truth.Length} ids; need at least {k}.", nameof(truth));
        var wanted = new HashSet<int>(truth[..k].ToArray());
        int hits = 0;
        for (int i = 0; i < Math.Min(k, found.Length); i++)
            if (wanted.Contains(found[i].Id)) hits++;
        return hits / (double)k;
    }
}
