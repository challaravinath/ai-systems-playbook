using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
namespace VectorSearch;

/// <summary>One search result. <see cref="Score"/> is lower when nearer (for Dot it is the negative dot product).</summary>
public readonly record struct Neighbor(int Id, float Score);

/// <summary>
/// Exact k-nearest-neighbour search by brute force: score the query against every vector and keep the best k.
/// O(n*d) to score, O(n log k) to keep the best k. It is always right, so it is the oracle the IVF and HNSW
/// indexes are checked against. FAISS says the same of its flat index: "It provides the baseline for results for the other indexes."
///
/// Order: a lower score is nearer; on equal scores the lower id wins. That is a total order, so the result is
/// one exact list and a test can compare it item by item. The tie rule is ours (the same one as in Top-k).
///
/// Search only reads, and each call has its own heap, so many threads can search at once.
/// </summary>
public sealed class ExactSearch(VectorSet vectors, Metric metric) : IVectorIndex
{
    public VectorSet Vectors { get; } = vectors ?? throw new ArgumentNullException(nameof(vectors));
    public Metric Metric { get; } = metric;
    public int Dimension => Vectors.Dimension;

    /// <summary>The k nearest vectors, nearest first. If k is more than the number of vectors, all of them.</summary>
    public Neighbor[] Search(ReadOnlySpan<float> query, int k)
    {
        if (query.Length != Vectors.Dimension)
            throw new ArgumentException($"Query has length {query.Length}; vectors have dimension {Vectors.Dimension}.", nameof(query));
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), k, "Must be at least 1.");
        VectorSet.RequireFinite(query, nameof(query));

        var best = new KBest(Math.Min(k, Vectors.Count));
        for (int id = 0; id < Vectors.Count; id++)
            best.Offer(new Neighbor(id, CheckedScore(Metric, query, Vectors[id], id)));
        return best.Sorted();
    }

    /// <summary>True when a ranks before b.</summary>
    internal static bool Nearer(Neighbor a, Neighbor b) => KBest.Nearer(a, b);

    /// <summary>Comparison for sorting nearest first.</summary>
    internal static int NearestFirst(Neighbor a, Neighbor b) => KBest.NearestFirst(a, b);

    /// <summary>The score, or an error if float overflow made it NaN (a huge dot product gives +inf plus -inf).</summary>
    internal static float CheckedScore(Metric metric, ReadOnlySpan<float> query, ReadOnlySpan<float> vector, int id)
    {
        float score = Distance.Score(metric, query, vector);
        if (float.IsNaN(score)) ThrowNaN(id);
        return score;
    }

    /// <summary>Kept out of line so the per-distance check stays small when inlined (see Distance.ThrowDifferentLengths).</summary>
    [DoesNotReturn, MethodImpl(MethodImplOptions.NoInlining)]
    internal static void ThrowNaN(int id) => throw new OverflowException($"Score for vector {id} is NaN (float overflow).");
}
