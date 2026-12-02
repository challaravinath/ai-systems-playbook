namespace VectorSearch;

/// <summary>One search result. <see cref="Score"/> is lower when nearer (for Dot it is the negative dot product).</summary>
public readonly record struct Neighbor(int Id, float Score);

/// <summary>
/// Exact k-nearest-neighbour search by brute force: score the query against every vector and keep the best k.
/// O(n*d) to score, O(n log k) to keep the best k. It is always right, so it is the oracle the IVF index is
/// checked against. FAISS says the same of its flat index: "It provides the baseline for results for the other indexes."
///
/// Order: a lower score is nearer; on equal scores the lower id wins. That is a total order, so the result is
/// one exact list and a test can compare it item by item. The tie rule is ours (the same one as in Top-k).
///
/// Search only reads, and each call has its own heap, so many threads can search at once.
/// </summary>
public sealed class ExactSearch(VectorSet vectors, Metric metric)
{
    public VectorSet Vectors { get; } = vectors ?? throw new ArgumentNullException(nameof(vectors));
    public Metric Metric { get; } = metric;

    /// <summary>The k nearest vectors, nearest first. If k is more than the number of vectors, all of them.</summary>
    public Neighbor[] Search(ReadOnlySpan<float> query, int k)
    {
        if (query.Length != Vectors.Dimension)
            throw new ArgumentException($"Query has length {query.Length}; vectors have dimension {Vectors.Dimension}.", nameof(query));
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), k, "Must be at least 1.");
        VectorSet.RequireFinite(query, nameof(query));

        k = Math.Min(k, Vectors.Count);
        // Max-heap by order: the root is the worst of the k kept so far, so a new vector only has to beat the root.
        var heap = new Neighbor[k];
        int count = 0;
        for (int id = 0; id < Vectors.Count; id++)
        {
            float score = Distance.Score(Metric, query, Vectors[id]);
            // Finite inputs can still overflow: a huge dot product gives +inf plus -inf = NaN.
            if (float.IsNaN(score)) throw new OverflowException($"Score for vector {id} is NaN (float overflow).");
            var candidate = new Neighbor(id, score);
            if (count < k)
            {
                heap[count] = candidate;
                SiftUp(heap, count++);
            }
            else if (Nearer(candidate, heap[0]))
            {
                heap[0] = candidate;
                SiftDown(heap, 0, k);
            }
        }
        Array.Sort(heap, NearestFirst);
        return heap;
    }

    /// <summary>True when a ranks before b.</summary>
    internal static bool Nearer(Neighbor a, Neighbor b) =>
        a.Score < b.Score || (a.Score == b.Score && a.Id < b.Id);

    /// <summary>Comparison for sorting nearest first.</summary>
    internal static int NearestFirst(Neighbor a, Neighbor b) =>
        Nearer(a, b) ? -1 : Nearer(b, a) ? 1 : 0;

    // In this heap a parent is never nearer than its children.
    static void SiftUp(Neighbor[] heap, int i)
    {
        while (i > 0)
        {
            int parent = (i - 1) / 2;
            if (!Nearer(heap[parent], heap[i])) break;
            (heap[parent], heap[i]) = (heap[i], heap[parent]);
            i = parent;
        }
    }

    static void SiftDown(Neighbor[] heap, int i, int count)
    {
        while (true)
        {
            int left = 2 * i + 1;
            if (left >= count) break;
            int right = left + 1;
            int worse = right < count && Nearer(heap[left], heap[right]) ? right : left;
            if (!Nearer(heap[i], heap[worse])) break;
            (heap[i], heap[worse]) = (heap[worse], heap[i]);
            i = worse;
        }
    }
}
