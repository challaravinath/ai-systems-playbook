namespace VectorSearch;

/// <summary>How two vectors are compared. Every search ranks by a score where lower means nearer.</summary>
public enum Metric
{
    /// <summary>
    /// Squared Euclidean distance, sum of (a[i] - b[i])^2. The square root is skipped because it does not
    /// change the order. FAISS does the same: "Faiss reports squared Euclidean (L2) distance, avoiding the square root."
    /// </summary>
    SquaredL2,

    /// <summary>
    /// Inner product. A larger dot product is nearer, so the score is the negative dot product, which keeps
    /// "lower is nearer" for both metrics. pgvector does the same: "&lt;#&gt; returns the negative inner product".
    /// On vectors normalized to length 1 this ranks exactly like cosine similarity.
    /// </summary>
    Dot,
}
