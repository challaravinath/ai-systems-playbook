namespace VectorSearch;

/// <summary>
/// Anything that answers "the k nearest vectors to this query". Exact search and the IVF index both
/// implement it, so the experiments can run any index against the exact one in the same way.
/// </summary>
public interface IVectorIndex
{
    /// <summary>Length of every vector the index holds.</summary>
    int Dimension { get; }

    /// <summary>Up to k nearest vectors, nearest first (lower score; lower id on a tie).</summary>
    Neighbor[] Search(ReadOnlySpan<float> query, int k);
}
