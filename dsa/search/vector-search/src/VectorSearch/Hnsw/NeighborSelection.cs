namespace VectorSearch;

/// <summary>How a node picks its links from the candidates an insert found (Malkov and Yashunin, Section 4).</summary>
public enum NeighborSelection
{
    /// <summary>Alg. 3: "simple connection to the closest elements".</summary>
    Simple,

    /// <summary>
    /// Alg. 4: "the heuristic that accounts for the distances between the candidate elements to create
    /// connections in diverse directions". The paper: it "significantly increases performance at high recall
    /// and in case of highly clustered data".
    /// </summary>
    Heuristic,
}
