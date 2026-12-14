namespace VectorSearch;

/// <summary>
/// SEARCH-LAYER from the paper (Malkov and Yashunin, arXiv 1603.09320, Alg. 2): a best-first search on one
/// layer of the graph that keeps the ef nearest nodes found so far.
///
///   v = ep  // set of visited elements
///   C = ep  // set of candidates
///   W = ep  // dynamic list of found nearest neighbors
///   while |C| > 0: take the nearest c from C; if c is farther than the farthest in W, stop;
///     else for each neighbour e of c not yet visited: mark it; if e is nearer than the farthest in W
///     or |W| &lt; ef, add e to C and W, and if |W| &gt; ef drop the farthest from W.
///
/// C is a min-heap and W a max-heap: "the list is emulated via two priority queues". The stop rule is what
/// keeps the search short: once the nearest unexplored candidate is farther than the worst result kept,
/// nothing reachable through it can improve the list.
///
/// Order: lower score first, lower id on a tie (ours, as in Part A). The paper compares distances only; the
/// id tie-break makes every run give one exact answer.
///
/// Visited set (ours): one int per node holding the number of the search that last saw it. Starting a new
/// search just adds 1 to that number, so the set never has to be cleared.
///
/// One LayerSearch holds the scratch space for one search at a time: use one per thread.
/// </summary>
public sealed class LayerSearch
{
    static readonly Comparer<Neighbor> NearestFirst = Comparer<Neighbor>.Create(KBest.NearestFirst);
    static readonly Comparer<Neighbor> FarthestFirst = Comparer<Neighbor>.Create((a, b) => KBest.NearestFirst(b, a));

    readonly int[] visitedIn;
    int searchNumber;
    readonly PriorityQueue<Neighbor, Neighbor> candidates = new(NearestFirst);
    readonly PriorityQueue<Neighbor, Neighbor> found = new(FarthestFirst);

    /// <summary>Distances computed by the last search (the entry points' scores come in already computed).</summary>
    public int LastDistanceCount { get; private set; }

    /// <param name="capacity">The most nodes any graph searched with it will hold.</param>
    public LayerSearch(int capacity)
    {
        if (capacity < 0) throw new ArgumentOutOfRangeException(nameof(capacity), capacity, "Must not be negative.");
        visitedIn = new int[capacity];
    }

    /// <summary>
    /// Up to <paramref name="ef"/> nodes of <paramref name="layer"/> nearest to <paramref name="query"/>,
    /// nearest first. <paramref name="entryPoints"/> are where the search starts, each with its score
    /// already computed.
    /// </summary>
    public Neighbor[] Search(HnswGraph graph, VectorSet vectors, Metric metric, ReadOnlySpan<float> query,
                             ReadOnlySpan<Neighbor> entryPoints, int ef, int layer)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentNullException.ThrowIfNull(vectors);
        if (ef < 1) throw new ArgumentOutOfRangeException(nameof(ef), ef, "Must be at least 1.");
        if (entryPoints.IsEmpty) throw new ArgumentException("At least one entry point is needed.", nameof(entryPoints));
        if (graph.Capacity > visitedIn.Length)
            throw new ArgumentException($"Graph capacity {graph.Capacity} is above this search's {visitedIn.Length}.", nameof(graph));
        if (vectors.Count < graph.Count)
            throw new ArgumentException($"The graph has {graph.Count} nodes but there are {vectors.Count} vectors.", nameof(vectors));
        if (query.Length != vectors.Dimension)
            throw new ArgumentException($"Query has dimension {query.Length}; vectors have {vectors.Dimension}.", nameof(query));
        VectorSet.RequireFinite(query, nameof(query));

        StartNewVisitedSet();
        candidates.Clear();
        found.Clear();
        int distances = 0;

        foreach (var ep in entryPoints)
        {
            if (graph.Level(ep.Id) < layer)
                throw new ArgumentException($"Entry point {ep.Id} is not on layer {layer}.", nameof(entryPoints));
            if (visitedIn[ep.Id] == searchNumber) continue;     // the same entry point given twice
            visitedIn[ep.Id] = searchNumber;
            candidates.Enqueue(ep, ep);
            found.Enqueue(ep, ep);
            if (found.Count > ef) found.Dequeue();
        }

        while (candidates.Count > 0)
        {
            var c = candidates.Dequeue();
            var farthest = found.Peek();
            if (KBest.Nearer(farthest, c)) break;               // all elements in W are evaluated

            foreach (int e in graph.Neighbors(c.Id, layer))
            {
                if (visitedIn[e] == searchNumber) continue;
                visitedIn[e] = searchNumber;
                var next = new Neighbor(e, ExactSearch.CheckedScore(metric, query, vectors[e], e));
                distances++;
                if (found.Count < ef || KBest.Nearer(next, found.Peek()))
                {
                    candidates.Enqueue(next, next);
                    found.Enqueue(next, next);
                    if (found.Count > ef) found.Dequeue();
                }
            }
        }

        LastDistanceCount = distances;
        var result = new Neighbor[found.Count];
        for (int i = result.Length - 1; i >= 0; i--) result[i] = found.Dequeue();   // farthest comes out first
        return result;
    }

    void StartNewVisitedSet()
    {
        if (searchNumber == int.MaxValue)
        {
            Array.Clear(visitedIn);
            searchNumber = 0;
        }
        searchNumber++;
    }
}
