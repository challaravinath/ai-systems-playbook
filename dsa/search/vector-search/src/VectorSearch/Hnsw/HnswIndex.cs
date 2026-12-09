namespace VectorSearch;

/// <summary>
/// HNSW index (Malkov and Yashunin, arXiv 1603.09320). Vectors are inserted one by one (Alg. 1, INSERT);
/// a query goes down the layers greedily and then searches layer 0 with ef candidates (Alg. 5, K-NN-SEARCH).
///
/// Build settings from the paper: Mmax = M on layers above 0, Mmax0 = 2M on layer 0 ("2M is a good choice
/// for Mmax0"), mL = 1/ln(M). A larger efConstruction gives a better graph and a slower build. The neighbours
/// of a new node are its M nearest among the efConstruction found (Alg. 3, the simple selection). When an
/// existing node goes over its limit, its list is cut back to its own nearest the same way.
///
/// Search setting: ef, the size of the candidate list on layer 0. Larger ef: higher recall, more work.
/// The paper uses ef ≥ K, so a search with k above ef uses k.
///
/// Built single-threaded, in id order, with a seed: the same data and settings give the same graph (ours).
/// No updates or deletes: the paper lists "add support for element updates and removal" as future work.
/// Search only reads, and each thread gets its own scratch space, so many threads can search at once.
///
/// Dot works with the same code. The paper's tests use L2, and cosine "which is equivalent to L2 after vector
/// normalization"; we test dot on unit-length vectors only.
/// </summary>
public sealed class HnswIndex : IVectorIndex
{
    readonly VectorSet vectors;
    readonly HnswGraph graph;
    readonly ThreadLocal<LayerSearch> scratch;

    public Metric Metric { get; }
    public int Dimension => vectors.Dimension;
    public int Count => graph.Count;
    public int M => graph.MaxLinks;
    public int EfConstruction { get; }

    /// <summary>The ef used by <see cref="Search(ReadOnlySpan{float}, int)"/>. Default 64 (ours, a starting point; the sweep picks real values).</summary>
    public int EfSearch { get; set; } = 64;

    internal HnswGraph Graph => graph;

    HnswIndex(VectorSet vectors, Metric metric, int m, int efConstruction)
    {
        this.vectors = vectors;
        Metric = metric;
        EfConstruction = efConstruction;
        graph = new HnswGraph(vectors.Count, m);
        scratch = new ThreadLocal<LayerSearch>(() => new LayerSearch(vectors.Count));
    }

    /// <summary>Inserts every vector of <paramref name="data"/>, in id order. The index keeps the set; it does not copy it.</summary>
    public static HnswIndex Build(VectorSet data, Metric metric, int m, int efConstruction, int seed)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (metric is not (Metric.SquaredL2 or Metric.Dot)) throw new ArgumentOutOfRangeException(nameof(metric), metric, null);
        if (m < 2) throw new ArgumentOutOfRangeException(nameof(m), m, "Must be at least 2.");
        if (efConstruction < 1) throw new ArgumentOutOfRangeException(nameof(efConstruction), efConstruction, "Must be at least 1.");

        var index = new HnswIndex(data, metric, m, efConstruction);
        var levels = new LevelGenerator(m, seed);
        for (int id = 0; id < data.Count; id++) index.Insert(id, levels.Next());
        return index;
    }

    /// <summary>Alg. 1. The new node's id is <paramref name="id"/>, which must be the next free id.</summary>
    void Insert(int id, int level)
    {
        // Read the entry point before adding: a new top node becomes the entry point only after its insert.
        int entry = graph.EntryPoint, top = graph.MaxLevel;
        graph.AddNode(level);
        if (entry < 0) return;                                  // first node: nothing to link to

        var q = vectors[id];
        var search = scratch.Value!;
        Neighbor[] nearest = [new Neighbor(entry, Score(q, entry))];

        for (int layer = top; layer > level; layer--)           // greedy, ef = 1
            nearest = search.Search(graph, vectors, Metric, q, nearest, ef: 1, layer);

        for (int layer = Math.Min(top, level); layer >= 0; layer--)
        {
            nearest = search.Search(graph, vectors, Metric, q, nearest, EfConstruction, layer);
            var chosen = SelectNearest(nearest, M);              // Alg. 3: "return M nearest elements from C to q"
            graph.SetNeighbors(id, layer, chosen);
            foreach (int e in chosen) AddLink(e, id, layer);
        }
    }

    /// <summary>Adds from -> to. If that puts from over its limit, keeps from's nearest neighbours only.</summary>
    void AddLink(int from, int to, int layer)
    {
        var current = graph.Neighbors(from, layer);
        int limit = layer == 0 ? graph.MaxLinks0 : graph.MaxLinks;
        if (current.Length < limit)
        {
            Span<int> grown = stackalloc int[current.Length + 1];
            current.CopyTo(grown);
            grown[^1] = to;
            graph.SetNeighbors(from, layer, grown);
            return;
        }
        var self = vectors[from];
        var all = new Neighbor[current.Length + 1];
        for (int i = 0; i < current.Length; i++) all[i] = new Neighbor(current[i], Score(self, current[i]));
        all[^1] = new Neighbor(to, Score(self, to));
        Array.Sort(all, KBest.NearestFirst);
        graph.SetNeighbors(from, layer, SelectNearest(all, limit));
    }

    /// <summary>The first <paramref name="count"/> ids of a list sorted nearest first.</summary>
    static int[] SelectNearest(Neighbor[] sorted, int count)
    {
        var ids = new int[Math.Min(count, sorted.Length)];
        for (int i = 0; i < ids.Length; i++) ids[i] = sorted[i].Id;
        return ids;
    }

    float Score(ReadOnlySpan<float> a, int id) => Distance.Score(Metric, a, vectors[id]);

    /// <summary>Up to k nearest vectors, nearest first, searching layer 0 with ef = max(EfSearch, k).</summary>
    public Neighbor[] Search(ReadOnlySpan<float> query, int k) => Search(query, k, EfSearch, out _);

    /// <summary>
    /// Alg. 5. Up to k nearest, nearest first. <paramref name="distances"/> counts every distance computed,
    /// the entry point's included.
    /// </summary>
    public Neighbor[] Search(ReadOnlySpan<float> query, int k, int ef, out int distances)
    {
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), k, "Must be at least 1.");
        if (ef < 1) throw new ArgumentOutOfRangeException(nameof(ef), ef, "Must be at least 1.");
        if (query.Length != Dimension)
            throw new ArgumentException($"Query has dimension {query.Length}; the index has {Dimension}.", nameof(query));
        VectorSet.RequireFinite(query, nameof(query));
        distances = 0;
        if (graph.Count == 0) return [];

        var start = DescendToLayer0(query, out distances);
        var search = scratch.Value!;
        var nearest = search.Search(graph, vectors, Metric, query, [start], Math.Max(ef, k), layer: 0);
        distances += search.LastDistanceCount;
        return nearest.Length <= k ? nearest : nearest[..k];
    }

    /// <summary>
    /// The first part of Alg. 5: from the entry point on the top layer, a greedy walk (ef = 1) on each layer
    /// down to layer 1. Returns where the layer-0 search starts, and the distances it took (the entry point's
    /// included). Graph must not be empty.
    /// </summary>
    internal Neighbor DescendToLayer0(ReadOnlySpan<float> query, out int distances)
    {
        var search = scratch.Value!;
        Neighbor[] nearest = [new Neighbor(graph.EntryPoint, Score(query, graph.EntryPoint))];
        distances = 1;
        for (int layer = graph.MaxLevel; layer > 0; layer--)
        {
            nearest = search.Search(graph, vectors, Metric, query, nearest, ef: 1, layer);
            distances += search.LastDistanceCount;
        }
        return nearest[0];
    }
}
