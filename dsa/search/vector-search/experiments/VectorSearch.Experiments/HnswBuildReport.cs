using System.Diagnostics;

namespace VectorSearch.Experiments;

/// <summary>
/// Builds an HNSW index and measures what the build cost: time, memory and the graph's shape.
///
/// Memory: managed heap after full collections, before and after the build. The difference is the graph,
/// the level table and ONE thread's search scratch (a visited array of n ints). Every other thread that
/// searches the index adds its own scratch of the same size, so a search with T threads costs
/// (T - 1) x scratch more than reported here. Peak working set is the whole process (runtime, base vectors,
/// graph) at its highest so far.
/// </summary>
public sealed record HnswBuildReport(
    HnswIndex Index, double Seconds, long HeapAddedBytes, long Layer0Bytes, long ScratchBytesPerThread,
    long BaseBytes, long PeakWorkingSetBytes, double Layer0LinksPerNode)
{
    const double Mb = 1024 * 1024;

    public double HeapAddedMb => HeapAddedBytes / Mb;

    public static HnswBuildReport Measure(VectorSet data, int m, int efConstruction, int seed)
    {
        long heapBefore = GC.GetTotalMemory(forceFullCollection: true);
        // Pinned like the searches: unpinned, the same build took 5.5 min in one run and 29 min in another.
        HnswIndex index = null!;
        var sw = Stopwatch.StartNew();
        CpuPin.RunPinned(() => index = HnswIndex.Build(data, Metric.SquaredL2, m, efConstruction, seed));
        double seconds = sw.Elapsed.TotalSeconds;
        long heapAfter = GC.GetTotalMemory(forceFullCollection: true);

        var g = index.Graph;
        long links = 0;
        for (int i = 0; i < g.Count; i++) links += g.Neighbors(i, 0).Length;
        return new HnswBuildReport(
            index, seconds,
            HeapAddedBytes: heapAfter - heapBefore,
            Layer0Bytes: (long)data.Count * (1 + 2 * m) * sizeof(int),
            ScratchBytesPerThread: (long)data.Count * sizeof(int),
            BaseBytes: (long)data.Count * data.Dimension * sizeof(float),
            PeakWorkingSetBytes: Process.GetCurrentProcess().PeakWorkingSet64,
            Layer0LinksPerNode: g.Count == 0 ? 0 : (double)links / g.Count);
    }

    public string Describe() =>
        $"Build: {Seconds:F1} s ({Seconds / 60:F1} min). Index memory (managed heap added by the build): {HeapAddedMb:F1} MB, " +
        $"of which layer-0 array {Layer0Bytes / Mb:F1} MB (computed) and one search thread's visited array {ScratchBytesPerThread / Mb:F1} MB; " +
        $"each further searching thread adds {ScratchBytesPerThread / Mb:F1} MB. Base vectors {BaseBytes / Mb:F1} MB. " +
        $"Process peak working set {PeakWorkingSetBytes / Mb:F0} MB. Top layer {Index.Graph.MaxLevel}; " +
        $"layer-0 links per node {Layer0LinksPerNode:F2} (limit {2 * Index.M}).";
}
