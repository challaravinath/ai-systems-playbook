using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Columns;
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Jobs;
using VectorSearch;
using VectorSearch.Experiments;

namespace VectorSearch.Benchmarks;

/// <summary>
/// A second, independent timing of a few key settings with BenchmarkDotNet, to cross-check the experiment
/// program's Stopwatch numbers. SIFT1M, squared L2, k = 10. One operation = searching the
/// same 20 queries one after another; BenchmarkDotNet divides by 20, so the numbers are per question.
///
/// Settings (from the full sweep): exact search; IVF nlist 1024 nprobe 32 (recall 0.978);
/// IVF nlist 2048 nprobe 64 (recall 0.987); the ids-only layout at nlist 2048 nprobe 64 (to compare the two storage layouts);
/// and HNSW M 16, efConstruction 100 at efSearch 64 and 128 (recall 0.952 and 0.982, the settings the
/// IVF vs HNSW comparison picked on SIFT1M). Each HNSW setting builds its graph in setup, about 4 minutes.
/// The data folder comes from the SIFT_DIR environment variable. The run is pinned to one fastest-class core.
/// </summary>
[Config(typeof(PinnedConfig))]
[MemoryDiagnoser]
public class SearchBenchmarks
{
    const int K = 10, QueriesPerOp = 20;

    [Params("exact", "ivf-1024-32", "ivf-2048-64", "ids-only-2048-64", "hnsw-16-100-64", "hnsw-16-100-128")]
    public string Setting { get; set; } = "";

    Func<int, Neighbor[]> search = null!;
    VectorSet queries = null!;

    [GlobalSetup]
    public void Setup()
    {
        string dir = Environment.GetEnvironmentVariable("SIFT_DIR")
            ?? throw new InvalidOperationException("Set SIFT_DIR to the folder with sift_base.fvecs etc.");
        var baseSet = Texmex.ReadFvecs(Path.Combine(dir, "sift_base.fvecs"));
        queries = Texmex.ReadFvecs(Path.Combine(dir, "sift_query.fvecs"), QueriesPerOp);
        if (Setting == "exact")
        {
            var exact = new ExactSearch(baseSet, Metric.SquaredL2);
            search = q => exact.Search(queries[q], K);
            return;
        }
        var parts = Setting.Split('-');
        if (Setting.StartsWith("hnsw"))
        {
            int m = int.Parse(parts[1]), efConstruction = int.Parse(parts[2]), ef = int.Parse(parts[3]);
            var hnsw = HnswIndex.Build(baseSet, Metric.SquaredL2, m, efConstruction, seed: 1);
            search = q => hnsw.Search(queries[q], K, ef, out _);
            return;
        }
        int nprobe = int.Parse(parts[^1]), nlist = int.Parse(parts[^2]);
        var learn = Texmex.ReadFvecs(Path.Combine(dir, "sift_learn.fvecs"));
        var km = KMeans.Train(learn, nlist, seed: 1);
        if (Setting.StartsWith("ids-only"))
        {
            var idsOnly = IdsOnlyIvf.Build(baseSet, km);
            search = q => idsOnly.Search(queries[q], K, nprobe);
        }
        else
        {
            var index = IvfIndex.Build(baseSet, km, Metric.SquaredL2);
            search = q => index.Search(queries[q], K, nprobe);
        }
    }

    [Benchmark(OperationsPerInvoke = QueriesPerOp)]
    public int Search()
    {
        int sum = 0;
        for (int q = 0; q < QueriesPerOp; q++) sum += search(q)[0].Id;
        return sum;
    }

    sealed class PinnedConfig : ManualConfig
    {
        public PinnedConfig()
        {
            int fastest = CpuPin.Processors().OrderByDescending(p => p.Class).ThenBy(p => p.Index).Select(p => p.Index).DefaultIfEmpty(-1).First();
            var job = Job.Default.WithWarmupCount(5).WithIterationCount(15).WithLaunchCount(1);
            if (fastest >= 0) job = job.WithAffinity((IntPtr)(1L << fastest));
            AddJob(job);
            AddColumn(StatisticColumn.Median, StatisticColumn.P95);
        }
    }
}
