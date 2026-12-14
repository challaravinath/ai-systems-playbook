using VectorSearch.Experiments;

namespace VectorSearch.Tests;

public class OperatingPointsTests
{
    static readonly string[] IvfCsv =
    [
        "nlist,nprobe,recall_at_10,scanned_pct,ms_contiguous,spread_contiguous,ms_ids_only,spread_ids_only,time_status",
        "256,8,0.9373,3.343,0.9853,0.0126,3.5904,0.0046,ok",
        "256,16,0.9800,6.500,1.9000,0.0100,6.0000,0.0100,ok",
        "1024,32,0.9850,3.000,0.7000,0.5000,2.0000,0.0100,spread_high",   // fastest, but its time was not trusted
        "1024,64,0.9900,5.000,1.2000,0.0100,3.0000,0.0100,ok",
    ];

    static readonly string[] HnswCsv =
    [
        "m,ef_construction,ef_search,recall_at_10,distances_per_query,ms_mean,ms_p50,ms_p95,ms_p99,spread_mean,ns_per_distance",
        "16,100,64,0.9519,1138.0,0.2257,0.2,0.3,0.33,0.08,198.4",
        "16,100,128,0.9821,1967.0,0.4064,0.4,0.5,0.56,0.02,206.6",
        "32,200,64,0.9795,1680.0,0.2636,0.3,0.3,0.36,0.09,156.9",
        "32,200,128,0.9944,2899.0,0.4757,0.5,0.6,0.66,0.09,164.1",
    ];

    [Fact]
    public void The_fastest_setting_that_reaches_the_target_wins()
    {
        var hnsw = OperatingPoints.ReadHnsw(HnswCsv);
        Assert.Equal((16, 100, 64), OperatingPoints.Fastest(hnsw, 0.95)!.Hnsw);
        // At 0.98, M 16 needs efSearch 128 (0.41 ms); M 32 needs only 128 too but costs 0.48 ms.
        Assert.Equal((16, 100, 128), OperatingPoints.Fastest(hnsw, 0.98)!.Hnsw);
        Assert.Null(OperatingPoints.Fastest(hnsw, 0.999));
    }

    [Fact]
    public void Exactly_the_target_counts_and_time_beats_work()
    {
        OperatingPoint P(string name, double recall, double work, double ms) => new("X", name, recall, work, ms);
        // a is exactly at the target and fastest; b does less work but is slower; c misses the target.
        Assert.Equal("a", OperatingPoints.Fastest([P("b", 0.97, 100, 0.9), P("a", 0.95, 500, 0.5), P("c", 0.949, 50, 0.1)], 0.95)!.Setting);
        // Equal time: less work wins.
        Assert.Equal("e", OperatingPoints.Fastest([P("d", 0.96, 300, 0.5), P("e", 0.96, 200, 0.5)], 0.95)!.Setting);
    }

    [Fact]
    public void IVF_rows_with_untrusted_times_are_never_picked()
    {
        var ivf = OperatingPoints.ReadIvf(IvfCsv, baseCount: 1_000_000);
        Assert.Equal(3, ivf.Count);
        Assert.Equal((1024, 64), OperatingPoints.Fastest(ivf, 0.98)!.Ivf);
    }

    [Fact]
    public void IVF_work_counts_centroids_and_scanned_vectors()
    {
        var p = OperatingPoints.ReadIvf(IvfCsv, baseCount: 1_000_000)[0];
        Assert.Equal(256 + 33_430, p.Work, precision: 6);
        Assert.Equal("nlist 256, nprobe 8", p.Setting);
    }

    [Fact]
    public void A_broken_row_is_refused()
    {
        Assert.Throws<FormatException>(() => OperatingPoints.ReadHnsw([HnswCsv[0], "16,100,64"]).ToList());
    }
}
