using VectorSearch.Experiments;

namespace VectorSearch.Tests;

public class LatencyTests
{
    [Fact]
    public void Percentiles_use_the_nearest_rank()
    {
        // 1..100 ms: p50 is the 50th value, p95 the 95th, p99 the 99th.
        var ms = Enumerable.Range(1, 100).Select(i => (double)i).Reverse().ToArray();
        var s = Latency.Summarize(ms);
        Assert.Equal((50.5, 50.0, 95.0, 99.0, 100), (s.Mean, s.P50, s.P95, s.P99, s.Count));
    }

    [Fact]
    public void With_few_queries_p99_is_close_to_the_slowest()
    {
        // 10 values: p99 rank = ceil(9.9) = 10, the slowest; p50 rank 5; p95 rank ceil(9.5) = 10.
        double[] ms = [5, 1, 9, 3, 7, 2, 8, 4, 6, 100];
        var s = Latency.Summarize(ms);
        Assert.Equal((5.0, 100.0, 100.0), (s.P50, s.P95, s.P99));
        Assert.Equal(14.5, s.Mean, 12);
    }

    [Fact]
    public void One_value_is_every_percentile()
    {
        var s = Latency.Summarize([3.5]);
        Assert.Equal((3.5, 3.5, 3.5, 3.5), (s.Mean, s.P50, s.P95, s.P99));
    }

    [Fact]
    public void Measure_warms_up_then_times_each_query_once()
    {
        var calls = new List<int>();
        var ms = Latency.Measure(q => { calls.Add(q); return []; }, warmUp: 3, count: 5);
        Assert.Equal([0, 1, 2, 0, 1, 2, 3, 4], calls);
        Assert.Equal(5, ms.Length);
        Assert.All(ms, t => Assert.True(t >= 0));
    }

    [Fact]
    public void Measure_sees_a_slow_query()
    {
        var ms = Latency.Measure(q => { if (q == 3) Thread.Sleep(30); return []; }, warmUp: 0, count: 5);
        Assert.True(ms[3] >= 25, $"{ms[3]} ms");
        Assert.Equal(ms[3], Latency.Summarize(ms).P99);
    }

    [Fact]
    public void Bad_arguments_throw()
    {
        Assert.Throws<ArgumentException>(() => Latency.Summarize([]));
        Assert.Throws<ArgumentOutOfRangeException>(() => Latency.Measure(_ => [], -1, 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => Latency.Measure(_ => [], 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Latency.Percentile([1.0], 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Latency.Percentile([1.0], 101));
    }
}
