using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Scheduling;
using KvCache.Traces;

namespace KvCache.Tests.Scheduling;

public class BaseSpeedTests
{
    private const int Bs = 4;
    private static readonly CostModel Cost = new(ModelProfile.Llama3_8B, HardwareProfile.A100Sxm80GB);

    // A finished request that arrived at arrivalMs and wrote its one token at firstMs.
    private static SimRequest Waited(long id, long arrivalMs, double firstMs)
    {
        var r = SimRequest.From(id, new TraceRequest(arrivalMs, [1UL], 1 + 1, 5, 1), Bs);
        r.State = RequestState.Running;
        r.ComputedTokens = r.PromptTokens;
        r.WriteToken(firstMs);
        r.State = RequestState.Finished;
        r.FinishMs = firstMs;
        return r;
    }

    private static List<SimRequest> WithWaits(params double[] waits) =>
        [.. waits.Select((w, i) => Waited(i, i * 100, i * 100 + w))];

    [Fact]
    public void Wait_growth_compares_the_median_first_token_wait_of_the_last_quarter_with_the_first()
    {
        // 8 requests: first quarter waits 10 and 30 (median 20), last quarter 50 and 70 (median 60).
        var requests = WithWaits(10, 30, 99, 1, 1, 99, 50, 70);

        Assert.Equal(3.0, BaseSpeed.WaitGrowth(requests), 9);
        Assert.False(BaseSpeed.KeepsUp(requests));
    }

    [Fact]
    public void Quarters_are_taken_by_arrival_not_by_list_order()
    {
        var requests = WithWaits(10, 30, 99, 1, 1, 99, 50, 70);
        requests.Reverse();

        Assert.Equal(3.0, BaseSpeed.WaitGrowth(requests), 9);
    }

    [Theory]
    [InlineData(20.0, true)]
    [InlineData(20.000001, false)]
    public void Up_to_twice_the_first_quarters_wait_counts_as_keeping_up(double lastMedian, bool keepsUp)
    {
        // 9 requests: quarters of 2 (9 / 4 rounded down), the middle request in neither.
        var requests = WithWaits(10, 10, 5, 5, 999, 5, 5, lastMedian, lastMedian);

        Assert.Equal(lastMedian / 10, BaseSpeed.WaitGrowth(requests), 9);
        Assert.Equal(keepsUp, BaseSpeed.KeepsUp(requests));
        Assert.Equal(2.0, BaseSpeed.MaxWaitGrowth);
    }

    [Fact]
    public void With_a_count_not_divisible_by_four_the_middle_request_is_in_neither_quarter()
    {
        // 9 requests, quarters of 2: first 10 and 30 (median 20), last 70 and 90 (median 80). Quarters of 3 would
        // give 30 and 70.
        var requests = WithWaits(10, 30, 50, 1, 1, 1, 50, 70, 90);

        Assert.Equal(4.0, BaseSpeed.WaitGrowth(requests), 9);
    }

    [Fact]
    public void Only_finished_requests_count_and_four_are_needed()
    {
        var requests = WithWaits(10, 10, 10, 10);
        // A cancelled request that waited 10,000 ms for a token would make the last quarter wait far longer.
        var cancelled = SimRequest.From(9, new TraceRequest(1000, [1UL], 2 + 1, 5, 2), Bs);
        cancelled.State = RequestState.Running;
        cancelled.ComputedTokens = cancelled.PromptTokens;
        cancelled.WriteToken(11_000);
        cancelled.Cancel(11_001);
        requests.Add(cancelled);

        Assert.Equal(1.0, BaseSpeed.WaitGrowth(requests), 9);
        Assert.Throws<ArgumentException>(() => BaseSpeed.WaitGrowth(WithWaits(10, 10, 10)));
        Assert.Throws<ArgumentNullException>(() => BaseSpeed.WaitGrowth(null!));
    }

    [Theory]
    [InlineData(3.7)]
    [InlineData(0.05)]
    [InlineData(19.9)]
    public void The_search_finds_the_fastest_speed_that_keeps_up_to_the_tolerance(double limit)
    {
        int calls = 0;
        double found = BaseSpeed.Find(s => { calls++; return s <= limit; }, 0.01, 20, tolerance: 0.01);

        Assert.True(found <= limit, $"{found} is above {limit}");
        Assert.True(found * 1.01 > limit, $"{found} is more than 1% below {limit}");
        // Halving the range in proportion: about log2(ln(2000) / ln(1.01)) = 10 halvings plus the two ends.
        Assert.InRange(calls, 3, 14);
    }

    [Fact]
    public void The_search_works_at_the_finest_tolerance_and_with_huge_speeds()
    {
        double fine = BaseSpeed.Find(s => s <= 3.7, 1, 10, tolerance: BaseSpeed.MinTolerance);
        Assert.InRange(fine, 3.7 / (1 + BaseSpeed.MinTolerance), 3.7);

        // slow x fast would overflow a double here; the middle must still be found.
        double huge = BaseSpeed.Find(s => s <= 1e250, 1e200, 1e300);
        Assert.InRange(huge, 1e250 / 1.01, 1e250);
    }

    [Fact]
    public void The_search_refuses_a_range_without_a_base_speed_in_it()
    {
        Assert.Throws<ArgumentException>(() => BaseSpeed.Find(_ => false, 0.1, 10));
        Assert.Throws<ArgumentException>(() => BaseSpeed.Find(_ => true, 0.1, 10));
        Assert.Throws<ArgumentOutOfRangeException>(() => BaseSpeed.Find(_ => true, 0, 10));
        Assert.Throws<ArgumentOutOfRangeException>(() => BaseSpeed.Find(_ => true, 10, 10));
        Assert.Throws<ArgumentOutOfRangeException>(() => BaseSpeed.Find(_ => true, 0.1, 10, tolerance: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => BaseSpeed.Find(_ => true, 0.1, 10, tolerance: 1e-10));
        Assert.Throws<ArgumentNullException>(() => BaseSpeed.Find(null!, 0.1, 10));
    }

    [Fact]
    public void On_a_real_scheduler_run_the_base_speed_keeps_up_and_a_little_faster_does_not()
    {
        // 200 alike requests, one every 10 ms at speed 1: prompt 1,024 tokens, output 16. One step reading 1,024
        // prompt tokens takes longer than 10 ms, so at full speed the queue grows.
        var trace = Enumerable.Range(0, 200)
            .Select(i => new TraceRequest(i * 10L, [.. Enumerable.Range(0, 256).Select(k => (ulong)(i * 1000 + k + 1))], 16, 1024, 16))
            .ToList();
        var options = new SchedulerOptions(8192, 64, true, PreemptionMode.Recompute);
        bool KeepsUpAt(double speed) =>
            BaseSpeed.KeepsUp(SchedulerReplay.Run(new PrefixCache(4096, Bs, new LruPolicy()), Cost, options, trace, speed).Requests);

        double found = BaseSpeed.Find(KeepsUpAt, 0.01, 1, tolerance: 0.02);

        Assert.True(KeepsUpAt(found));
        Assert.False(KeepsUpAt(found * 1.02 * 1.02));
        Assert.InRange(found, 0.01, 1);
    }

    // Queue-free waits of 10 for every request, by id.
    private static Dictionary<long, double> Free(int count, double wait = 10) =>
        Enumerable.Range(0, count).ToDictionary(i => (long)i, _ => wait);

    [Fact]
    public void Ttft_growth_is_the_largest_quarters_median_of_each_requests_wait_over_its_own_queue_free_wait()
    {
        // Quarters by arrival: ratio medians 2, 6, 0.5 and 3.
        var requests = WithWaits(10, 30, 50, 70, 5, 5, 20, 40);

        Assert.Equal(6.0, BaseSpeed.TtftGrowth(requests, Free(8)), 9);
        Assert.False(BaseSpeed.KeepsUp(requests, Free(8)));
    }

    [Fact]
    public void A_queue_that_is_long_all_along_but_does_not_grow_is_not_keeping_up()
    {
        // Every request waits about 100 against a queue-free 10: the first rule saw no growth and passed it.
        var requests = WithWaits(100, 110, 90, 105, 95, 100, 110, 90);

        Assert.True(BaseSpeed.KeepsUp(requests));
        Assert.Equal(10.5, BaseSpeed.TtftGrowth(requests, Free(8)), 9);   // quarter medians 10.5, 9.75, 9.75, 10
        Assert.False(BaseSpeed.KeepsUp(requests, Free(8)));
    }

    [Fact]
    public void Each_request_is_held_to_its_own_queue_free_wait()
    {
        // The third quarter's prompts are long: they wait 40 with no queue at all, and 40 here. Against one median
        // for the trace they would read as a queue; against their own waits they aren't slowed at all.
        var requests = WithWaits(10, 10, 12, 12, 40, 40, 11, 11);
        var free = Free(8);
        free[4] = free[5] = 40;

        Assert.Equal(1.2, BaseSpeed.TtftGrowth(requests, free), 9);
        Assert.True(BaseSpeed.KeepsUp(requests, free));
    }

    [Theory]
    [InlineData(20.0, true)]
    [InlineData(20.000001, false)]
    public void Up_to_twice_its_queue_free_wait_for_the_median_request_of_every_quarter_counts_as_keeping_up(double worst, bool keepsUp)
    {
        var requests = WithWaits(10, 10, 12, 12, worst, worst, 11, 11);

        Assert.Equal(keepsUp, BaseSpeed.KeepsUp(requests, Free(8)));
    }

    [Fact]
    public void The_last_quarter_is_taken_from_the_end()
    {
        // 9 requests, quarters of 2: the ninth is in the last quarter, the seventh in none.
        var requests = WithWaits(10, 10, 10, 10, 10, 10, 990, 10, 50);

        Assert.Equal(3.0, BaseSpeed.TtftGrowth(requests, Free(9)), 9);
    }

    [Fact]
    public void Quarters_for_the_new_rule_are_taken_by_arrival_and_count_finished_requests_only()
    {
        // Listed out of arrival order so that quarters by list position would mix the two slow requests with fast
        // ones (growth 2); by arrival they share the last quarter (growth 3).
        var byArrival = WithWaits(10, 10, 10, 10, 10, 10, 30, 30);
        List<SimRequest> requests = [.. new[] { 6, 0, 7, 1, 2, 3, 4, 5 }.Select(i => byArrival[i])];
        Assert.Equal(3.0, BaseSpeed.TtftGrowth(requests, Free(8)), 9);

        var three = WithWaits(10, 10, 10);
        three.Add(SimRequest.From(3, new TraceRequest(300, [1UL], 2, 5, 1), Bs));   // still waiting
        Assert.Throws<ArgumentException>(() => BaseSpeed.TtftGrowth(three, Free(4)));
    }

    [Fact]
    public void Queue_free_waits_are_each_finished_requests_own()
    {
        var run = WithWaits(7, 3, 5);
        run.Add(SimRequest.From(9, new TraceRequest(0, [1UL], 2, 5, 1), Bs));   // still waiting: left out

        Assert.Equal(new Dictionary<long, double> { [0] = 7, [1] = 3, [2] = 5 }, BaseSpeed.QueueFree(run));
        Assert.Throws<ArgumentException>(() => BaseSpeed.QueueFree([SimRequest.From(0, new TraceRequest(0, [1UL], 2, 5, 1), Bs)]));
        Assert.Throws<ArgumentException>(() => BaseSpeed.QueueFree(WithWaits(0, 3)));
    }

    [Fact]
    public void A_request_without_a_queue_free_wait_is_refused()
    {
        Assert.Throws<ArgumentException>(() => BaseSpeed.TtftGrowth(WithWaits(1, 2, 3, 4), Free(3)));
    }

    [Fact]
    public void On_a_real_scheduler_run_the_new_rule_finds_a_speed_no_faster_than_the_old()
    {
        // The trace above. At the first rule's speed the queue can already be long; the new rule also asks that the
        // median request of every quarter waits no more than twice as long as with no queue.
        var trace = Enumerable.Range(0, 200)
            .Select(i => new TraceRequest(i * 10L, [.. Enumerable.Range(0, 256).Select(k => (ulong)(i * 1000 + k + 1))], 16, 1024, 16))
            .ToList();
        var options = new SchedulerOptions(8192, 64, true, PreemptionMode.Recompute);
        IReadOnlyList<SimRequest> At(double speed) => SchedulerReplay.Run(new PrefixCache(4096, Bs, new LruPolicy()), Cost, options, trace, speed).Requests;
        var free = BaseSpeed.QueueFree(At(0.001));

        double found = BaseSpeed.Find(s => BaseSpeed.KeepsUp(At(s), free), 0.001, 1, tolerance: 0.02);
        double old = BaseSpeed.Find(s => BaseSpeed.KeepsUp(At(s)), 0.001, 1, tolerance: 0.02);

        Assert.True(BaseSpeed.TtftGrowth(At(found), free) <= 2);
        Assert.True(BaseSpeed.TtftGrowth(At(found * 1.02 * 1.02), free) > 2);
        Assert.True(found <= old, $"new {found}, old {old}");
    }
}
