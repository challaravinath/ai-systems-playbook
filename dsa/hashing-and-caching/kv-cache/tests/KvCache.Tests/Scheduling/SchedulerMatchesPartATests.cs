using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Scheduling;
using KvCache.Traces;

namespace KvCache.Tests.Scheduling;

/// <summary>
/// Where the scheduler and Part A's replay run the same requests the same way, their block hits are equal exactly; where
/// they differ, one small case per cause shows why. The scheduler runs without pre-emption, with a budget that never
/// binds, every request arriving at once in trace order, and as many running as Part A's window. Part A's replay is the
/// tagged code, unchanged.
/// <para>Left out on purpose: Part A's early releases (asserted to be none here; they are Part A's own rule and
/// counted in its results), pre-emption (recompute and swap have no Part A counterpart), and a scheduler request
/// waiting for a block. With more than one request in flight and longer outputs, the order requests end mixes with
/// when blocks are taken (Part A takes all at the start, the scheduler as tokens are written); no case here separates
/// the two.</para>
/// </summary>
public class SchedulerMatchesPartATests
{
    private const int Bs = 4;
    private static readonly CostModel Cost = new(ModelProfile.Llama3_8B, HardwareProfile.A100Sxm80GB);

    private static TraceRequest T(ulong[] keys, int tail, int output) => new(0, keys, tail + output, keys.Length * Bs + tail, output);

    private static (CacheStats A, CacheStats B) Both(IReadOnlyList<TraceRequest> trace, int gpu, int window, Func<int, IEvictionPolicy>? policy = null)
    {
        policy ??= _ => new LruPolicy();
        var a = new PrefixCache(gpu, Bs, policy(gpu));
        var counts = TraceReplay.Run(a, trace, window);
        Assert.Equal(0, counts.EarlyReleases);
        var b = new PrefixCache(gpu, Bs, policy(gpu));
        SchedulerReplay.Run(b, Cost, new SchedulerOptions(1_000_000, window, false, PreemptionMode.None), trace);
        return (a.Stats, b.Stats);
    }

    // Chained keys as in Mooncake: each request may continue part of an earlier prompt, then adds keys of its own.
    // Every prompt ends partway through a block; a prompt ending on a block is the case below that differs by rule.
    private static List<TraceRequest> Trace(int seed, int count, bool outputOfOne)
    {
        var rng = new Random(seed);
        var prompts = new List<ulong[]>();
        var trace = new List<TraceRequest>();
        ulong next = 1;
        for (int i = 0; i < count; i++)
        {
            var keys = new List<ulong>();
            if (prompts.Count > 0 && rng.Next(4) > 0)
            {
                var from = prompts[rng.Next(prompts.Count)];
                keys.AddRange(from.Take(rng.Next(1, from.Length + 1)));
            }
            for (int k = rng.Next(keys.Count == 0 ? 1 : 0, 4); k > 0; k--)
                keys.Add(next++);
            prompts.Add([.. keys]);
            trace.Add(T([.. keys], rng.Next(1, Bs), outputOfOne ? 1 : rng.Next(1, 3 * Bs)));
        }
        return trace;
    }

    public static TheoryData<string> Policies => ["LRU", "ARC"];

    private static Func<int, IEvictionPolicy> Policy(string name) => name == "LRU" ? _ => new LruPolicy() : gpu => new ArcPolicy(gpu);

    /// <summary>
    /// With a GPU that holds every block nothing is evicted, so the order requests end can't matter, and both start
    /// them in trace order. Both caches register a block's key when a request starts, so a request the scheduler starts
    /// in the same step as another still finds its blocks, as in Part A. Hits are equal at every window. This checks
    /// that keys, prefix chains and lookups line up for every request.
    /// </summary>
    [Theory]
    [MemberData(nameof(Policies))]
    public void With_nothing_evicted_hits_are_equal_at_every_window(string policyName)
    {
        long hits = 0;
        foreach (int window in new[] { 1, 4, 16 })
            for (int seed = 0; seed < 100; seed++)
            {
                var trace = Trace(seed, 60, outputOfOne: false);
                int gpu = trace.Sum(r => TraceReplay.BlocksNeeded(r, Bs));
                var (a, b) = Both(trace, gpu, window, Policy(policyName));
                Assert.Equal((0L, 0L), (a.Evictions, b.Evictions));
                Assert.Equal(a.HitBlocks, b.HitBlocks);
                Assert.Equal(a.MissBlocks, b.MissBlocks);
                hits += b.HitBlocks;
            }
        // Observed 26,532 hits with either policy.
        Assert.True(hits > 20_000, $"only {hits} hits");
    }

    /// <summary>
    /// One request at a time: both replays start and end requests in the same order, and with one request in the cache
    /// taking blocks at the start or as tokens are written asks the eviction policy the same things. Only the count can
    /// differ, by cause 2 below, so requests whose last output token would start a block of its own are left out. Then
    /// hits, misses and evictions are equal at every GPU size, with output lengths as they come.
    /// </summary>
    [Theory]
    [MemberData(nameof(Policies))]
    public void One_at_a_time_hits_and_evictions_are_equal_at_every_gpu_size(string policyName)
    {
        long evictions = 0;
        foreach (int gpu in new[] { 4, 6, 10, 20, 40 })
            for (int seed = 0; seed < 100; seed++)
            {
                var trace = TraceReplay.Fitting(Trace(seed, 60, outputOfOne: false), gpu, Bs)
                    .Where(r => r.PrivateTokens % Bs != 1)
                    .ToList();
                var (a, b) = Both(trace, gpu, 1, Policy(policyName));
                Assert.Equal((a.HitBlocks, a.MissBlocks, a.Evictions), (b.HitBlocks, b.MissBlocks, b.Evictions));
                evictions += b.Evictions;
            }
        // Observed 31,059 evictions with LRU and 30,180 with ARC, so eviction order is really compared.
        Assert.True(evictions > 25_000, $"only {evictions} evictions");
    }

    /// <summary>
    /// Cause 1, a rule from vLLM. A prompt whose every block is cached can't reuse its last block: vLLM looks up at most
    /// prompt length minus one tokens, so at least one is computed. Request 1's 8-token prompt ends on a block, so the
    /// scheduler reuses 1 block where Part A reuses 2.
    /// </summary>
    [Fact]
    public void A_fully_cached_prompt_ending_on_a_block_reuses_one_block_fewer()
    {
        var (a, b) = Both([T([1, 2], 1, 1), T([1, 2], 0, 1)], 8, 1);

        Assert.Equal((2L, 1L), (a.HitBlocks, b.HitBlocks));
    }

    /// <summary>
    /// Cause 2, the last output token. KV is never computed for the last token written, as in vLLM, so the scheduler
    /// never takes a block for it; Part A counts every prompt and output token. They differ by a block exactly when the
    /// last token would start one. GPU of 3 blocks, one request at a time: request 1 (prompt 5, output 4) has 1 + 4
    /// private tokens. Part A takes key 2 plus 2 blocks, 3 in all, but only 2 are free after request 0, so it evicts
    /// key 1 and request 2 misses it. The scheduler needs 8 tokens of KV, 2 blocks, finds 2 free, and key 1 stays.
    /// With an output of 5 the last token no longer starts a block and both evict key 1.
    /// </summary>
    [Fact]
    public void The_last_output_token_takes_a_block_in_part_A_only()
    {
        var (a, b) = Both([T([1], 1, 5), T([2], 1, 4), T([1], 1, 2)], 3, 1);
        var (a5, b5) = Both([T([1], 1, 5), T([2], 1, 5), T([1], 1, 2)], 3, 1);

        Assert.Equal((0L, 1L), (a.HitBlocks, b.HitBlocks));
        Assert.Equal((1L, 0L), (a.Evictions, b.Evictions));
        Assert.Equal((0L, 0L, 1L, 1L), (a5.HitBlocks, b5.HitBlocks, a5.Evictions, b5.Evictions));
    }

    /// <summary>
    /// Cause 3, the order requests end. GPU of 4 blocks, two in flight, every output one token, each request 2 blocks.
    /// Part A ends the oldest request only when the next one starts: request 2 starts with request 1 still holding its
    /// blocks, finds one free block and evicts key 1, so request 3 misses it. In the scheduler requests 0 and 1 both
    /// finish in their first step; request 2 finds two free blocks, nothing is evicted, and request 3 hits key 1.
    /// </summary>
    [Fact]
    public void The_order_requests_end_can_change_what_is_evicted()
    {
        var (a, b) = Both([T([1], 2, 1), T([2], 1, 1), T([3], 2, 1), T([1], 1, 1)], 4, 2);

        Assert.Equal((0L, 1L), (a.HitBlocks, b.HitBlocks));
        Assert.Equal((2L, 1L), (a.Evictions, b.Evictions));
    }
}
