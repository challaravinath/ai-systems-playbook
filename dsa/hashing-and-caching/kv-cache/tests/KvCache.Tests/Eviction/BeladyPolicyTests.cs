using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tests.Eviction;

public class BeladyPolicyTests
{
    private static BeladyPolicy Accessed(ulong[] stream, int count)
    {
        var belady = new BeladyPolicy(stream);
        for (int i = 0; i < count; i++)
            belady.OnAccess(stream[i], hit: false);
        return belady;
    }

    /// <summary>Stream 1 2 3 | 2 1: after the first three, 3 is never used again, 2 is next at 3, 1 at 4.</summary>
    [Fact]
    public void Evicts_the_key_used_again_furthest_away()
    {
        var belady = Accessed([1, 2, 3, 2, 1], 3);
        belady.OnKept(block: 0, key: 1);
        belady.OnKept(block: 1, key: 2);
        belady.OnKept(block: 2, key: 3);

        var order = new List<ulong>();
        while (belady.TryEvict(out _, out ulong key))
            order.Add(key);

        Assert.Equal([3UL, 1UL, 2UL], order);
    }

    [Fact]
    public void Among_keys_never_used_again_the_highest_block_goes_first()
    {
        var belady = Accessed([1, 2, 3], 3);
        belady.OnKept(block: 5, key: 1);
        belady.OnKept(block: 9, key: 2);
        belady.OnKept(block: 7, key: 3);

        Assert.True(belady.TryEvict(out int block, out _));
        Assert.Equal(9, block);
    }

    /// <summary>
    /// A kept key can be accessed without being reused (a cached key behind a request's first miss). Its next
    /// use moves on, and the choice changes with it. Stream 1 2 | 2 1 2.
    /// </summary>
    [Fact]
    public void An_access_to_a_kept_key_moves_its_next_use()
    {
        var belady = Accessed([1, 2, 2, 1, 2], 2);
        belady.OnKept(block: 0, key: 1);
        belady.OnKept(block: 1, key: 2);   // next uses: 1 at 3, 2 at 2, so 1 would go

        belady.OnAccess(2, hit: false);    // 2 is next at 4 now

        Assert.True(belady.TryEvict(out _, out ulong key));
        Assert.Equal(2UL, key);
    }

    [Fact]
    public void A_reused_block_cannot_be_evicted()
    {
        var belady = Accessed([1, 2, 1], 2);
        belady.OnKept(block: 0, key: 1);
        belady.OnKept(block: 1, key: 2);
        belady.OnReused(1);

        Assert.True(belady.TryEvict(out int block, out _));
        Assert.Equal(0, block);
        Assert.False(belady.TryEvict(out _, out _));
        Assert.Equal(0, belady.Count);
    }

    [Fact]
    public void An_access_off_the_stream_is_refused()
    {
        var belady = new BeladyPolicy([1, 2]);
        belady.OnAccess(1, hit: false);

        Assert.Throws<InvalidOperationException>(() => belady.OnAccess(3, hit: false));
        Assert.False(belady.Finished);
        belady.OnAccess(2, hit: false);
        Assert.True(belady.Finished);
        Assert.Throws<InvalidOperationException>(() => belady.OnAccess(2, hit: false));
    }

    /// <summary>
    /// A refused request reports nothing, so the next request's blocks don't line up with the stream. The run
    /// stops there instead of evicting with the wrong future.
    /// </summary>
    [Fact]
    public void A_refused_request_stops_the_run()
    {
        var belady = new BeladyPolicy([10, 11, 12, 20]);
        var cache = new PrefixCache(capacity: 2, blockSize: 4, belady);

        Assert.Null(cache.TryAdmit(1, [10, 11, 12], 0));   // 3 blocks, room for 2

        var error = Assert.Throws<InvalidOperationException>(() => cache.TryAdmit(2, [20], 0));
        Assert.Contains("refused", error.Message);
    }

    /// <summary>
    /// The case the key check can't see: the refused request [1, 2, 3] and the next one [1, 2] start alike, so
    /// the next one lines up with the wrong part of the stream. Finished stays false, so a run can still tell.
    /// </summary>
    [Fact]
    public void A_refused_request_that_looks_like_the_next_one_leaves_the_stream_unfinished()
    {
        var belady = new BeladyPolicy([1, 2, 3, 1, 2]);
        var cache = new PrefixCache(capacity: 2, blockSize: 4, belady);

        Assert.Null(cache.TryAdmit(1, [1, 2, 3], 0));
        Assert.NotNull(cache.TryAdmit(2, [1, 2], 0));
        cache.Release(2);

        Assert.False(belady.Finished);
    }

    [Fact]
    public void Broken_calls_are_refused()
    {
        Assert.Throws<ArgumentNullException>(() => new BeladyPolicy(null!));

        var belady = Accessed([1, 2], 2);
        Assert.Throws<InvalidOperationException>(() => belady.OnReused(0));
        belady.OnKept(0, key: 1);
        Assert.Throws<InvalidOperationException>(() => belady.OnKept(0, key: 2));
        Assert.Throws<InvalidOperationException>(() => belady.OnKept(1, key: 1));
    }
}
