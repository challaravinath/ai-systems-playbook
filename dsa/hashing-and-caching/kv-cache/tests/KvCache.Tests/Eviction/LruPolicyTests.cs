using KvCache.Eviction;

namespace KvCache.Tests.Eviction;

public class LruPolicyTests
{
    [Fact]
    public void Evicts_the_block_kept_longest_ago()
    {
        var lru = new LruPolicy();
        lru.OnKept(block: 5, key: 50);
        lru.OnKept(block: 2, key: 20);
        lru.OnKept(block: 7, key: 70);

        Assert.True(lru.TryEvict(out int block, out ulong key));
        Assert.Equal((5, 50UL), (block, key));
        Assert.True(lru.TryEvict(out block, out key));
        Assert.Equal((2, 20UL), (block, key));
        Assert.Equal(1, lru.Count);
    }

    [Fact]
    public void Reused_block_leaves_the_queue()
    {
        var lru = new LruPolicy();
        lru.OnKept(1, 10);
        lru.OnKept(2, 20);
        lru.OnKept(3, 30);

        lru.OnReused(1);

        Assert.True(lru.TryEvict(out int block, out _));
        Assert.Equal(2, block);
        Assert.Equal(1, lru.Count);
    }

    [Fact]
    public void Block_kept_again_goes_to_the_back()
    {
        var lru = new LruPolicy();
        lru.OnKept(1, 10);
        lru.OnKept(2, 20);
        lru.OnReused(1);
        lru.OnKept(1, 10);

        lru.TryEvict(out int first, out _);
        lru.TryEvict(out int second, out _);

        Assert.Equal([2, 1], new[] { first, second });
    }

    [Fact]
    public void Nothing_to_evict_returns_false()
    {
        var lru = new LruPolicy();

        Assert.False(lru.TryEvict(out _, out _));
        Assert.Equal(0, lru.Count);
    }

    [Fact]
    public void Accesses_do_not_change_the_order()
    {
        var lru = new LruPolicy();
        lru.OnKept(1, 10);
        lru.OnKept(2, 20);

        lru.OnAccess(10, hit: true);

        lru.TryEvict(out int block, out _);
        Assert.Equal(1, block);
    }

    [Fact]
    public void Keeping_twice_or_reusing_an_unknown_block_throws()
    {
        var lru = new LruPolicy();
        lru.OnKept(1, 10);

        Assert.Throws<InvalidOperationException>(() => lru.OnKept(1, 10));
        Assert.Throws<InvalidOperationException>(() => lru.OnReused(9));
    }

    /// <summary>Random keeps, reuses and evictions against a plain list: the evicted block is always the oldest kept one.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Matches_a_plain_list_on_random_operations(int seed)
    {
        var lru = new LruPolicy();
        var model = new List<int>();
        var rng = new Random(seed);

        for (int step = 0; step < 5_000; step++)
        {
            int block = rng.Next(20);
            switch (rng.Next(3))
            {
                case 0 when !model.Contains(block):
                    lru.OnKept(block, (ulong)block);
                    model.Add(block);
                    break;
                case 1 when model.Contains(block):
                    lru.OnReused(block);
                    model.Remove(block);
                    break;
                case 2:
                    bool evicted = lru.TryEvict(out int got, out ulong key);
                    Assert.Equal(model.Count > 0, evicted);
                    if (evicted)
                    {
                        Assert.Equal(model[0], got);
                        Assert.Equal((ulong)got, key);
                        model.RemoveAt(0);
                    }
                    break;
            }
            Assert.Equal(model.Count, lru.Count);
        }
    }
}
