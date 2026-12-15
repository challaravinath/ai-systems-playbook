using KvCache.Tiers;

namespace KvCache.Tests.Tiers;

public class LruKeySetTests
{
    [Fact]
    public void A_full_set_pushes_out_its_oldest_key()
    {
        var set = new LruKeySet(capacity: 2);

        Assert.Null(set.Add(1));
        Assert.Null(set.Add(2));
        Assert.Equal(1UL, set.Add(3));

        Assert.False(set.Contains(1));
        Assert.True(set.Contains(2));
        Assert.True(set.Contains(3));
        Assert.Equal(2, set.Count);
    }

    [Fact]
    public void A_removed_key_frees_its_place()
    {
        var set = new LruKeySet(capacity: 2);
        set.Add(1);
        set.Add(2);

        Assert.True(set.Remove(1));
        Assert.Null(set.Add(3));
        Assert.Equal(2UL, set.Add(4));
        Assert.Equal(2, set.Count);
    }

    [Fact]
    public void Removing_a_missing_key_changes_nothing()
    {
        var set = new LruKeySet(capacity: 2);
        set.Add(1);

        Assert.False(set.Remove(9));
        Assert.Equal(1, set.Count);
        Assert.True(set.Contains(1));
    }

    [Fact]
    public void Capacity_zero_passes_every_key_straight_through()
    {
        var set = new LruKeySet(capacity: 0);

        foreach (ulong key in new ulong[] { 7, 3, 7, 0 })
        {
            Assert.Equal(key, set.Add(key));
            Assert.Equal(0, set.Count);
            Assert.False(set.Contains(key));
        }
    }

    [Fact]
    public void Broken_calls_throw()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new LruKeySet(-1));

        var set = new LruKeySet(capacity: 1);
        set.Add(1);
        Assert.Throws<InvalidOperationException>(() => set.Add(1));
        Assert.Equal(1, set.Count);
        Assert.True(set.Contains(1));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 3)]
    [InlineData(3, 8)]
    public void Matches_a_plain_list(int seed, int capacity)
    {
        var rng = new Random(seed);
        var set = new LruKeySet(capacity);
        var list = new List<ulong>();
        int keys = 2 * capacity + 2;
        int pushedOut = 0, removed = 0;

        for (int i = 0; i < 5_000; i++)
        {
            ulong key = (ulong)rng.Next(keys);
            if (list.Contains(key))
            {
                Assert.True(set.Remove(key));
                list.Remove(key);
                removed++;
            }
            else
            {
                ulong? expected = null;
                list.Add(key);
                if (list.Count > capacity)
                {
                    expected = list[0];
                    list.RemoveAt(0);
                    pushedOut++;
                }
                Assert.Equal(expected, set.Add(key));
            }

            Assert.Equal(list.Count, set.Count);
            for (ulong k = 0; k < (ulong)keys; k++)
                Assert.Equal(list.Contains(k), set.Contains(k));
        }

        Assert.True(pushedOut > 500, $"only {pushedOut} pushed out");
        Assert.True(removed > 500, $"only {removed} removed");
    }
}
