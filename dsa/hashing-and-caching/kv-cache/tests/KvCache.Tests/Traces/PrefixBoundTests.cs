using KvCache.Traces;

namespace KvCache.Tests.Traces;

public class PrefixBoundTests
{
    private static TraceRequest Req(params ulong[] keys) => new(0, keys, 0, keys.Length * 512, 0);

    [Fact]
    public void Counts_the_leading_keys_seen_in_any_earlier_request()
    {
        // [1 2] nothing seen; [1 2 3] hits 1 2; [1 4 3] hits 1, stops at 4 although 3 was seen; [5] nothing.
        long hits = PrefixBound.Hits([Req(1, 2), Req(1, 2, 3), Req(1, 4, 3), Req(5)]);

        Assert.Equal(3, hits);
    }

    [Fact]
    public void A_key_is_seen_only_after_its_request()
    {
        // The repeat of 7 inside one request isn't a hit: the lookup stops at the first 7.
        Assert.Equal(0, PrefixBound.Hits([Req(7, 7)]));
        Assert.Equal(2, PrefixBound.Hits([Req(7, 7), Req(7, 7)]));
    }

    [Fact]
    public void No_requests_or_no_keys_give_no_hits()
    {
        Assert.Equal(0, PrefixBound.Hits([]));
        Assert.Equal(0, PrefixBound.Hits([Req()]));
        Assert.Throws<ArgumentNullException>(() => PrefixBound.Hits(null!));
    }
}
