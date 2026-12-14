using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tests.Eviction;

/// <summary>
/// A plain page cache built from PrefixCache, for checking a policy against a paper's page-cache algorithm: each
/// access is a one-block request, admitted and released at once, so every block is kept between accesses and
/// can be evicted. Access returns the key it evicted, if any.
/// </summary>
internal sealed class PageCache
{
    private readonly PrefixCache _cache;
    private readonly Recording _policy;
    private long _next;

    public PageCache(int capacity, IEvictionPolicy policy)
    {
        _policy = new Recording(policy);
        _cache = new PrefixCache(capacity, blockSize: 1, _policy);
    }

    public bool Contains(ulong key) => _cache.Contains(key);

    public ulong? Access(ulong key)
    {
        _policy.Evicted = null;
        long request = _next++;
        Assert.NotNull(_cache.TryAdmit(request, [key], privateTokens: 0));
        _cache.Release(request);
        return _policy.Evicted;
    }

    // Passes every call through and notes the key evicted during the current access.
    private sealed class Recording(IEvictionPolicy inner) : IEvictionPolicy
    {
        public ulong? Evicted { get; set; }

        public int Count => inner.Count;

        public void OnAccess(ulong key, bool hit) => inner.OnAccess(key, hit);

        public void OnKept(int block, ulong key) => inner.OnKept(block, key);

        public void OnReused(int block) => inner.OnReused(block);

        public bool TryEvict(out int block, out ulong key)
        {
            bool evicted = inner.TryEvict(out block, out key);
            if (evicted)
                Evicted = key;
            return evicted;
        }
    }
}
