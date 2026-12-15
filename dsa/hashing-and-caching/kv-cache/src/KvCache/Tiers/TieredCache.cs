using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tiers;

/// <summary>
/// The GPU prefix cache with two tiers below it: CPU memory (bounded, <see cref="LruKeySet"/>) and disk
/// (unbounded). A block evicted from the GPU moves down to the CPU; a key pushed out of the CPU moves down to disk.
/// Only keys move, as counts: no bytes and no transfer time.
/// The CPU tier keeps keys in the order they arrive from the GPU. With LRU on the GPU that is the order of last
/// use, so the CPU tier is LRU. With ARC on the GPU, ARC can evict a recently used key before an older one, so the
/// CPU order is only close to LRU.
/// <para>
/// Rules, each one tested:
/// <list type="bullet">
/// <item>Tiers are exclusive: a key lives in one tier at most. A key moved up to the GPU leaves the tier it came
/// from.</item>
/// <item>Lookup goes GPU first, by the GPU's own rule (it stops at the first key not on the GPU). From there it
/// carries on through the lower tiers, key by key, and stops at the first key found in neither. Keys up to that
/// point are loaded; the rest are computed again. A key further on that still has a lower-tier copy can't use
/// it, and the copy is dropped once the GPU holds the key.</item>
/// <item>A key cached on the GPU behind the first GPU miss also stops the lower-tier lookup. The GPU layer gives
/// that request a private block for it (or a fresh cached block, if this admission evicted the old copy first),
/// so it counts as recomputed.</item>
/// <item>A key that repeats inside the lower-tier part of one request stops the lookup there too, so each block
/// is loaded once. With chained keys only a hash collision repeats a key.</item>
/// <item>Order within one admission: loaded keys leave their tier first, then the GPU's evictions move down,
/// oldest eviction first. A refused admission changes no tier.</item>
/// <item>An admission can evict the old copy of a key cached behind its first miss and then, further on, cache
/// that key again. The evicted copy is dropped, not moved down, because the GPU holds the key. The other order
/// is fine as it is: if the key already got its private block and a later eviction takes the old copy, that
/// copy moves down like any other.</item>
/// </list>
/// </para>
/// <para>
/// Belady is refused here. It is the best possible eviction order for one tier; with a second chance in a
/// lower tier, the best GPU eviction is a different question, so it would no longer be the yardstick.
/// </para>
/// </summary>
public sealed class TieredCache : IBlockManager
{
    private readonly PrefixCache _gpu;
    private readonly Demoting _policy;
    private readonly LruKeySet _cpu;
    private readonly HashSet<ulong> _disk = [];
    private TierStats _tiers = new();

    public TieredCache(int gpuCapacity, int blockSize, IEvictionPolicy policy, int cpuCapacity)
    {
        ArgumentNullException.ThrowIfNull(policy);
        if (policy is BeladyPolicy)
            throw new ArgumentException("Belady is the yardstick for the GPU alone; run it without tiers.", nameof(policy));
        _policy = new Demoting(policy);
        _gpu = new PrefixCache(gpuCapacity, blockSize, _policy);
        _cpu = new LruKeySet(cpuCapacity);
    }

    public int Capacity => _gpu.Capacity;

    public int BlockSize => _gpu.BlockSize;

    /// <summary>The GPU's counts. Hits here are GPU hits; loads from lower tiers are in <see cref="Tiers"/>.</summary>
    public CacheStats Stats => _gpu.Stats;

    public TierStats Tiers => _tiers;

    public int CpuBlocks => _cpu.Count;

    public int DiskBlocks => _disk.Count;

    public bool OnGpu(ulong key) => _gpu.Contains(key);

    public bool OnCpu(ulong key) => _cpu.Contains(key);

    public bool OnDisk(ulong key) => _disk.Contains(key);

    public Admission? TryAdmit(long request, IReadOnlyList<ulong> fullBlockKeys, int privateTokens)
    {
        ArgumentNullException.ThrowIfNull(fullBlockKeys);

        int gpuHits = 0;
        while (gpuHits < fullBlockKeys.Count && _gpu.Contains(fullBlockKeys[gpuHits]))
            gpuHits++;

        // Where the lower-tier lookup stops, and how many of the keys before that come from each tier.
        var loaded = new HashSet<ulong>();
        long fromCpu = 0, fromDisk = 0;
        for (int i = gpuHits; i < fullBlockKeys.Count; i++)
        {
            ulong key = fullBlockKeys[i];
            if (loaded.Contains(key))
                break;
            if (_cpu.Contains(key))
                fromCpu++;
            else if (_disk.Contains(key))
                fromDisk++;
            else
                break;
            loaded.Add(key);
        }

        var admission = _gpu.TryAdmit(request, fullBlockKeys, privateTokens);
        if (admission is not { } got)
            return null;

        // Every miss key leaves the lower tiers: moved up if loaded, a dropped copy if not. Each one is on the GPU
        // now, or was on the GPU before this admission evicted it; either way the GPU is its only tier.
        long dropped = 0;
        for (int i = gpuHits; i < fullBlockKeys.Count; i++)
        {
            ulong key = fullBlockKeys[i];
            bool removed = _cpu.Remove(key) || _disk.Remove(key);
            if (removed && !loaded.Contains(key))
                dropped++;
        }

        long toCpu = 0, toDisk = 0;
        foreach (ulong key in _policy.TakeEvicted())
        {
            if (_gpu.Contains(key))
            {
                dropped++;
                continue;
            }
            ulong? down = _cpu.Add(key);
            if (down != key)
                toCpu++;
            if (down is { } pushed)
            {
                if (!_disk.Add(pushed))
                    throw new InvalidOperationException($"Key {pushed} was already on disk; tiers must be exclusive.");
                toDisk++;
            }
        }

        _tiers = _tiers with
        {
            LoadedFromCpu = _tiers.LoadedFromCpu + fromCpu,
            LoadedFromDisk = _tiers.LoadedFromDisk + fromDisk,
            Recomputed = _tiers.Recomputed + got.MissBlocks - (fromCpu + fromDisk),
            MovedToCpu = _tiers.MovedToCpu + toCpu,
            MovedToDisk = _tiers.MovedToDisk + toDisk,
            CopiesDropped = _tiers.CopiesDropped + dropped,
        };
        return got;
    }

    public void Release(long request) => _gpu.Release(request);

    // Passes every call through to the GPU's policy and notes each key it evicts, so the evicted keys can move
    // down once the admission is done.
    private sealed class Demoting(IEvictionPolicy inner) : IEvictionPolicy
    {
        private readonly List<ulong> _evicted = [];

        public int Count => inner.Count;

        public void OnAccess(ulong key, bool hit) => inner.OnAccess(key, hit);

        public void OnKept(int block, ulong key) => inner.OnKept(block, key);

        public void OnReused(int block) => inner.OnReused(block);

        public bool TryEvict(out int block, out ulong key)
        {
            bool evicted = inner.TryEvict(out block, out key);
            if (evicted)
                _evicted.Add(key);
            return evicted;
        }

        public List<ulong> TakeEvicted()
        {
            var keys = _evicted.ToList();
            _evicted.Clear();
            return keys;
        }
    }
}
