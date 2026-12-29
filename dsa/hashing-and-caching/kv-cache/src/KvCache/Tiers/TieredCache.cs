using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tiers;

/// <summary>
/// The GPU prefix cache with two tiers below it: CPU memory (bounded, <see cref="LruKeySet"/>) and disk
/// (unbounded). A block evicted from the GPU moves down to the CPU; a key pushed out of the CPU moves down to disk.
/// The disk tier can be left out; then a key pushed out of the CPU is forgotten, and must be computed again.
/// Only keys move, as counts: no bytes and no transfer time. The scheduler's cost model charges
/// for the copies.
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
/// A request can also start with part of its blocks and grow (<see cref="IGrowableBlockManager"/>). Lower-tier
/// copies are loaded only for the blocks taken at the start, the same lookup as an admission. A key reached
/// later by a grow is computed, and its lower-tier copy is dropped. <see cref="TryAdmit"/> is a start that
/// takes every block at once.
/// </para>
/// <para>
/// Belady is refused here. It is the yardstick for the GPU alone; with a second chance in a lower tier, the best
/// GPU eviction depends on what that tier holds, so it would no longer be a fair yardstick.
/// </para>
/// </summary>
public sealed class TieredCache : IGrowableBlockManager
{
    private readonly PrefixCache _gpu;
    private readonly Demoting _policy;
    private readonly LruKeySet _cpu;
    private readonly HashSet<ulong> _disk = [];
    private readonly bool _diskTier;
    private readonly Dictionary<long, Queue<ulong>> _keysLeft = [];

    // Per running request, its GPU hits plus the blocks it loaded at the start: all full, never to be forgotten.
    private readonly Dictionary<long, int> _fullAtStart = [];
    private TierStats _tiers = new();

    public TieredCache(int gpuCapacity, int blockSize, IEvictionPolicy policy, int cpuCapacity, bool diskTier = true)
    {
        ArgumentNullException.ThrowIfNull(policy);
        if (policy is BeladyPolicy)
            throw new ArgumentException("Belady is the yardstick for the GPU alone; run it without tiers.", nameof(policy));
        _policy = new Demoting(policy);
        _gpu = new PrefixCache(gpuCapacity, blockSize, _policy);
        _cpu = new LruKeySet(cpuCapacity);
        _diskTier = diskTier;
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

    public int AvailableBlocks => _gpu.AvailableBlocks;

    /// <inheritdoc/>
    public PrefixLookup Lookup(IReadOnlyList<ulong> promptKeys)
    {
        int gpuHits = _gpu.Lookup(promptKeys).OnGpu;
        var (loadable, _) = LowerTierRun(promptKeys, gpuHits);
        return new PrefixLookup(gpuHits, loadable.Count);
    }

    public Admission? TryAdmit(long request, IReadOnlyList<ulong> fullBlockKeys, int privateTokens)
    {
        ArgumentNullException.ThrowIfNull(fullBlockKeys);
        return Start(request, fullBlockKeys, () => _gpu.TryAdmit(request, fullBlockKeys, privateTokens));
    }

    /// <inheritdoc/>
    public Admission? TryStart(long request, IReadOnlyList<ulong> promptKeys, int firstBlocks)
    {
        ArgumentNullException.ThrowIfNull(promptKeys);
        return Start(request, promptKeys, () => _gpu.TryStart(request, promptKeys, firstBlocks));
    }

    /// <inheritdoc/>
    public bool TryGrow(long request, int blocks)
    {
        if (!_gpu.TryGrow(request, blocks))
            return false;

        // The GPU gave the prompt's next keys their blocks first. Each is computed; its lower copy is dropped.
        var keysLeft = _keysLeft.GetValueOrDefault(request);
        var taken = new List<ulong>();
        while (taken.Count < blocks && keysLeft is { Count: > 0 })
            taken.Add(keysLeft.Dequeue());

        long dropped = DropCopies(taken, loaded: []);
        var (toCpu, toDisk, forgotten, droppedEvicted) = MoveEvictedDown();
        _tiers = _tiers with
        {
            Recomputed = _tiers.Recomputed + taken.Count,
            MovedToCpu = _tiers.MovedToCpu + toCpu,
            MovedToDisk = _tiers.MovedToDisk + toDisk,
            DroppedFromCpu = _tiers.DroppedFromCpu + forgotten,
            CopiesDropped = _tiers.CopiesDropped + dropped + droppedEvicted,
        };
        return true;
    }

    public void Release(long request)
    {
        _gpu.Release(request);
        _keysLeft.Remove(request);
        _fullAtStart.Remove(request);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Blocks loaded at the start are full, so <paramref name="keepBlocks"/> must cover them as well as the GPU
    /// hits. A forgotten block is emptied, not evicted, so its key doesn't move down. Any lower-tier copy of that
    /// key was dropped when the block was taken, so the key is gone from every tier.
    /// </remarks>
    public void Release(long request, int keepBlocks)
    {
        if (_fullAtStart.TryGetValue(request, out int full) && keepBlocks < full)
            throw new ArgumentOutOfRangeException(nameof(keepBlocks), keepBlocks,
                $"Request {request} reused or loaded {full} blocks.");
        _gpu.Release(request, keepBlocks);
        _keysLeft.Remove(request);
        _fullAtStart.Remove(request);
    }

    private Admission? Start(long request, IReadOnlyList<ulong> keys, Func<Admission?> startOnGpu)
    {
        int gpuHits = _gpu.Lookup(keys).OnGpu;
        var (run, runFromCpu) = LowerTierRun(keys, gpuHits);

        if (startOnGpu() is not { } got)
            return null;

        // The GPU gave a block to the first MissBlocks keys after its hits. Of those, the ones in the lower-tier
        // run are loaded; the run is a prefix of those keys, so it is cut at the same point.
        int taken = got.MissBlocks;
        int loadedCount = Math.Min(run.Count, taken);
        long fromCpu = run.Take(loadedCount).Count(runFromCpu.Contains);
        long fromDisk = loadedCount - fromCpu;
        var loaded = run.Take(loadedCount).ToHashSet();

        long dropped = DropCopies(keys.Skip(gpuHits).Take(taken), loaded);
        var (toCpu, toDisk, forgotten, droppedEvicted) = MoveEvictedDown();
        if (gpuHits + taken < keys.Count)
            _keysLeft[request] = new Queue<ulong>(keys.Skip(gpuHits + taken));
        _fullAtStart[request] = got.HitBlocks + loadedCount;

        _tiers = _tiers with
        {
            LoadedFromCpu = _tiers.LoadedFromCpu + fromCpu,
            LoadedFromDisk = _tiers.LoadedFromDisk + fromDisk,
            Recomputed = _tiers.Recomputed + taken - loadedCount,
            MovedToCpu = _tiers.MovedToCpu + toCpu,
            MovedToDisk = _tiers.MovedToDisk + toDisk,
            DroppedFromCpu = _tiers.DroppedFromCpu + forgotten,
            CopiesDropped = _tiers.CopiesDropped + dropped + droppedEvicted,
        };
        return got;
    }

    /// <summary>
    /// Where the lower-tier lookup goes after the GPU's hits. It goes on through the keys found in CPU or disk and
    /// stops at the first key found in neither, or at a repeat. Returns the keys in order and which are on the CPU.
    /// </summary>
    private (List<ulong> Run, HashSet<ulong> OnCpu) LowerTierRun(IReadOnlyList<ulong> keys, int gpuHits)
    {
        var run = new List<ulong>();
        var seen = new HashSet<ulong>();
        var onCpu = new HashSet<ulong>();
        for (int i = gpuHits; i < keys.Count; i++)
        {
            ulong key = keys[i];
            if (seen.Contains(key))
                break;
            if (_cpu.Contains(key))
                onCpu.Add(key);
            else if (!_disk.Contains(key))
                break;
            seen.Add(key);
            run.Add(key);
        }
        return (run, onCpu);
    }

    /// <summary>
    /// Every key that just got a GPU block leaves the lower tiers: moved up if loaded, a dropped copy if not. Each
    /// one is on the GPU now, or was before this call evicted it; either way the GPU is its only tier.
    /// </summary>
    private long DropCopies(IEnumerable<ulong> taken, HashSet<ulong> loaded)
    {
        long dropped = 0;
        foreach (ulong key in taken)
        {
            bool removed = _cpu.Remove(key) || _disk.Remove(key);
            if (removed && !loaded.Contains(key))
                dropped++;
        }
        return dropped;
    }

    /// <summary>
    /// The GPU's evictions in this call move down, oldest first. A key the GPU holds again is dropped. A key the CPU
    /// pushes out goes to disk, or is forgotten when there is no disk tier.
    /// </summary>
    private (long ToCpu, long ToDisk, long Forgotten, long Dropped) MoveEvictedDown()
    {
        long toCpu = 0, toDisk = 0, forgotten = 0, dropped = 0;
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
            if (down is not { } pushed)
                continue;
            if (_diskTier)
            {
                if (!_disk.Add(pushed))
                    throw new InvalidOperationException($"Key {pushed} was already on disk; tiers must be exclusive.");
                toDisk++;
            }
            else
            {
                forgotten++;
            }
        }
        return (toCpu, toDisk, forgotten, dropped);
    }

    // Passes every call through to the GPU's policy and notes each key it evicts, so the evicted keys can move
    // down once the call is done.
    private sealed class Demoting(IEvictionPolicy inner) : IEvictionPolicy
    {
        private readonly List<ulong> _evicted = [];

        public int Count => inner.Count;

        public void OnAccess(ulong key, bool hit) => inner.OnAccess(key, hit);

        public void OnKept(int block, ulong key) => inner.OnKept(block, key);

        public void OnReused(int block) => inner.OnReused(block);

        public void OnForgotten(ulong key) => inner.OnForgotten(key);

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
