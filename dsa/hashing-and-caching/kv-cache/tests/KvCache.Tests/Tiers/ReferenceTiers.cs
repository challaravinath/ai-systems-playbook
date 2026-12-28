using KvCache.Tests.Blocks;

namespace KvCache.Tests.Tiers;

/// <summary>
/// The answer key for TieredCache under LRU: the GPU is the plain ReferenceCache, the CPU is a list (oldest first),
/// disk is a list, and every rule is one obvious line with linear scans. No code shared with TieredCache.
/// TryStart and TryGrow are the step-by-step path. Lower-tier copies are used only for blocks taken at the start;
/// a key reached by a grow is computed and its copy dropped. Without the disk tier, what the CPU pushes out is gone.
/// </summary>
internal sealed class ReferenceTiers(int gpuCapacity, int blockSize, int cpuCapacity, bool diskTier = true)
{
    private readonly ReferenceCache _gpu = new(gpuCapacity, blockSize);
    private readonly List<ulong> _cpu = [];
    private readonly List<ulong> _disk = [];
    private readonly Dictionary<long, List<ulong>> _keysLeft = [];

    public long LoadedFromCpu { get; private set; }
    public long LoadedFromDisk { get; private set; }
    public long Recomputed { get; private set; }
    public long MovedToCpu { get; private set; }
    public long MovedToDisk { get; private set; }
    public long CopiesDropped { get; private set; }
    public long DroppedFromCpu { get; private set; }

    public bool OnGpu(ulong key) => _gpu.Contains(key);
    public bool OnCpu(ulong key) => _cpu.Contains(key);
    public bool OnDisk(ulong key) => _disk.Contains(key);
    public int CpuCount => _cpu.Count;
    public int DiskCount => _disk.Count;

    public (int Hits, int Misses, int Private)? TryAdmit(long request, IReadOnlyList<ulong> keys, int privateTokens)
    {
        int gpuHits = 0;
        while (gpuHits < keys.Count && _gpu.Contains(keys[gpuHits]))
            gpuHits++;

        // The lower-tier lookup: on through CPU or disk, stopping at a key in neither or a repeat.
        var chain = new List<ulong>();
        foreach (ulong key in keys.Skip(gpuHits))
        {
            if (chain.Contains(key) || !(_cpu.Contains(key) || _disk.Contains(key)))
                break;
            chain.Add(key);
        }
        int fromCpu = chain.Count(_cpu.Contains);
        int fromDisk = chain.Count(_disk.Contains);

        int evictedBefore = _gpu.EvictedKeys.Count;
        var got = _gpu.TryAdmit(request, keys, privateTokens);
        if (got is null)
            return null;

        DropCopies(keys.Skip(gpuHits), chain);
        MoveDown(evictedBefore);

        LoadedFromCpu += fromCpu;
        LoadedFromDisk += fromDisk;
        Recomputed += got.Value.Misses - chain.Count;
        return got;
    }

    public (int Hits, int Misses, int Private)? TryStart(long request, IReadOnlyList<ulong> keys, int firstBlocks)
    {
        int gpuHits = 0;
        while (gpuHits < keys.Count && _gpu.Contains(keys[gpuHits]))
            gpuHits++;

        var chain = new List<ulong>();
        foreach (ulong key in keys.Skip(gpuHits))
        {
            if (chain.Contains(key) || !(_cpu.Contains(key) || _disk.Contains(key)))
                break;
            chain.Add(key);
        }

        int evictedBefore = _gpu.EvictedKeys.Count;
        var got = _gpu.TryStart(request, keys, firstBlocks);
        if (got is null)
            return null;

        // Only the keys that got a block now can be loaded.
        var taken = keys.Skip(gpuHits).Take(got.Value.Misses).ToList();
        var loaded = chain.Take(taken.Count).ToList();
        LoadedFromCpu += loaded.Count(_cpu.Contains);
        LoadedFromDisk += loaded.Count(_disk.Contains);
        Recomputed += taken.Count - loaded.Count;
        DropCopies(taken, loaded);
        MoveDown(evictedBefore);
        _keysLeft[request] = keys.Skip(gpuHits + taken.Count).ToList();
        return got;
    }

    public bool TryGrow(long request, int blocks)
    {
        int evictedBefore = _gpu.EvictedKeys.Count;
        if (!_gpu.TryGrow(request, blocks))
            return false;

        // A request admitted whole, or started with every key, has no keys left.
        var left = _keysLeft.GetValueOrDefault(request, []);
        var taken = left.Take(blocks).ToList();
        left.RemoveRange(0, taken.Count);
        Recomputed += taken.Count;
        DropCopies(taken, []);
        MoveDown(evictedBefore);
        return true;
    }

    private void DropCopies(IEnumerable<ulong> taken, List<ulong> loaded)
    {
        foreach (ulong key in taken.Where(_gpu.Contains))
        {
            bool removed = _cpu.Remove(key) | _disk.Remove(key);
            if (removed && !loaded.Contains(key))
                CopiesDropped++;
        }
    }

    private void MoveDown(int evictedBefore)
    {
        foreach (ulong key in _gpu.EvictedKeys.Skip(evictedBefore))
        {
            if (_gpu.Contains(key))
            {
                CopiesDropped++;
                continue;
            }
            if (cpuCapacity == 0)
            {
                PushOut(key);
                continue;
            }
            _cpu.Add(key);
            MovedToCpu++;
            if (_cpu.Count > cpuCapacity)
            {
                PushOut(_cpu[0]);
                _cpu.RemoveAt(0);
            }
        }
    }

    private void PushOut(ulong key)
    {
        if (!diskTier)
        {
            DroppedFromCpu++;
            return;
        }
        _disk.Add(key);
        MovedToDisk++;
    }

    public void Release(long request)
    {
        _keysLeft.Remove(request);
        _gpu.Release(request);
    }
}
