using KvCache.Tests.Blocks;

namespace KvCache.Tests.Tiers;

/// <summary>
/// The answer key for TieredCache under LRU: the GPU is the plain ReferenceCache, the CPU is a list (oldest first),
/// disk is a list, and every rule is one obvious line with linear scans. No code shared with TieredCache.
/// </summary>
internal sealed class ReferenceTiers(int gpuCapacity, int blockSize, int cpuCapacity)
{
    private readonly ReferenceCache _gpu = new(gpuCapacity, blockSize);
    private readonly List<ulong> _cpu = [];
    private readonly List<ulong> _disk = [];

    public long LoadedFromCpu { get; private set; }
    public long LoadedFromDisk { get; private set; }
    public long Recomputed { get; private set; }
    public long MovedToCpu { get; private set; }
    public long MovedToDisk { get; private set; }
    public long CopiesDropped { get; private set; }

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

        foreach (ulong key in keys.Skip(gpuHits).Where(_gpu.Contains))
        {
            bool removed = _cpu.Remove(key) | _disk.Remove(key);
            if (removed && !chain.Contains(key))
                CopiesDropped++;
        }

        foreach (ulong key in _gpu.EvictedKeys.Skip(evictedBefore))
        {
            if (_gpu.Contains(key))
            {
                CopiesDropped++;
                continue;
            }
            if (cpuCapacity == 0)
            {
                _disk.Add(key);
                MovedToDisk++;
                continue;
            }
            _cpu.Add(key);
            MovedToCpu++;
            if (_cpu.Count > cpuCapacity)
            {
                _disk.Add(_cpu[0]);
                _cpu.RemoveAt(0);
                MovedToDisk++;
            }
        }

        LoadedFromCpu += fromCpu;
        LoadedFromDisk += fromDisk;
        Recomputed += got.Value.Misses - chain.Count;
        return got;
    }

    public void Release(long request) => _gpu.Release(request);
}
