namespace KvCache.Traces;

/// <summary>
/// The most hit blocks any cache could get on these requests: an infinite cache that never evicts, with the same
/// lookup rule (leading keys only, stopping at the first key not seen before). A key counts as seen once a
/// request containing it has been looked up. Every policy and GPU size is measured against this ceiling.
/// Give it the requests that actually run (<see cref="TraceReplay.Fitting(IEnumerable{TraceRequest}, int, int)"/>):
/// fed the whole list it is still a ceiling, but a loose one. A cache reaches it exactly when it evicts nothing.
/// </summary>
public static class PrefixBound
{
    public static long Hits(IEnumerable<TraceRequest> requests)
    {
        ArgumentNullException.ThrowIfNull(requests);
        var seen = new HashSet<ulong>();
        long hits = 0;
        foreach (var request in requests)
        {
            var keys = request.FullBlockKeys;
            int i = 0;
            while (i < keys.Count && seen.Contains(keys[i]))
                i++;
            hits += i;
            seen.UnionWith(keys);
        }
        return hits;
    }
}
