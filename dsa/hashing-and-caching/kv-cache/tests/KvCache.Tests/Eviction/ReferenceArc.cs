namespace KvCache.Tests.Eviction;

/// <summary>
/// The answer key for ArcPolicy: Figure 4 of the ARC paper (Megiddo and Modha, FAST 2003) copied case by case for a
/// plain cache of c pages, where every page can be evicted. Lists of keys, linear scans, no shared code.
/// Request returns the page it removed from the cache, if any.
/// </summary>
internal sealed class ReferenceArc(int c)
{
    // Least recent first.
    private readonly List<ulong> _t1 = [], _t2 = [], _b1 = [], _b2 = [];

    public double P { get; private set; }

    public (int T1, int T2, int B1, int B2) Sizes => (_t1.Count, _t2.Count, _b1.Count, _b2.Count);

    public bool Contains(ulong x) => _t1.Contains(x) || _t2.Contains(x);

    public ulong? Request(ulong x)
    {
        // Case I: x is in T1 or T2. Move x to MRU position in T2.
        if (_t1.Remove(x) || _t2.Remove(x))
        {
            _t2.Add(x);
            return null;
        }

        // Case II: x is in B1. p = min{p + delta1, c}. REPLACE(x, p). Move x from B1 to MRU in T2.
        if (_b1.Contains(x))
        {
            double delta1 = _b1.Count >= _b2.Count ? 1 : (double)_b2.Count / _b1.Count;
            P = Math.Min(P + delta1, c);
            ulong removed = Replace(x);
            _b1.Remove(x);
            _t2.Add(x);
            return removed;
        }

        // Case III: x is in B2. p = max{p - delta2, 0}. REPLACE(x, p). Move x from B2 to MRU in T2.
        if (_b2.Contains(x))
        {
            double delta2 = _b2.Count >= _b1.Count ? 1 : (double)_b1.Count / _b2.Count;
            P = Math.Max(P - delta2, 0);
            ulong removed = Replace(x);
            _b2.Remove(x);
            _t2.Add(x);
            return removed;
        }

        // Case IV: x is in none of the lists.
        ulong? evicted = null;
        if (_t1.Count + _b1.Count == c)
        {
            // Case A.
            if (_t1.Count < c)
            {
                _b1.RemoveAt(0);
                evicted = Replace(x);
            }
            else
            {
                // B1 is empty. Delete LRU page in T1 (also remove it from the cache).
                evicted = _t1[0];
                _t1.RemoveAt(0);
            }
        }
        else
        {
            // Case B: L1 has less than c pages.
            int total = _t1.Count + _t2.Count + _b1.Count + _b2.Count;
            if (total >= c)
            {
                if (total == 2 * c)
                    _b2.RemoveAt(0);
                evicted = Replace(x);
            }
        }

        // Finally, fetch x to the cache and move it to MRU position in T1.
        _t1.Add(x);
        return evicted;
    }

    private ulong Replace(ulong x)
    {
        if (_t1.Count > 0 && (_t1.Count > P || (_b2.Contains(x) && _t1.Count == P)))
        {
            ulong page = _t1[0];
            _t1.RemoveAt(0);
            _b1.Add(page);
            return page;
        }
        else
        {
            ulong page = _t2[0];
            _t2.RemoveAt(0);
            _b2.Add(page);
            return page;
        }
    }
}
