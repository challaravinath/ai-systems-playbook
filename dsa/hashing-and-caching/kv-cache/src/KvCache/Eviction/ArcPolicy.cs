namespace KvCache.Eviction;

/// <summary>
/// ARC, the Adaptive Replacement Cache of Megiddo and Modha (FAST 2003), following Figure 4 of the paper, over
/// block keys. vLLM's tiered offloading names it for the CPU tier: "The host primary tier is a proper LRU/ARC cache"
/// (vLLM blog, "Tiered KV Cache Offloading in vLLM", 2026-09-10, https://vllm.ai/blog/2026-09-10-tiered-kv-offloading).
/// <para>
/// Four LRU lists. T1 holds keys seen once recently and T2 keys seen at least twice; together they are the cached
/// blocks, held or kept. B1 and B2 are ghosts: keys recently evicted from T1 and T2, with no block behind them.
/// A miss that finds its key in B1 means T1 was too small, so the target size p for T1 grows; a miss found in B2
/// shrinks it. The paper's words: "ARC dynamically, adaptively, and continually balances between the recency and
/// frequency components".
/// </para>
/// <para>
/// Figure 4 is for a cache where every page can be evicted and every miss evicts one page once the cache is full.
/// Three changes for a block pool, each tested:
/// <list type="bullet">
/// <item>Eviction happens when the pool needs a block (TryEvict), not on every miss. The pool also holds private
/// blocks, and it may have an empty block, so a miss doesn't always evict. When it does, the choice is
/// Figure 4's REPLACE, made before the new key joins its list, as in the figure. The policy can't tell an
/// eviction for the missed key from one for a private block of the same request, so if the key got an empty
/// block and a private block then evicts, that eviction still counts |T1| without the key and uses the key's
/// "x in B2" rule. Private blocks are not pages in the paper, so the figure says nothing about them.</item>
/// <item>Blocks in use can't be evicted. REPLACE picks a list by Figure 4's rule and then takes that list's least
/// recent kept block, skipping blocks in use. If that list has none, it takes the other list's.</item>
/// <item>Case IV's ghost deletions run when the key misses, before REPLACE, as in the figure. The bound
/// |T1| + |B1| &lt;= c is checked again when the key joins its list, which drops the ghost of Case IV A's direct
/// T1 eviction. In a cache with nothing in use this is Figure 4 exactly; a test checks it step by step against a
/// plain copy of the figure.</item>
/// </list>
/// </para>
/// <para>
/// The paper's pages stand alone, but a KV block is found only if every block before it in its prompt is cached.
/// The figure orders each list by access, and a request's first block is accessed first, so it is the first to be
/// evicted, and the blocks after it, still cached, can't be found. With <c>byRelease</c>, a change of this project,
/// a block released moves to the recent end of its list. A request releases its last block first, as vLLM does, so
/// within a list it loses its end first. Which list a key is in, the ghosts' rules and p stay as in the figure.
/// Two limits: a request's blocks can be in both lists, and REPLACE may take a start in T2 before an end in T1; and a
/// cached key met behind a request's first miss still moves by that access, start first.
/// </para>
/// </summary>
public sealed class ArcPolicy : IEvictionPolicy
{
    private enum Place { T1, T2, B1, B2 }

    private sealed class Entry(ulong key)
    {
        public ulong Key { get; } = key;
        public Place Place { get; set; }
        public LinkedListNode<Entry>? Node { get; set; }

        /// <summary>The kept block behind a cached key, or -1 while the block is in use (or for a ghost).</summary>
        public int Block { get; set; } = -1;
    }

    // Least recent at First, most recent at Last.
    private readonly LinkedList<Entry> _t1 = new();
    private readonly LinkedList<Entry> _t2 = new();
    private readonly LinkedList<Entry> _b1 = new();
    private readonly LinkedList<Entry> _b2 = new();
    private readonly Dictionary<ulong, Entry> _entries = [];
    private readonly Dictionary<int, Entry> _kept = [];
    private readonly bool _byRelease;

    // A key that missed and is waiting for its block. Figure 4 runs REPLACE before the key joins its list, so the
    // key joins at the next call, after any eviction made for it.
    private Entry? _arriving;
    private bool _arrivingFromB2;

    public ArcPolicy(int capacity, bool byRelease = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        Capacity = capacity;
        _byRelease = byRelease;
    }

    /// <summary>c in the paper, the number of blocks in the pool.</summary>
    public int Capacity { get; }

    /// <summary>p in the paper, the target size of T1. Between 0 and c.</summary>
    public double Target { get; private set; }

    public int Count => _kept.Count;

    /// <summary>Cached keys as ARC sees them (T1 and T2, and a key waiting for its block).</summary>
    internal IEnumerable<ulong> CachedKeys =>
        _t1.Concat(_t2).Select(e => e.Key).Concat(_arriving is { } a ? [a.Key] : []);

    /// <summary>List sizes, with a key still waiting for its block counted in the list it will join.</summary>
    internal (int T1, int T2, int B1, int B2) Sizes
    {
        get
        {
            int t1 = _t1.Count, t2 = _t2.Count;
            if (_arriving is { } a)
            {
                if (a.Place == Place.T1)
                    t1++;
                else
                    t2++;
            }
            return (t1, t2, _b1.Count, _b2.Count);
        }
    }

    public void OnAccess(ulong key, bool hit)
    {
        Arrive();

        if (_entries.TryGetValue(key, out var entry))
        {
            switch (entry.Place)
            {
                case Place.T1 or Place.T2:
                    // Case I. A cached key, hit or not (a cached key behind a request's first miss is not a hit
                    // for the request, but ARC has seen it again).
                    MoveToEnd(entry, Place.T2, _t2);
                    return;

                case Place.B1 when !hit:
                    // Case II. ADAPTATION: p = min{p + delta1, c}, delta1 = 1 if |B1| >= |B2|, else |B2|/|B1|.
                    double up = _b1.Count >= _b2.Count ? 1 : (double)_b2.Count / _b1.Count;
                    Target = Math.Min(Target + up, Capacity);
                    WaitForBlock(entry, Place.T2, fromB2: false);
                    return;

                case Place.B2 when !hit:
                    // Case III. ADAPTATION: p = max{p - delta2, 0}, delta2 = 1 if |B2| >= |B1|, else |B1|/|B2|.
                    double down = _b2.Count >= _b1.Count ? 1 : (double)_b1.Count / _b2.Count;
                    Target = Math.Max(Target - down, 0);
                    WaitForBlock(entry, Place.T2, fromB2: true);
                    return;
            }
        }

        if (hit)
            throw new InvalidOperationException($"Key {key} was a hit but isn't cached here.");

        // Case IV. A key not seen recently joins T1.
        entry = new Entry(key);
        _entries.Add(key, entry);
        int l1 = _t1.Count + _b1.Count;
        if (l1 == Capacity)
        {
            // Case A. If |T1| < c, delete the least recent page in B1. (If |T1| = c, B1 is empty, and the
            // figure's T1 eviction is REPLACE here; Arrive drops its ghost.)
            if (_b1.First is { } oldest)
                DropGhost(oldest.Value);
        }
        else if (l1 + _t2.Count + _b2.Count == 2 * Capacity && _b2.First is { } oldest)
        {
            // Case B. If the directory is full, delete the least recent page in B2.
            DropGhost(oldest.Value);
        }
        WaitForBlock(entry, Place.T1, fromB2: false);
    }

    public void OnKept(int block, ulong key)
    {
        Arrive();
        if (!_entries.TryGetValue(key, out var entry) || entry.Place is not (Place.T1 or Place.T2))
            throw new InvalidOperationException($"Key {key} isn't cached here.");
        if (entry.Block >= 0)
            throw new InvalidOperationException($"Key {key} is already kept.");
        if (!_kept.TryAdd(block, entry))
            throw new InvalidOperationException($"Block {block} is already kept.");
        entry.Block = block;
        if (_byRelease)
            MoveToEnd(entry, entry.Place, entry.Place == Place.T1 ? _t1 : _t2);
    }

    public void OnReused(int block)
    {
        Arrive();
        if (!_kept.Remove(block, out var entry))
            throw new InvalidOperationException($"Block {block} isn't kept.");
        entry.Block = -1;
    }

    public bool TryEvict(out int block, out ulong key)
    {
        // REPLACE(x, p): take from T1 if T1 is not empty and (|T1| > p, or x is in B2 and |T1| = p); else from T2.
        // Here x is the key waiting for its block, not yet in its list, as in the figure.
        int t1 = _t1.Count;
        bool fromT1 = t1 > 0 && (t1 > Target || (_arrivingFromB2 && t1 == Target));
        var victim = OldestKept(fromT1 ? _t1 : _t2) ?? OldestKept(fromT1 ? _t2 : _t1);

        if (victim is null)
        {
            (block, key) = (-1, 0);
            Arrive();
            return false;
        }

        (block, key) = (victim.Block, victim.Key);
        _kept.Remove(victim.Block);
        victim.Block = -1;
        if (victim.Place == Place.T1)
            MoveToEnd(victim, Place.B1, _b1);
        else
            MoveToEnd(victim, Place.B2, _b2);

        Arrive();
        return true;
    }

    /// <summary>
    /// Drops a cached key whose block was never fully computed, with no ghost: the block never held its page, so
    /// there is nothing to remember. The access already counted, so p stays as it is. Figure 4 has no such case.
    /// </summary>
    public void OnForgotten(ulong key)
    {
        Arrive();
        if (!_entries.TryGetValue(key, out var entry) || entry.Place is not (Place.T1 or Place.T2))
            throw new InvalidOperationException($"Key {key} isn't cached here.");
        if (entry.Block >= 0)
            throw new InvalidOperationException($"Key {key} is kept, not in use.");
        DropGhost(entry);
    }

    private void WaitForBlock(Entry entry, Place place, bool fromB2)
    {
        Unlink(entry);
        entry.Place = place;
        _arriving = entry;
        _arrivingFromB2 = fromB2;
    }

    // The waiting key joins its list as most recent. If REPLACE just moved a T1 block into B1 while T1 was full
    // (Case IV A with B1 empty, where the figure keeps no ghost), the bounds drop that ghost again.
    private void Arrive()
    {
        if (_arriving is not { } entry)
            return;

        _arriving = null;
        _arrivingFromB2 = false;
        entry.Node = (entry.Place == Place.T1 ? _t1 : _t2).AddLast(entry);
        KeepBounds();
    }

    // |T1| + |B1| <= c. Only Case IV A with B1 empty goes past it, by the one ghost REPLACE just made. The 2c bound
    // needs no check here: Case IV deletes for it before the key arrives, and nothing else adds a key.
    private void KeepBounds()
    {
        while (_t1.Count + _b1.Count > Capacity && _b1.First is { } oldest)
            DropGhost(oldest.Value);
    }

    private static Entry? OldestKept(LinkedList<Entry> list)
    {
        for (var node = list.First; node is not null; node = node.Next)
        {
            if (node.Value.Block >= 0)
                return node.Value;
        }
        return null;
    }

    private void MoveToEnd(Entry entry, Place place, LinkedList<Entry> list)
    {
        Unlink(entry);
        entry.Place = place;
        entry.Node = list.AddLast(entry);
    }

    // Removes an entry from its list and from the directory.
    private void DropGhost(Entry entry)
    {
        Unlink(entry);
        _entries.Remove(entry.Key);
    }

    private static void Unlink(Entry entry)
    {
        if (entry.Node is { } node)
        {
            node.List!.Remove(node);
            entry.Node = null;
        }
    }
}
