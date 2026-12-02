namespace VectorSearch;

/// <summary>
/// Keeps the k nearest candidates seen so far in a heap of size k whose root is the worst one kept.
/// A new candidate only has to beat the root. O(log k) per candidate. Jégou et al. 2011 do the same:
/// "maintaining a Maxheap structure of fixed capacity, that stores the K smallest values seen so far."
///
/// Order: lower score first; on equal scores the lower id first (a total order, ours).
/// </summary>
internal sealed class KBest
{
    readonly Neighbor[] heap;
    int count;

    public KBest(int k) => heap = new Neighbor[k];

    public void Offer(Neighbor candidate)
    {
        if (count < heap.Length)
        {
            heap[count] = candidate;
            SiftUp(count++);
        }
        else if (heap.Length > 0 && Nearer(candidate, heap[0]))
        {
            heap[0] = candidate;
            SiftDown(0);
        }
    }

    /// <summary>What was kept, nearest first.</summary>
    public Neighbor[] Sorted()
    {
        var result = heap[..count];
        Array.Sort(result, NearestFirst);
        return result;
    }

    /// <summary>True when a ranks before b.</summary>
    internal static bool Nearer(Neighbor a, Neighbor b) =>
        a.Score < b.Score || (a.Score == b.Score && a.Id < b.Id);

    /// <summary>Comparison for sorting nearest first.</summary>
    internal static int NearestFirst(Neighbor a, Neighbor b) =>
        Nearer(a, b) ? -1 : Nearer(b, a) ? 1 : 0;

    // A parent is never nearer than its children.
    void SiftUp(int i)
    {
        while (i > 0)
        {
            int parent = (i - 1) / 2;
            if (!Nearer(heap[parent], heap[i])) break;
            (heap[parent], heap[i]) = (heap[i], heap[parent]);
            i = parent;
        }
    }

    void SiftDown(int i)
    {
        while (true)
        {
            int left = 2 * i + 1;
            if (left >= count) break;
            int right = left + 1;
            int worse = right < count && Nearer(heap[left], heap[right]) ? right : left;
            if (!Nearer(heap[i], heap[worse])) break;
            (heap[i], heap[worse]) = (heap[worse], heap[i]);
            i = worse;
        }
    }
}
