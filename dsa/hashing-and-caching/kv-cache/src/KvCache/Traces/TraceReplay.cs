using KvCache.Blocks;

namespace KvCache.Traces;

/// <summary>
/// Replays requests through a block manager in trace order, with up to <c>window</c> of them in flight. There is no
/// clock: a request in flight holds its blocks until it ends, and requests end oldest first.
/// <para>
/// When a request ends is decided without asking the cache, so every policy sees the same order:
/// <list type="bullet">
/// <item>A request that needs more blocks than the whole GPU never runs. It is skipped and counted.</item>
/// <item>Before a request starts, the oldest request in flight ends while the window is full, or while the blocks
/// of the requests in flight plus this one, counted with no credit for blocks they share, are more than the GPU
/// holds. The second case is an early release.</item>
/// </list>
/// Counting without sharing can end a request sooner than a real scheduler would need to. In exchange the order
/// of starts and ends depends only on the requests, the GPU size and the window, never on the eviction policy.
/// That keeps "no policy beats Belady" a fair comparison, and keeps Belady's precomputed stream lined up with the
/// requests that run (<see cref="Fitting"/>). And for the managers here, which refuse only when misses plus private
/// blocks exceed the empty and evictable blocks, a request in flight holds at most BlocksNeeded blocks, so admission
/// never fails. The replay throws if it ever does.
/// </para>
/// Requests must already be cut into blocks of the manager's block size.
/// </summary>
public static class TraceReplay
{
    /// <summary>Blocks a request takes when nothing is shared: its full blocks plus its private tokens, rounded up.</summary>
    public static int BlocksNeeded(TraceRequest request, int blockSize)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        ArgumentOutOfRangeException.ThrowIfNegative(request.PrivateTokens);
        return checked(request.FullBlockKeys.Count + (int)(((long)request.PrivateTokens + blockSize - 1) / blockSize));
    }

    /// <summary>The requests that fit in the GPU on their own, in order: the ones a replay runs.</summary>
    public static IReadOnlyList<TraceRequest> Fitting(IEnumerable<TraceRequest> requests, int capacity, int blockSize)
    {
        ArgumentNullException.ThrowIfNull(requests);
        return requests.Where(r => BlocksNeeded(r, blockSize) <= capacity).ToList();
    }

    /// <summary>The requests a replay through this manager runs.</summary>
    public static IReadOnlyList<TraceRequest> Fitting(IEnumerable<TraceRequest> requests, IBlockManager manager)
    {
        ArgumentNullException.ThrowIfNull(manager);
        return Fitting(requests, manager.Capacity, manager.BlockSize);
    }

    public static ReplayCounts Run(IBlockManager manager, IReadOnlyList<TraceRequest> requests, int window)
    {
        ArgumentNullException.ThrowIfNull(manager);
        ArgumentNullException.ThrowIfNull(requests);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(window);

        var inFlight = new Queue<(long Id, int Blocks)>();
        long inFlightBlocks = 0, admitted = 0, skipped = 0, early = 0;

        void EndOldest()
        {
            var (id, blocks) = inFlight.Dequeue();
            manager.Release(id);
            inFlightBlocks -= blocks;
        }

        for (int i = 0; i < requests.Count; i++)
        {
            var request = requests[i];
            int needed = BlocksNeeded(request, manager.BlockSize);
            if (needed > manager.Capacity)
            {
                skipped++;
                continue;
            }

            while (inFlight.Count == window)
                EndOldest();
            while (inFlightBlocks + needed > manager.Capacity)
            {
                EndOldest();
                early++;
            }

            if (manager.TryAdmit(i, request.FullBlockKeys, request.PrivateTokens) is null)
                throw new InvalidOperationException($"Request {i} was refused although its blocks fit; the manager broke its admission rule.");
            inFlight.Enqueue((i, needed));
            inFlightBlocks += needed;
            admitted++;
        }

        while (inFlight.Count > 0)
            EndOldest();
        return new ReplayCounts(admitted, skipped, early);
    }
}
