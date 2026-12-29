using KvCache.Scheduling;
using KvCache.Tests.Blocks;

namespace KvCache.Tests.Scheduling;

/// <summary>
/// The answer key for Scheduler. It has the same rules, written as plainly as possible on the plain
/// ReferenceCache, with lists, linear scans and no code shared with Scheduler except the cost formula. Slow, but
/// each rule is one obvious line. Its chunked prefill lines follow the scheduler's closely, so a mistake in that
/// rule would be shared. The hand-worked chunking tests in SchedulerTests are what check it. It runs on the GPU
/// cache alone, so nothing is ever loaded from a lower tier here.
/// With <c>recompute</c>, a running request that can't get its blocks pre-empts the latest running request (itself,
/// if it is the latest) until it fits: the victim keeps only its full blocks, goes to the front of the waiting
/// queue with nothing computed, and nothing is admitted in that step. Each job's keys then include its made output
/// keys, given by the test.
/// With swap, a victim whose blocks fit the swap space left is swapped out instead: its blocks are copied out, its
/// full ones stay cached, and it waits in the swapped queue with what it computed. Swapped jobs resume before
/// waiting ones, reusing what the GPU holds and copying back the rest. The swap lines follow the scheduler's
/// closely, so the hand-worked swap tests in SchedulerTests are what check that rule; the comparison checks that
/// it holds step by step on the plain cache.
/// Cancellations, given as (job, time), take effect at the top of the first loop turn at or after their time, after
/// the arrivals due: a waiting job leaves the queue, a running one gives its blocks back keeping only the full ones
/// it computed, a swapped one frees its swap space, and a finished or already cancelled one is skipped.
/// </summary>
internal sealed class ReferenceScheduler(
    int capacity, int blockSize, CostModel cost, int budget, int maxRunning, bool chunked, PreemptionMode mode, int swapBlocks = 0)
{
    private readonly bool recompute = mode != PreemptionMode.None;

    internal sealed class Job
    {
        public required long Id;
        public required long Arrival;
        public required List<ulong> Keys;
        public required int Prompt;
        public required int Output;
        public int Computed;
        public int Generated;
        public int Blocks;
        public double? First;
        public double? Finish;
        public int Preemptions;
        public int SwapOuts;
        public double? Cancelled;
        public List<double> Times = [];
        public int Recomputed;

        // Every token position this job has had on the GPU, computed or reused. A position computed while already
        // in here is computed a second time. The positions are always a run from 0, so this agrees with SimRequest's
        // mark by construction; written out position by position, it checks the scheduler keeps the count.
        public HashSet<int> Held = [];

        public void Reuse(int upTo)
        {
            for (int p = 0; p < upTo; p++)
                Held.Add(p);
        }

        public void Compute(int from, int count)
        {
            for (int p = from; p < from + count; p++)
                if (!Held.Add(p))
                    Recomputed++;
        }
    }

    internal readonly record struct Step(
        double Start, double End, int Batched, long Context, int Copies, int Running, int Waiting, int Waited, int Preempted,
        int SwappedOut, int SwappedIn, long Pairs);

    private readonly ReferenceCache _cache = new(capacity, blockSize);

    public List<Step> Steps { get; } = [];

    /// <summary>Blocks found past the prompt's full blocks: a returning request's own output blocks.</summary>
    public int OutputBlockHits { get; private set; }

    /// <summary>Swap-ins that found at least a whole block more of the job on the GPU than it had computed.</summary>
    public int SwapInsAhead { get; private set; }

    /// <summary>
    /// Hits on a block that vLLM would not have cached yet. The cache keys a block when it is taken; vLLM caches it
    /// once the tokens computed so far plus those scheduled in this step fill it (kv_cache_manager.py,
    /// "num_tokens_to_cache = min(total_computed_tokens + num_new_tokens, request.num_tokens)"). A hit is early if
    /// every job holding the block is short of filling it. A cached block nobody holds is full, since a release
    /// keeps only full blocks.
    /// </summary>
    public int EarlyHits { get; private set; }

    /// <summary>Cancellations that took effect, by where the job was: waiting, running, swapped.</summary>
    public (int Waiting, int Running, int Swapped) CancelledFrom { get; private set; }

    private int BlocksFor(int tokens) => tokens / blockSize + (tokens % blockSize == 0 ? 0 : 1);

    public List<Job> Run(List<Job> jobs, List<(long Id, double At)>? cancels = null)
    {
        var pending = (cancels ?? []).OrderBy(c => c.At).ToList();
        var notArrived = new List<Job>(jobs);
        var waiting = new List<Job>();
        var running = new List<Job>();
        var swapped = new List<Job>();
        int swapUsed = 0;
        double clock = 0;

        // A broken loop throws after this many turns instead of running on: a test's time limit fails the test
        // but can't stop the loop, which keeps using the test host's memory.
        int turns = 0;
        while (notArrived.Count + waiting.Count + running.Count + swapped.Count > 0)
        {
            if (++turns > 1_000_000)
                throw new InvalidOperationException("the reference loop ran a million turns");
            foreach (var j in notArrived.Where(j => j.Arrival <= clock).ToList())
            {
                waiting.Add(j);
                notArrived.Remove(j);
            }
            foreach (var c in pending.Where(c => c.At <= clock).ToList())
            {
                pending.Remove(c);
                var j = jobs.Single(j => j.Id == c.Id);
                var (w, r, s) = CancelledFrom;
                if (waiting.Remove(j))
                    w++;
                else if (running.Remove(j))
                {
                    _cache.Release(j.Id, j.Computed / blockSize);
                    r++;
                }
                else if (swapped.Remove(j))
                {
                    swapUsed -= BlocksFor(j.Computed);
                    s++;
                }
                else
                    continue;
                CancelledFrom = (w, r, s);
                j.Cancelled = clock;
            }
            if (running.Count == 0 && waiting.Count == 0 && swapped.Count == 0)
            {
                if (notArrived.Count == 0)
                    break;
                clock = notArrived[0].Arrival;
                continue;
            }

            int left = budget;
            long context = 0;
            int waited = 0;
            int preempted = 0, swappedOut = 0, swappedIn = 0, copies = 0;
            var work = new List<(Job Job, int Tokens)>();

            // Running requests first. Each computes what it hasn't yet, growing its blocks if needed. With chunking
            // it computes as much as the budget left allows, and once the budget is gone the rest wait.
            for (int i = 0; i < running.Count; i++)
            {
                var j = running[i];
                int tokens = j.Prompt + j.Generated - j.Computed;
                if (chunked)
                {
                    if (left == 0)
                        break;
                    tokens = Math.Min(tokens, left);
                }
                else if (tokens > left)
                {
                    continue;
                }
                int more = BlocksFor(j.Computed + tokens) - j.Blocks;
                if (more > 0 && !_cache.TryGrow(j.Id, more))
                {
                    if (!recompute)
                    {
                        waited++;
                        continue;
                    }
                    bool itself = false;
                    while (true)
                    {
                        var victim = running[^1];
                        _cache.Release(victim.Id, victim.Computed / blockSize);
                        running.Remove(victim);
                        victim.Preemptions++;
                        preempted++;
                        if (mode == PreemptionMode.Swap && swapUsed + victim.Blocks <= swapBlocks)
                        {
                            copies += victim.Blocks;
                            swapUsed += victim.Blocks;
                            swapped.Add(victim);
                            victim.SwapOuts++;
                            swappedOut++;
                        }
                        else
                        {
                            waiting.Insert(0, victim);
                            victim.Computed = 0;
                        }
                        victim.Blocks = 0;
                        if (victim == j)
                        {
                            itself = true;
                            break;
                        }
                        if (_cache.TryGrow(j.Id, more))
                            break;
                    }
                    if (itself)
                        break;
                }
                j.Blocks += more;
                left -= tokens;
                context += j.Computed;
                work.Add((j, tokens));
            }

            // Swapped jobs next, in order, none if anyone waited or was pre-empted. What the GPU holds is reused (it
            // may be more than was swapped out); the rest of what was computed is copied back.
            bool Early(ulong key)
            {
                bool held = false;
                foreach (var h in running)
                {
                    int at = h.Keys.IndexOf(key);
                    if (at < 0 || at >= h.Blocks)
                        continue;
                    held = true;
                    int filled = h.Computed + work.Where(w => w.Job == h).Sum(w => w.Tokens);
                    if (filled >= (at + 1) * blockSize)
                        return false;
                }
                return held;
            }

            while (waited == 0 && preempted == 0 && swapped.Count > 0 && running.Count < maxRunning)
            {
                var j = swapped[0];
                int held = j.Prompt + j.Generated;
                var keys = j.Keys;
                int hits = keys.TakeWhile(_cache.Contains).Count();
                if (hits * blockSize >= held)
                {
                    keys = keys.Take((held - 1) / blockSize).ToList();
                    hits = keys.TakeWhile(_cache.Contains).Count();
                }
                int ready = Math.Max(j.Computed, hits * blockSize);
                int copyBack = hits * blockSize >= j.Computed ? 0 : BlocksFor(j.Computed) - hits;
                int tokens = held - ready;
                if (chunked)
                    tokens = Math.Min(tokens, left);
                if (tokens == 0 || tokens > left)
                    break;
                int blocks = BlocksFor(ready + tokens);
                if (_cache.TryStart(j.Id, keys, blocks - hits) is null)
                    break;
                EarlyHits += keys.Take(hits).Count(Early);
                swapped.RemoveAt(0);
                if (hits > BlocksFor(j.Computed))
                    SwapInsAhead++;
                swapUsed -= BlocksFor(j.Computed);
                running.Add(j);
                j.Blocks = blocks;
                j.Computed = ready;
                j.Reuse(ready);
                left -= tokens;
                context += ready;
                copies += copyBack;
                swappedIn++;
                work.Add((j, tokens));
            }

            // Then waiting requests in order, stopping at the first that can't start. None if anyone waited or was
            // pre-empted. A returning request holds its prompt and what it wrote, all to compute again.
            while (waited == 0 && preempted == 0 && waiting.Count > 0 && running.Count < maxRunning)
            {
                var j = waiting[0];
                int held = j.Prompt + j.Generated;
                var keys = j.Keys;
                int hits = keys.TakeWhile(_cache.Contains).Count();
                if (hits * blockSize >= held)
                {
                    keys = keys.Take((held - 1) / blockSize).ToList();
                    hits = keys.TakeWhile(_cache.Contains).Count();
                }
                int tokens = held - hits * blockSize;
                if (chunked)
                    tokens = Math.Min(tokens, left);
                if (tokens == 0 || tokens > left)
                    break;
                int blocks = BlocksFor(hits * blockSize + tokens);
                if (_cache.TryStart(j.Id, keys, blocks - hits) is null)
                    break;
                EarlyHits += keys.Take(hits).Count(Early);
                waiting.RemoveAt(0);
                running.Add(j);
                j.Blocks = blocks;
                j.Computed = hits * blockSize;
                j.Reuse(j.Computed);
                OutputBlockHits += Math.Max(0, hits - j.Prompt / blockSize);
                left -= tokens;
                context += j.Computed;
                work.Add((j, tokens));
            }

            int batched = budget - left;
            if (batched == 0 && copies == 0 && preempted > 0)
                continue;
            if (batched == 0 && copies == 0)
            {
                // Wait for the next arrival or cancellation, whichever comes first.
                if (notArrived.Count == 0 && pending.Count == 0)
                    throw new InvalidOperationException("stuck");
                double wake = Math.Min(notArrived.Count > 0 ? notArrived[0].Arrival : double.PositiveInfinity,
                    pending.Count > 0 ? pending[0].At : double.PositiveInfinity);
                clock = Math.Max(clock, wake);
                continue;
            }

            // Token by token: each new token meets every token before it and itself.
            long pairs = 0;
            foreach (var (j, tokens) in work)
                for (int p = j.Computed; p < j.Computed + tokens; p++)
                    pairs += p + 1;

            double start = clock;
            clock += cost.StepMs(batched, context, copies, blockSize, pairs);
            Steps.Add(new Step(start, clock, batched, context, copies, running.Count, waiting.Count, waited, preempted, swappedOut, swappedIn, pairs));

            foreach (var (j, tokens) in work)
            {
                j.Compute(j.Computed, tokens);
                j.Computed += tokens;
                if (j.Computed < j.Prompt + j.Generated)
                    continue;
                j.Generated++;
                j.First ??= clock;
                j.Times.Add(clock);
                if (j.Generated < j.Output)
                    continue;
                j.Finish = clock;
                _cache.Release(j.Id);
                running.Remove(j);
            }
        }
        return jobs;
    }
}
