using KvCache.Blocks;
using KvCache.Tiers;

namespace KvCache.Scheduling;

/// <summary>
/// A step-by-step scheduler in the order vLLM V1 uses, on a simulated clock.
/// <list type="number">
/// <item>Requests whose arrival time has passed join the waiting queue. With nothing running or waiting, the
/// clock jumps to the next arrival.</item>
/// <item>Running requests go first, in order. Each computes what it hasn't yet (the rest of its prompt or its next
/// token), taking new blocks when its last one is full. With chunked prefill it computes as much as the budget
/// left allows, and once the budget is spent the rest wait for the next step, as in vLLM's loop
/// "while req_index &lt; len(self.running) and token_budget &gt; 0".</item>
/// <item>Then waiting requests, first come first served, while the token budget and the running limit allow. A
/// request's prompt is looked up first. Blocks found on the GPU are hits and blocks found in a lower tier are
/// loaded, and neither counts against the token budget, as in vLLM, where only the tokens to compute are taken
/// from it. With chunked prefill a request starts with as much of its prompt as the budget left allows, and only
/// the blocks for that part. When the next request doesn't fit, admission stops for the step, with no skipping
/// ahead.</item>
/// <item>The clock moves on by the cost model's time for the step. With a CPU tier, blocks loaded back always cost
/// their copy; blocks evicted into it do only with <see cref="SchedulerOptions.ChargeMovesDown"/>.</item>
/// <item>A request whose computed tokens caught up writes one output token. One that has written all its output
/// finishes and gives its blocks back.</item>
/// </list>
/// Without chunked prefill a whole prompt must fit in one step's budget.
/// <para>
/// A running request that can't get its blocks does what <see cref="SchedulerOptions.Preemption"/> says. With
/// none it waits. With recompute, as in vLLM V1, the latest running request is pre-empted, and again until the
/// blocks are found or the request itself was the latest: "# Preempt the lowest-priority request." with
/// "preempted_req = self.running[-1]" under first come first served. The victim keeps only its full blocks
/// cached, goes to the front of the waiting queue with nothing computed, and keeps the tokens it wrote. When it
/// starts again it looks up its prompt and its own output blocks (<see cref="SimRequest.BlockKeys"/>), and
/// computes the rest. In a step where a request waited or was pre-empted, no new request is admitted, as vLLM
/// admits none in a step where memory ran out ("if not preempted_reqs"). That matters most when a request
/// pre-empts itself: its half-done block is emptied and nobody took it, so without the rule it could start again
/// in the same step. With recompute, a request that couldn't fit even alone is refused at the
/// start, as vLLM refuses to start when its KV cache can't hold one request of the longest length. Without
/// chunked prefill a returning request computes everything it holds in one step, so a request that could hold
/// more than the token budget is refused too, as vLLM refuses to start when "max_num_batched_tokens ... is
/// smaller than max_model_len" with chunked prefill off.
/// With swap, as in vLLM V0's swap mode, the victim's blocks are copied to CPU memory instead, if the swap space
/// has room for all of them, and the victim waits in the swapped queue with everything it computed. Swapped
/// requests are tried before new ones, in order, as V0 does with chunked prefill; if the first cannot resume, new
/// requests can still start behind it, as in V0. None resume and none start in a step that pre-empted: V0 skips only
/// the swap-in then, and keeping V1's rule for new requests too is a choice of this project, so both modes admit
/// the same way. A resuming request reuses what the GPU still holds of it and copies back the rest. When the swap space
/// is full V0 stops the engine; here the victim is recomputed instead (a choice of this project, counted as a
/// pre-emption that is not a swap). Copies both ways are charged by the cost model. Swap runs on the GPU cache
/// alone, as V0's did.
/// One gap from vLLM is known. A returning request found whole leaves its last key out, and the blocks after it
/// then stay private, so if it is pre-empted a second time it can't find them. vLLM keeps caching them.
/// A run where nothing can move, once nothing is left to arrive, stops with an error.
/// </para>
/// <para>
/// vLLM's source notes that "When all tokens hit the cache, we must recompute the last token to obtain logits.
/// Thus, set max_cache_hit_length to prompt_length - 1", and its block alignment makes that the whole last block.
/// Here too a prompt found whole is looked up without its last key, so its last block is neither a hit nor a
/// load. It is computed in a block of its own, and the cached copy stays where it is.
/// </para>
/// </summary>
public sealed class Scheduler
{
    private readonly IGrowableBlockManager _cache;
    private readonly CostModel _cost;
    private readonly SchedulerOptions _options;
    private readonly List<SimRequest> _waiting = [];
    private readonly List<SimRequest> _running = [];
    private readonly List<SimRequest> _swapped = [];
    private readonly Dictionary<long, int> _held = [];
    private int _swapUsed;
    private long _step;

    public Scheduler(IGrowableBlockManager cache, CostModel cost, SchedulerOptions options)
    {
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(cost);
        ArgumentNullException.ThrowIfNull(options);
        if (options.Preemption == PreemptionMode.Swap && cache is TieredCache)
            throw new ArgumentException("Swap runs on the GPU cache alone, as V0's did; with tiers a block could be both swapped and loaded.", nameof(cache));
        _cache = cache;
        _cost = cost;
        _options = options;
    }

    /// <summary>Simulated time, in milliseconds.</summary>
    public double ClockMs { get; private set; }

    /// <summary>Called after every step, in order.</summary>
    public Action<StepRecord>? OnStep { get; init; }

    /// <summary>Blocks of swap space in use now.</summary>
    public int SwapBlocksUsed => _swapUsed;

    /// <summary>Runs requests, given in arrival order, until every one has finished. Returns them.</summary>
    public IReadOnlyList<SimRequest> Run(IEnumerable<SimRequest> requests) => Run(requests, []);

    /// <summary>
    /// Runs requests, given in arrival order, until every one has finished or been cancelled. Returns them.
    /// A cancellation takes effect at the start of the first step at or after its time, after the arrivals due by
    /// then, as vLLM's finish_requests runs between steps. Its request leaves whichever queue it is in; a running
    /// request's blocks go back with the full ones it computed kept cached, as vLLM frees an aborted request's
    /// blocks into the prefix cache, and a swapped one's swap space is freed. A cancellation for a request that has
    /// finished or was already cancelled is skipped, as in vLLM. A cancellation naming a request not in the run, with a
    /// time that isn't finite, or before its request arrives (a client can't cancel what it hasn't sent) throws
    /// ArgumentException before anything runs. The request records the time the cancellation took effect.
    /// </summary>
    public IReadOnlyList<SimRequest> Run(IEnumerable<SimRequest> requests, IEnumerable<Cancellation> cancellations)
    {
        ArgumentNullException.ThrowIfNull(requests);
        ArgumentNullException.ThrowIfNull(cancellations);
        var all = requests.ToList();
        for (int i = 0; i < all.Count; i++)
        {
            if (all[i].BlockSize != _cache.BlockSize)
                throw new ArgumentException($"Request {all[i].Id} uses blocks of {all[i].BlockSize}; the cache uses {_cache.BlockSize}.", nameof(requests));
            if (i > 0 && all[i].ArrivalMs < all[i - 1].ArrivalMs)
                throw new ArgumentException("Requests must be given in arrival order.", nameof(requests));
            // At most prompt plus output minus one tokens get KV, in this many blocks.
            int most = all[i].BlocksFor(all[i].PromptTokens + all[i].OutputTokens - 1);
            bool canRecompute = _options.Preemption != PreemptionMode.None;
            if (canRecompute && most > _cache.Capacity)
                throw new ArgumentException($"Request {all[i].Id} needs up to {most} blocks; the cache has {_cache.Capacity}.", nameof(requests));
            // Without chunking a returning request may have to compute everything it holds in one step.
            int longest = all[i].PromptTokens + all[i].OutputTokens - 1;
            if (canRecompute && !_options.ChunkedPrefill && longest > _options.TokenBudget)
                throw new ArgumentException($"Request {all[i].Id} may need {longest} tokens in one step; the budget is {_options.TokenBudget}.", nameof(requests));
        }

        var byId = all.ToDictionary(r => r.Id);
        var cancels = cancellations.OrderBy(c => c.AtMs).ToList();
        foreach (var c in cancels)
        {
            if (!byId.TryGetValue(c.RequestId, out var r))
                throw new ArgumentException($"A cancellation names request {c.RequestId}, which isn't in the run.", nameof(cancellations));
            if (!double.IsFinite(c.AtMs) || c.AtMs < r.ArrivalMs)
                throw new ArgumentException($"Request {r.Id} arrives at {r.ArrivalMs} ms and can't be cancelled at {c.AtMs} ms.", nameof(cancellations));
        }

        int next = 0, nextCancel = 0;
        while (next < all.Count || _waiting.Count > 0 || _running.Count > 0 || _swapped.Count > 0)
        {
            while (next < all.Count && all[next].ArrivalMs <= ClockMs)
                _waiting.Add(all[next++]);
            while (nextCancel < cancels.Count && cancels[nextCancel].AtMs <= ClockMs)
                Cancel(byId[cancels[nextCancel++].RequestId]);

            if (_running.Count == 0 && _waiting.Count == 0 && _swapped.Count == 0)
            {
                if (next == all.Count)
                    break;
                if (all[next].ArrivalMs <= ClockMs)
                    throw new InvalidOperationException("An arrival due now was not queued; the clock would not move.");
                ClockMs = all[next].ArrivalMs;
                continue;
            }

            if (Step())
                continue;

            // Nothing could run. A later arrival may still run, or a cancellation free blocks, so wait for whichever
            // comes first. With neither left this is stuck.
            double wake = Math.Min(
                next < all.Count ? all[next].ArrivalMs : double.PositiveInfinity,
                nextCancel < cancels.Count ? cancels[nextCancel].AtMs : double.PositiveInfinity);
            if (double.IsPositiveInfinity(wake))
                throw new InvalidOperationException(
                    $"At {ClockMs} ms no request can make progress: {_running.Count} running, {_waiting.Count} waiting, {_swapped.Count} swapped.");
            ClockMs = Math.Max(ClockMs, wake);
        }
        return all;
    }

    /// <summary>Blocks evicted from the GPU into a CPU tier so far; 0 without tiers.</summary>
    private long MovedDown => (_cache as TieredCache)?.Tiers.MovedToCpu ?? 0;

    /// <summary>One step. False if nothing was computed or copied.</summary>
    private bool Step()
    {
        int budget = _options.TokenBudget;
        var scheduled = new List<(SimRequest Request, int Tokens)>();
        long context = 0;
        int copies = 0;
        long movedDownBefore = MovedDown;

        int waitedForBlocks = 0;
        int preempted = 0, swappedOut = 0, swappedIn = 0;
        for (int i = 0; i < _running.Count; i++)
        {
            var r = _running[i];
            int tokens = r.TokensToCompute;
            if (_options.ChunkedPrefill)
            {
                if (budget == 0)
                    break;
                tokens = Math.Min(tokens, budget);
            }
            else if (tokens > budget)
            {
                continue;
            }
            int more = r.BlocksFor(r.ComputedTokens + tokens) - _held[r.Id];
            if (more > 0 && !_cache.TryGrow(r.Id, more))
            {
                if (_options.Preemption == PreemptionMode.None)
                {
                    waitedForBlocks++;
                    continue;
                }
                // The latest running request goes, until the blocks are found or this request was the latest.
                // Requests before this one were scheduled already, and the latest always comes after it.
                SimRequest victim;
                do
                {
                    victim = _running[^1];
                    int held = _held[victim.Id];
                    if (_options.Preemption == PreemptionMode.Swap && _swapUsed + held <= _options.SwapBlocks)
                    {
                        SwapOut(victim, held);
                        copies += held;
                        swappedOut++;
                    }
                    else
                    {
                        Preempt(victim);
                    }
                    preempted++;
                }
                while (victim != r && !_cache.TryGrow(r.Id, more));
                if (victim == r)
                    break;
            }
            _held[r.Id] += more;
            budget -= tokens;
            context += r.ComputedTokens;
            scheduled.Add((r, tokens));
        }

        // Swapped requests are tried before new ones, as in vLLM V0 with chunked prefill ("3. schedule swapped
        // request. 4. schedule new prefill"), and none in a step that pre-empted ("If preemption happens, it means
        // we don't have space for swap-in"). Each copies back the blocks
        // the GPU no longer has, reuses the ones it still has, and takes new blocks for what it computes now.
        while (waitedForBlocks == 0 && preempted == 0 && _swapped.Count > 0 && _running.Count < _options.MaxRunning)
        {
            var r = _swapped[0];
            int held = r.PromptTokens + r.GeneratedTokens;
            IReadOnlyList<ulong> keys = r.BlockKeys(r.MostFullBlocks);
            int onGpu = _cache.Lookup(keys).OnGpu;
            if (onGpu * r.BlockSize >= held)
            {
                keys = keys.Take((held - 1) / r.BlockSize).ToArray();
                onGpu = _cache.Lookup(keys).OnGpu;
            }
            // The GPU may hold more of the request than it swapped out: another request with the same prompt may
            // have computed it since. Those blocks are reused, and only blocks the GPU lacks are copied back.
            int ready = Math.Max(r.ComputedTokens, onGpu * r.BlockSize);
            int copyBack = onGpu * r.BlockSize >= r.ComputedTokens ? 0 : r.BlocksFor(r.ComputedTokens) - onGpu;
            int tokens = held - ready;
            if (_options.ChunkedPrefill)
                tokens = Math.Min(tokens, budget);
            if (tokens == 0 || tokens > budget)
                break;
            int blocks = r.BlocksFor(ready + tokens);
            if (_cache.TryStart(r.Id, keys, blocks - onGpu) is null)
                break;

            _swapped.RemoveAt(0);
            _swapUsed -= r.BlocksFor(r.ComputedTokens);
            _running.Add(r);
            _held[r.Id] = blocks;
            r.State = RequestState.Running;
            r.ComputedTokens = ready;
            budget -= tokens;
            context += ready;
            copies += copyBack;
            swappedIn++;
            scheduled.Add((r, tokens));
        }

        while (waitedForBlocks == 0 && preempted == 0 && _waiting.Count > 0 && _running.Count < _options.MaxRunning)
        {
            var r = _waiting[0];
            // A returning request holds its prompt and the tokens it wrote. With recompute its keys run on past the
            // prompt, so the blocks it filled can be found, and blocks it fills from now on are cached.
            int held = r.PromptTokens + r.GeneratedTokens;
            IReadOnlyList<ulong> keys = _options.Preemption != PreemptionMode.None ? r.BlockKeys(r.MostFullBlocks) : r.PromptKeys;
            var found = _cache.Lookup(keys);
            if ((found.OnGpu + found.Loadable) * r.BlockSize >= held)
            {
                // Found whole. Leave the last key out so at least the last block is computed. The blocks after it
                // are then private, so if this request is pre-empted again those can't be found.
                keys = keys.Take((held - 1) / r.BlockSize).ToArray();
                found = _cache.Lookup(keys);
            }
            int ready = (found.OnGpu + found.Loadable) * r.BlockSize;
            int tokens = held - ready;
            if (_options.ChunkedPrefill)
                tokens = Math.Min(tokens, budget);
            if (tokens == 0 || tokens > budget)
                break;

            int blocks = r.BlocksFor(ready + tokens);
            if (_cache.TryStart(r.Id, keys, blocks - found.OnGpu) is null)
                break;

            r.NoteStart(ready);
            _waiting.RemoveAt(0);
            _running.Add(r);
            _held[r.Id] = blocks;
            r.State = RequestState.Running;
            r.ComputedTokens = ready;
            budget -= tokens;
            context += ready;
            copies += found.Loadable;
            scheduled.Add((r, tokens));
        }

        if (_options.ChargeMovesDown)
            copies += (int)(MovedDown - movedDownBefore);

        int batched = _options.TokenBudget - budget;
        // A pre-emption changed the state even if nothing ran. (Not reached in practice: a request alone always
        // fits, so one that pre-empts itself comes after a request that was scheduled.)
        if (batched == 0 && copies == 0)
            return preempted > 0;

        long pairs = scheduled.Sum(s => CostModel.AttentionPairs(s.Tokens, s.Request.ComputedTokens));
        double start = ClockMs;
        ClockMs += _cost.StepMs(batched, context, copies, _cache.BlockSize, pairs);
        OnStep?.Invoke(new StepRecord(
            _step++, start, ClockMs, batched, context, copies, _running.Count, _waiting.Count, waitedForBlocks, preempted, swappedOut, swappedIn,
            pairs));

        foreach (var (r, tokens) in scheduled)
        {
            r.AddComputed(tokens);
            if (r.TokensToCompute > 0)
                continue;
            r.WriteToken(ClockMs);
            if (!r.IsDone)
                continue;
            r.FinishMs = ClockMs;
            r.State = RequestState.Finished;
            _cache.Release(r.Id);
            _held.Remove(r.Id);
            _running.Remove(r);
        }
        return true;
    }

    private void Cancel(SimRequest r)
    {
        switch (r.State)
        {
            case RequestState.Waiting:
                _waiting.Remove(r);
                break;
            case RequestState.Running:
                _cache.Release(r.Id, r.ComputedTokens / r.BlockSize);
                _held.Remove(r.Id);
                _running.Remove(r);
                break;
            case RequestState.Swapped:
                _swapped.Remove(r);
                _swapUsed -= r.BlocksFor(r.ComputedTokens);
                break;
            default:
                return;
        }
        r.Cancel(ClockMs);
    }

    /// <summary>
    /// A recompute pre-emption, as vLLM's _preempt_request: the blocks go back, keeping only the full ones cached,
    /// and the request goes to the front of the waiting queue ("prepend_request") with nothing computed.
    /// </summary>
    private void Preempt(SimRequest r)
    {
        _cache.Release(r.Id, r.ComputedTokens / r.BlockSize);
        _held.Remove(r.Id);
        _running.Remove(r);
        r.PreemptForRecompute();
        _waiting.Insert(0, r);
    }

    /// <summary>
    /// A swap pre-emption, as vLLM V0's: every block the request holds is copied to CPU memory, and the GPU blocks
    /// are released, keeping the full ones cached, so on return the ones still there need no copy. The request
    /// waits at the back of the swapped queue, as V0's "self.swapped.extend(running_scheduled.swapped_out)".
    /// </summary>
    private void SwapOut(SimRequest r, int held)
    {
        _cache.Release(r.Id, r.ComputedTokens / r.BlockSize);
        _held.Remove(r.Id);
        _running.Remove(r);
        r.PreemptForSwap();
        _swapped.Add(r);
        _swapUsed += held;
    }
}
