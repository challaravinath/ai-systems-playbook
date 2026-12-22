using KvCache.Blocks;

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
/// <item>The clock moves on by the cost model's time for the step.</item>
/// <item>A request whose computed tokens caught up writes one output token. One that has written all its output
/// finishes and gives its blocks back.</item>
/// </list>
/// Without chunked prefill a whole prompt must fit in one step's budget. A running request that can't get its
/// blocks waits. In a step where one waited, no new request is admitted, as vLLM admits none in a step where
/// memory ran out. A run where nothing can move, once nothing is left to arrive, stops with an error.
/// Pre-emption comes next.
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
    private readonly Dictionary<long, int> _held = [];
    private long _step;

    public Scheduler(IGrowableBlockManager cache, CostModel cost, SchedulerOptions options)
    {
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(cost);
        ArgumentNullException.ThrowIfNull(options);
        _cache = cache;
        _cost = cost;
        _options = options;
    }

    /// <summary>Simulated time, in milliseconds.</summary>
    public double ClockMs { get; private set; }

    /// <summary>Called after every step, in order.</summary>
    public Action<StepRecord>? OnStep { get; init; }

    /// <summary>Runs requests, given in arrival order, until every one has finished. Returns them.</summary>
    public IReadOnlyList<SimRequest> Run(IEnumerable<SimRequest> requests)
    {
        ArgumentNullException.ThrowIfNull(requests);
        var all = requests.ToList();
        for (int i = 0; i < all.Count; i++)
        {
            if (all[i].BlockSize != _cache.BlockSize)
                throw new ArgumentException($"Request {all[i].Id} uses blocks of {all[i].BlockSize}; the cache uses {_cache.BlockSize}.", nameof(requests));
            if (i > 0 && all[i].ArrivalMs < all[i - 1].ArrivalMs)
                throw new ArgumentException("Requests must be given in arrival order.", nameof(requests));
        }

        int next = 0;
        while (next < all.Count || _waiting.Count > 0 || _running.Count > 0)
        {
            while (next < all.Count && all[next].ArrivalMs <= ClockMs)
                _waiting.Add(all[next++]);

            if (_running.Count == 0 && _waiting.Count == 0)
            {
                if (all[next].ArrivalMs <= ClockMs)
                    throw new InvalidOperationException("An arrival due now was not queued; the clock would not move.");
                ClockMs = all[next].ArrivalMs;
                continue;
            }

            if (Step())
                continue;

            // Nothing could run. A later arrival may still run, so wait for it. With nothing left to arrive this is stuck.
            if (next == all.Count)
                throw new InvalidOperationException(
                    $"At {ClockMs} ms no request can make progress: {_running.Count} running, {_waiting.Count} waiting.");
            ClockMs = Math.Max(ClockMs, all[next].ArrivalMs);
        }
        return all;
    }

    /// <summary>One step. False if nothing was computed or copied.</summary>
    private bool Step()
    {
        int budget = _options.TokenBudget;
        var scheduled = new List<(SimRequest Request, int Tokens)>();
        long context = 0;
        int copies = 0;

        int waitedForBlocks = 0;
        foreach (var r in _running)
        {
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
                waitedForBlocks++;
                continue;
            }
            _held[r.Id] += more;
            budget -= tokens;
            context += r.ComputedTokens;
            scheduled.Add((r, tokens));
        }

        while (waitedForBlocks == 0 && _waiting.Count > 0 && _running.Count < _options.MaxRunning)
        {
            var r = _waiting[0];
            var keys = r.PromptKeys;
            var found = _cache.Lookup(keys);
            if ((found.OnGpu + found.Loadable) * r.BlockSize >= r.PromptTokens)
            {
                // Found whole. Leave the last key out so at least the last block is computed.
                keys = keys.Take((r.PromptTokens - 1) / r.BlockSize).ToArray();
                found = _cache.Lookup(keys);
            }
            int ready = (found.OnGpu + found.Loadable) * r.BlockSize;
            int tokens = r.PromptTokens - ready;
            if (_options.ChunkedPrefill)
                tokens = Math.Min(tokens, budget);
            if (tokens == 0 || tokens > budget)
                break;

            int blocks = r.BlocksFor(ready + tokens);
            if (_cache.TryStart(r.Id, keys, blocks - found.OnGpu) is null)
                break;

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

        int batched = _options.TokenBudget - budget;
        if (batched == 0 && copies == 0)
            return false;

        double start = ClockMs;
        ClockMs += _cost.StepMs(batched, context, copies, _cache.BlockSize);
        OnStep?.Invoke(new StepRecord(_step++, start, ClockMs, batched, context, copies, _running.Count, _waiting.Count, waitedForBlocks));

        foreach (var (r, tokens) in scheduled)
        {
            r.ComputedTokens += tokens;
            if (r.TokensToCompute > 0)
                continue;
            r.GeneratedTokens++;
            r.FirstTokenMs ??= ClockMs;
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
}
