namespace KvCache.Scheduling;

/// <summary>
/// The scheduler's settings, as in vLLM. <see cref="TokenBudget"/> is max_num_batched_tokens, the most tokens
/// computed in one step. <see cref="MaxRunning"/> is max_num_seqs, the most requests running at once.
/// <see cref="ChunkedPrefill"/> is enable_chunked_prefill. It has no default here, so every run says which it
/// uses.
/// </summary>
public sealed record SchedulerOptions
{
    public SchedulerOptions(int tokenBudget, int maxRunning, bool chunkedPrefill)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokenBudget);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxRunning);
        TokenBudget = tokenBudget;
        MaxRunning = maxRunning;
        ChunkedPrefill = chunkedPrefill;
    }

    public int TokenBudget { get; }

    public int MaxRunning { get; }

    /// <summary>
    /// On, a prompt longer than the budget left is read over several steps, as much as fits each time. Off, a
    /// prompt is read in one step and must fit what is left of the budget.
    /// </summary>
    public bool ChunkedPrefill { get; }
}

/// <summary>
/// One step of a run. <see cref="ContextTokens"/> is the earlier context whose KV the step read, summed over the
/// requests it computed. <see cref="Running"/> and <see cref="Waiting"/> are counted after admissions, before any
/// request finished. <see cref="WaitedForBlocks"/> counts running requests that couldn't get a block this step.
/// </summary>
public readonly record struct StepRecord(
    long Step, double StartMs, double EndMs, int BatchedTokens, long ContextTokens, int BlocksCopied, int Running, int Waiting,
    int WaitedForBlocks);
