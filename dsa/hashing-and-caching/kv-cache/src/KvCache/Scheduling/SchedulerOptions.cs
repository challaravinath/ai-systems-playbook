namespace KvCache.Scheduling;

/// <summary>What a running request does when it can't get the blocks it needs.</summary>
public enum PreemptionMode
{
    /// <summary>It waits and tries again next step. No request is ever pre-empted. Part A's cross-check uses this.</summary>
    None,

    /// <summary>
    /// The latest running request is pre-empted, as in vLLM V1, whose default this is: its blocks are freed, keeping
    /// only full blocks cached, and it goes back to the front of the waiting queue to compute everything again.
    /// </summary>
    Recompute,
}

/// <summary>
/// The scheduler's settings, as in vLLM. <see cref="TokenBudget"/> is max_num_batched_tokens, the most tokens
/// computed in one step. <see cref="MaxRunning"/> is max_num_seqs, the most requests running at once.
/// <see cref="ChunkedPrefill"/> is enable_chunked_prefill. <see cref="Preemption"/> is how memory pressure is met.
/// Neither has a default here, so every run says which it uses.
/// </summary>
public sealed record SchedulerOptions
{
    public SchedulerOptions(int tokenBudget, int maxRunning, bool chunkedPrefill, PreemptionMode preemption)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokenBudget);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxRunning);
        if (!Enum.IsDefined(preemption))
            throw new ArgumentOutOfRangeException(nameof(preemption), preemption, "Unknown pre-emption mode.");
        TokenBudget = tokenBudget;
        MaxRunning = maxRunning;
        ChunkedPrefill = chunkedPrefill;
        Preemption = preemption;
    }

    public int TokenBudget { get; }

    public int MaxRunning { get; }

    /// <summary>
    /// On, a prompt longer than the budget left is read over several steps, as much as fits each time. Off, a
    /// prompt is read in one step and must fit what is left of the budget.
    /// </summary>
    public bool ChunkedPrefill { get; }

    public PreemptionMode Preemption { get; }
}

/// <summary>
/// One step of a run. <see cref="ContextTokens"/> is the earlier context whose KV the step read, summed over the
/// requests it computed. <see cref="Running"/> and <see cref="Waiting"/> are counted after admissions, before any
/// request finished. <see cref="WaitedForBlocks"/> counts running requests that couldn't get a block this step,
/// without pre-emption. <see cref="Preempted"/> counts requests pre-empted this step, with it.
/// </summary>
public readonly record struct StepRecord(
    long Step, double StartMs, double EndMs, int BatchedTokens, long ContextTokens, int BlocksCopied, int Running, int Waiting,
    int WaitedForBlocks, int Preempted);
