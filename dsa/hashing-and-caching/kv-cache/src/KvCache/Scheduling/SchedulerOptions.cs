namespace KvCache.Scheduling;

/// <summary>
/// The scheduler's limits, as in vLLM. <see cref="TokenBudget"/> is max_num_batched_tokens, the most tokens
/// computed in one step. <see cref="MaxRunning"/> is max_num_seqs, the most requests running at once.
/// </summary>
public sealed record SchedulerOptions
{
    public SchedulerOptions(int tokenBudget, int maxRunning)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokenBudget);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxRunning);
        TokenBudget = tokenBudget;
        MaxRunning = maxRunning;
    }

    public int TokenBudget { get; }

    public int MaxRunning { get; }
}

/// <summary>
/// One step of a run. <see cref="ContextTokens"/> is the earlier context whose KV the step read, summed over the
/// requests it computed. <see cref="Running"/> and <see cref="Waiting"/> are counted after admissions, before any
/// request finished. <see cref="WaitedForBlocks"/> counts running requests that couldn't get a block this step.
/// </summary>
public readonly record struct StepRecord(
    long Step, double StartMs, double EndMs, int BatchedTokens, long ContextTokens, int BlocksCopied, int Running, int Waiting,
    int WaitedForBlocks);
