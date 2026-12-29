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

    /// <summary>
    /// The latest running request is swapped out, as in vLLM V0's swap mode: its blocks are copied to CPU memory
    /// (<see cref="SchedulerOptions.SwapBlocks"/>) and back when it resumes, with nothing to compute again. V0
    /// stops the whole engine when swap space runs out ("Aborted due to the lack of CPU swap space"). Here the
    /// request is recomputed instead, a choice of this project.
    /// </summary>
    Swap,
}

/// <summary>
/// The scheduler's settings, as in vLLM. <see cref="TokenBudget"/> is max_num_batched_tokens, the most tokens
/// computed in one step. <see cref="MaxRunning"/> is max_num_seqs, the most requests running at once.
/// <see cref="ChunkedPrefill"/> is enable_chunked_prefill. <see cref="Preemption"/> is how memory pressure is met.
/// Chunking and pre-emption have no default here, so every run says which it uses. <see cref="SwapBlocks"/> is
/// V0's swap_space, counted in blocks instead of GiB; it defaults to 0 since only swap pre-emption uses it.
/// <see cref="ChargeMovesDown"/> is about the simulated clock, not vLLM.
/// </summary>
public sealed record SchedulerOptions
{
    public SchedulerOptions(int tokenBudget, int maxRunning, bool chunkedPrefill, PreemptionMode preemption, int swapBlocks = 0, bool chargeMovesDown = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokenBudget);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxRunning);
        ArgumentOutOfRangeException.ThrowIfNegative(swapBlocks);
        if (!Enum.IsDefined(preemption))
            throw new ArgumentOutOfRangeException(nameof(preemption), preemption, "Unknown pre-emption mode.");
        if (swapBlocks > 0 && preemption != PreemptionMode.Swap)
            throw new ArgumentException("Swap space is used only with swap pre-emption.", nameof(swapBlocks));
        TokenBudget = tokenBudget;
        MaxRunning = maxRunning;
        ChunkedPrefill = chunkedPrefill;
        Preemption = preemption;
        SwapBlocks = swapBlocks;
        ChargeMovesDown = chargeMovesDown;
    }

    public int TokenBudget { get; }

    public int MaxRunning { get; }

    /// <summary>
    /// On, a prompt longer than the budget left is read over several steps, as much as fits each time. Off, a
    /// prompt is read in one step and must fit what is left of the budget.
    /// </summary>
    public bool ChunkedPrefill { get; }

    public PreemptionMode Preemption { get; }

    /// <summary>Blocks the CPU can hold for swapped-out requests, all of them together.</summary>
    public int SwapBlocks { get; }

    /// <summary>
    /// Whether a block evicted from the GPU into a CPU tier costs its copy time. Off, the move is free, as if it
    /// always happened alongside compute; on, it costs the full copy, as a load back does. A real server falls
    /// somewhere between, so run both. Moves on to disk are never charged.
    /// </summary>
    public bool ChargeMovesDown { get; }
}

/// <summary>
/// A request cancelled from outside, as when a client disconnects: it takes effect at the start of the first step
/// at or after <see cref="AtMs"/>, as vLLM handles aborts between steps.
/// </summary>
public readonly record struct Cancellation(long RequestId, double AtMs);

/// <summary>
/// One step of a run. <see cref="ContextTokens"/> is the earlier context whose KV the step read, summed over the
/// requests it computed. <see cref="Running"/> and <see cref="Waiting"/> are counted after admissions, before any
/// request finished. <see cref="WaitedForBlocks"/> counts running requests that couldn't get a block this step,
/// without pre-emption. <see cref="Preempted"/> counts requests pre-empted this step, with it, of which
/// <see cref="SwappedOut"/> were swapped out (the rest were recomputed). <see cref="SwappedIn"/> counts swapped
/// requests that resumed. <see cref="BlocksCopied"/> includes the blocks swapped out and in,
/// and blocks evicted into a CPU tier when <see cref="SchedulerOptions.ChargeMovesDown"/> is on.
/// <see cref="AttentionPairs"/> is <see cref="CostModel.AttentionPairs"/> summed over the requests it computed.
/// </summary>
public readonly record struct StepRecord(
    long Step, double StartMs, double EndMs, int BatchedTokens, long ContextTokens, int BlocksCopied, int Running, int Waiting,
    int WaitedForBlocks, int Preempted, int SwappedOut = 0, int SwappedIn = 0, long AttentionPairs = 0);
