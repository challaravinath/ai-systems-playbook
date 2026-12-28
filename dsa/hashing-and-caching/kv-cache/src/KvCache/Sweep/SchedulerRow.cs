namespace KvCache.Sweep;

/// <summary>
/// One run of the Part B sweep, as numbers. Times are in milliseconds of the simulated clock and describe one
/// simulated GPU replaying the trace at <see cref="Speed"/> times its recorded speed, never the system the trace was
/// recorded on. Latencies are over finished requests, as vLLM's benchmark counts them; percentiles are the 99th.
/// <see cref="TtftGrowth"/> is <see cref="Scheduling.BaseSpeed.TtftGrowth"/> against the reference case's queue-free
/// waits (recompute, LRU, the whole GPU): in the worst quarter of the trace, how many times its wait there the median
/// request waited. For other cases that counts every slowdown against the reference, not queueing alone: a smaller
/// GPU or another policy computes more of each prompt even with no queue.
/// <see cref="FoundAtFirstStart"/> is the prompt tokens requests found cached when they first started, summed: the
/// run's measure of sharing between requests, the same however pressure is met.
/// Cache counts are in blocks. <see cref="HitBlocks"/> were found on the GPU at any admission, a request's first or
/// its return after a pre-emption (by recompute or by swap-in), when it can find its own earlier blocks: so they mix
/// sharing between requests with a request getting back what it lost, and aren't a measure of sharing to compare
/// across ways of meeting pressure. With a CPU tier they are GPU hits only; <see cref="LoadedFromCpu"/>
/// were moved up from CPU memory, <see cref="MovedToCpu"/> went down to it, <see cref="DroppedFromCpu"/> were pushed
/// out of it and forgotten (the sweep has no disk tier), and <see cref="CopiesDropped"/> were lower-tier copies
/// thrown away because the key was computed again.
/// <see cref="PeakHeld"/> is the most GPU blocks running requests held at once. Below <see cref="GpuBlocks"/>, they never
/// filled the GPU, but its size can still have cost reuse: blocks kept for later requests aren't held, and are evicted.
/// <see cref="RecomputedTokens"/> are tokens a request computed again after losing them to a recompute pre-emption.
/// </summary>
public sealed record SchedulerRow(
    SchedulerCase Case,
    int GpuBlocks,
    double BaseSpeed,
    double Speed,
    int Requests,
    int SkippedForBlocks,
    int SkippedForBudget,
    int Completed,
    double DurationMs,
    double RequestsPerSecond,
    double OutputTokensPerSecond,
    double TtftMeanMs,
    double TtftMedianMs,
    double TtftP99Ms,
    double TpotMeanMs,
    double TpotP99Ms,
    double ItlP99Ms,
    double E2eMeanMs,
    double E2eP99Ms,
    double TtftGrowth,
    int Preemptions,
    int SwappedOut,
    int SwappedIn,
    long BlocksCopied,
    long RecomputedTokens,
    long FoundAtFirstStart,
    long HitBlocks,
    long MissBlocks,
    long Evictions,
    int PeakHeld,
    long LoadedFromCpu,
    long MovedToCpu,
    long DroppedFromCpu,
    long CopiesDropped);
