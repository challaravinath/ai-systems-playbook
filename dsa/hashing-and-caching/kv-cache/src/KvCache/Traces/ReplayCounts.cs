namespace KvCache.Traces;

/// <summary>
/// What a replay did with the requests. Skipped requests need more blocks than the whole GPU and never run.
/// EarlyReleases counts the times the oldest request in flight ended before the window forced it to, because the
/// next request's blocks (counted with no sharing) didn't fit. Hit and miss counts are in the block manager's own stats.
/// </summary>
public sealed record ReplayCounts(long Admitted, long Skipped, long EarlyReleases);
