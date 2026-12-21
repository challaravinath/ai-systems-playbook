namespace KvCache.Traces;

/// <summary>
/// One request from a trace, in the shape a block manager takes: the keys of its full prompt blocks, in order,
/// and the tokens that need blocks of their own (the partly filled last prompt block plus the output).
/// <see cref="OutputTokens"/> is the output part of <see cref="PrivateTokens"/>, kept apart for a scheduler,
/// which reads the prompt and writes the output in separate steps.
/// Two requests with the same keys are not Equal: record equality compares the key list by reference.
/// </summary>
public sealed record TraceRequest(long TimestampMs, IReadOnlyList<ulong> FullBlockKeys, int PrivateTokens, int InputTokens, int OutputTokens);
