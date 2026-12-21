using KvCache.Traces;

namespace KvCache.Scheduling;

/// <summary>Where a request is in the scheduler. A pre-empted request goes back to waiting.</summary>
public enum RequestState { Waiting, Running, Finished, Cancelled }

/// <summary>
/// One request as the scheduler sees it. As in vLLM V1 there is no prefill or decode phase. The request holds
/// <see cref="PromptTokens"/> plus the <see cref="GeneratedTokens"/> written so far, and each step computes some of
/// the tokens not yet computed. A recompute pre-emption sets <see cref="ComputedTokens"/> back to 0.
/// The scheduler owns the state. This class checks that each change keeps the counts possible, so a scheduler
/// bug fails loudly instead of giving wrong numbers.
/// <para>
/// Only the prompt's full blocks have keys, from the trace. Blocks the request writes into have none yet.
/// vLLM also caches an output block once it is full, which lets a pre-empted request find its own output blocks
/// again. Whether to model that is decided with the pre-emption PR.
/// </para>
/// </summary>
public sealed class SimRequest
{
    private SimRequest(long id, long arrivalMs, ulong[] promptKeys, int promptTokens, int outputTokens, int blockSize)
    {
        Id = id;
        ArrivalMs = arrivalMs;
        PromptKeys = promptKeys;
        PromptTokens = promptTokens;
        OutputTokens = outputTokens;
        BlockSize = blockSize;
    }

    public long Id { get; }

    /// <summary>Arrival time from the trace, in milliseconds.</summary>
    public long ArrivalMs { get; }

    /// <summary>Keys of the prompt's full blocks, in order.</summary>
    public IReadOnlyList<ulong> PromptKeys { get; }

    public int PromptTokens { get; }

    /// <summary>Tokens the request writes before it finishes.</summary>
    public int OutputTokens { get; }

    public int BlockSize { get; }

    public RequestState State { get; set; } = RequestState.Waiting;

    /// <summary>Tokens whose KV is on the GPU now, whether computed, reused from the cache or loaded from a lower tier.</summary>
    public int ComputedTokens
    {
        get => _computed;
        set
        {
            if (value < 0 || value > PromptTokens + GeneratedTokens)
                throw new InvalidOperationException($"Request {Id} can't have {value} computed tokens out of {PromptTokens + GeneratedTokens}.");
            _computed = value;
        }
    }

    public int GeneratedTokens
    {
        get => _generated;
        set
        {
            if (value < 0 || value > OutputTokens)
                throw new InvalidOperationException($"Request {Id} can't have {value} generated tokens out of {OutputTokens}.");
            _generated = value;
        }
    }

    private int _computed;
    private int _generated;

    public int Preemptions { get; set; }

    /// <summary>Simulated time the first output token was written, in milliseconds.</summary>
    public double? FirstTokenMs { get; set; }

    public double? FinishMs { get; set; }

    /// <summary>Tokens held so far whose KV isn't on the GPU yet.</summary>
    public int TokensToCompute => PromptTokens + GeneratedTokens - ComputedTokens;

    public bool IsDone => GeneratedTokens >= OutputTokens;

    /// <summary>Blocks needed to hold this many tokens of this request.</summary>
    public int BlocksFor(int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(tokens);
        return (int)(((long)tokens + BlockSize - 1) / BlockSize);
    }

    /// <summary>
    /// Builds a waiting request from a trace line. The prompt and the output must each have at least one token, as
    /// vLLM requires. There must be one key per full prompt block, and the private tokens must be the prompt's
    /// partial block plus the output.
    /// </summary>
    public static SimRequest From(long id, TraceRequest trace, int blockSize)
    {
        ArgumentNullException.ThrowIfNull(trace);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        if (trace.InputTokens < 1 || trace.OutputTokens < 1)
            throw new ArgumentException("The prompt and the output need at least one token each.", nameof(trace));
        if (trace.FullBlockKeys.Count != trace.InputTokens / blockSize)
            throw new ArgumentException($"{trace.FullBlockKeys.Count} keys for {trace.InputTokens} prompt tokens; expected one per full block of {blockSize}.", nameof(trace));
        int promptTail = trace.PrivateTokens - trace.OutputTokens;
        if (promptTail != trace.InputTokens - trace.FullBlockKeys.Count * blockSize)
            throw new ArgumentException("Private tokens must be the prompt's partial block plus the output.", nameof(trace));
        return new SimRequest(id, trace.TimestampMs, trace.FullBlockKeys.ToArray(), trace.InputTokens, trace.OutputTokens, blockSize);
    }
}
