using KvCache.Blocks;
using KvCache.Traces;

namespace KvCache.Scheduling;

/// <summary>
/// Where a request is in the scheduler. A request pre-empted for recompute goes back to waiting; one swapped out
/// waits in the swapped queue with its KV in CPU memory.
/// </summary>
public enum RequestState { Waiting, Running, Swapped, Finished, Cancelled }

/// <summary>
/// One request as the scheduler sees it. As in vLLM V1 there is no prefill or decode phase. The request holds
/// <see cref="PromptTokens"/> plus the <see cref="GeneratedTokens"/> written so far, and each step computes some of
/// the tokens not yet computed. A recompute pre-emption sets <see cref="ComputedTokens"/> back to 0.
/// The scheduler owns the state. This class checks that each change keeps the counts possible, so a scheduler
/// bug fails loudly instead of giving wrong numbers.
/// <para>
/// The prompt's full blocks have keys from the trace. vLLM also caches a block the request writes into once it
/// is full, so a pre-empted request finds its own blocks again when it comes back. The trace has no output
/// tokens to hash, so <see cref="BlockKeys"/> makes those keys: each is chained from the block before it, as vLLM
/// chains a block's hash from its parent's, with the request's id and the block's number in place of tokens. Only
/// this request ever looks them up. The block holding the prompt's last tokens and the first output tokens gets
/// one of these keys too, since in vLLM its hash covers output tokens.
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

    /// <summary>Where the request is. A cancelled request stays cancelled.</summary>
    public RequestState State
    {
        get => _state;
        set
        {
            ThrowIfCancelled();
            _state = value;
        }
    }

    /// <summary>
    /// Tokens whose KV is on the GPU now, whether computed, reused from the cache or loaded from a lower tier. After a
    /// cancellation it is what the request had computed when cancelled; its blocks are gone by then.
    /// </summary>
    public int ComputedTokens
    {
        get => _computed;
        set
        {
            ThrowIfCancelled();
            if (value < 0 || value > PromptTokens + GeneratedTokens)
                throw new InvalidOperationException($"Request {Id} can't have {value} computed tokens out of {PromptTokens + GeneratedTokens}.");
            _computed = value;
            _mostHeld = Math.Max(_mostHeld, value);
        }
    }

    /// <summary>Output tokens written so far. Only <see cref="WriteToken"/> changes it, with its time.</summary>
    public int GeneratedTokens => _generated;

    private RequestState _state = RequestState.Waiting;
    private int _computed;
    private int _generated;
    private int _mostHeld;
    private readonly List<double> _tokenTimes = [];

    // A cancelled request is out of every queue; one the scheduler still moves is a bug.
    private void ThrowIfCancelled()
    {
        if (_state == RequestState.Cancelled)
            throw new InvalidOperationException($"Request {Id} was cancelled.");
    }

    /// <summary>Times the request was pre-empted, by recompute or by swap.</summary>
    public int Preemptions { get; private set; }

    /// <summary>Of those, the times it was swapped out.</summary>
    public int SwapOuts { get; private set; }

    /// <summary>
    /// Prompt tokens found cached when the request first started, on the GPU or loadable from a lower tier: what it
    /// didn't have to compute because other requests had. Null until it starts. A request coming back after a
    /// pre-emption, by recompute or by swap-in, can find its own earlier blocks, which the GPU counts as hits; those
    /// returns aren't counted here, so summed over a run this measures sharing between requests the same way however
    /// pressure is met. Blocks are keyed when they are taken, so a start can find blocks another request is computing
    /// in the same step, as vLLM V1 caches blocks that will be full after the step. A request cancelled before it
    /// ever started stays null.
    /// </summary>
    public int? FoundAtFirstStart { get; private set; }

    /// <summary>
    /// Notes the tokens found as a waiting request starts; kept from the first start only. Found tokens are whole
    /// blocks and short of what the request holds, since at least its last token is always computed.
    /// </summary>
    public void NoteStart(int foundTokens)
    {
        if (State != RequestState.Waiting)
            throw new InvalidOperationException($"Request {Id} is {State}, not waiting.");
        if (foundTokens < 0 || foundTokens >= PromptTokens + GeneratedTokens || foundTokens % BlockSize != 0)
            throw new ArgumentOutOfRangeException(nameof(foundTokens), foundTokens,
                $"Found tokens are whole blocks of {BlockSize}, fewer than the {PromptTokens + GeneratedTokens} held.");
        FoundAtFirstStart ??= foundTokens;
    }

    /// <summary>Simulated time the first output token was written, in milliseconds.</summary>
    public double? FirstTokenMs { get; private set; }

    /// <summary>Simulated time each output token was written, in order, in milliseconds.</summary>
    public IReadOnlyList<double> TokenTimesMs => _tokenTimes;

    /// <summary>
    /// Tokens computed again after this request had them on the GPU, computed or reused, and lost them to a
    /// recompute pre-emption.
    /// </summary>
    public int RecomputedTokens { get; private set; }

    public double? FinishMs { get; set; }

    /// <summary>Simulated time the request was cancelled, in milliseconds, if it was.</summary>
    public double? CancelledMs { get; private set; }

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
    /// Keys of the request's first <paramref name="blocks"/> blocks: the prompt's keys, then made keys for the
    /// blocks after them. Only blocks that can ever be full get a key. KV is never computed for the last token
    /// written, as in vLLM, so at most prompt plus output minus one tokens have KV, and the most is
    /// <see cref="MostFullBlocks"/>. A new array each call.
    /// </summary>
    public ulong[] BlockKeys(int blocks)
    {
        int most = MostFullBlocks;
        ArgumentOutOfRangeException.ThrowIfNegative(blocks);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(blocks, most);
        var keys = new ulong[blocks];
        ulong parent = PromptKeys.Count > 0 ? PromptKeys[^1] : BlockHash.Root();
        for (int i = 0; i < blocks; i++)
        {
            if (i < PromptKeys.Count)
            {
                keys[i] = PromptKeys[i];
                continue;
            }
            parent = BlockHash.Chain(parent, [(int)Id, (int)(Id >> 32), i]);
            keys[i] = parent;
        }
        return keys;
    }

    /// <summary>Blocks that can ever be full: (prompt + output - 1) / block size.</summary>
    public int MostFullBlocks => (int)(((long)PromptTokens + OutputTokens - 1) / BlockSize);

    /// <summary>
    /// A recompute pre-emption, as vLLM's: the request goes back to waiting with nothing computed and keeps the
    /// tokens it has written, which it computes again with its prompt. Only a running request can be pre-empted.
    /// </summary>
    public void PreemptForRecompute()
    {
        if (State != RequestState.Running)
            throw new InvalidOperationException($"Request {Id} is {State}, not running.");
        State = RequestState.Waiting;
        ComputedTokens = 0;
        Preemptions++;
    }

    /// <summary>
    /// A swap pre-emption, as vLLM V0's: the request's KV is copied to CPU memory and the request waits in the
    /// swapped queue, with everything it computed kept. Only a running request can be swapped out.
    /// </summary>
    public void PreemptForSwap()
    {
        if (State != RequestState.Running)
            throw new InvalidOperationException($"Request {Id} is {State}, not running.");
        State = RequestState.Swapped;
        Preemptions++;
        SwapOuts++;
    }

    /// <summary>
    /// Writes the next output token at this time: counts it, records the time, and the first token's time. Only a
    /// running request with everything it holds computed can write one. Times can't go back, nor come before the
    /// request arrived.
    /// </summary>
    public void WriteToken(double atMs)
    {
        if (State != RequestState.Running || TokensToCompute != 0)
            throw new InvalidOperationException($"Request {Id} is {State} with {TokensToCompute} tokens to compute; it can't write a token.");
        if (_generated == OutputTokens)
            throw new InvalidOperationException($"Request {Id} has written all {OutputTokens} tokens.");
        double earliest = _tokenTimes.Count > 0 ? _tokenTimes[^1] : ArrivalMs;
        if (!double.IsFinite(atMs) || atMs < earliest)
            throw new ArgumentOutOfRangeException(nameof(atMs), atMs, $"Request {Id} can't write a token before {earliest} ms.");
        _generated++;
        FirstTokenMs ??= atMs;
        _tokenTimes.Add(atMs);
    }

    /// <summary>
    /// Adds tokens computed in a step. Those below the most the request has held are computed again after a
    /// recompute pre-emption, and counted in <see cref="RecomputedTokens"/>.
    /// </summary>
    public void AddComputed(int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(tokens);
        int before = _computed, mostHeld = _mostHeld;
        ComputedTokens = before + tokens;
        // Computed tokens never pass the most held, so this is never negative.
        RecomputedTokens += Math.Min(before + tokens, mostHeld) - before;
    }

    /// <summary>
    /// A cancellation, as vLLM's finish_requests with FINISHED_ABORTED ("the API server can abort a request when the
    /// client disconnects"). The request keeps what it computed and wrote, for counting (TokensToCompute then means
    /// nothing: it will never compute again), and nothing can move it after. Only a waiting, running or
    /// swapped request can be cancelled, and not before it arrived: vLLM skips an abort for a request it doesn't know
    /// or that has finished, and the scheduler skips those before calling this.
    /// </summary>
    public void Cancel(double atMs)
    {
        if (!double.IsFinite(atMs) || atMs < ArrivalMs)
            throw new ArgumentOutOfRangeException(nameof(atMs), atMs, $"Request {Id} arrives at {ArrivalMs} ms.");
        if (State is not (RequestState.Waiting or RequestState.Running or RequestState.Swapped))
            throw new InvalidOperationException($"Request {Id} is {State}; only a waiting, running or swapped request can be cancelled.");
        _state = RequestState.Cancelled;
        CancelledMs = atMs;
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
