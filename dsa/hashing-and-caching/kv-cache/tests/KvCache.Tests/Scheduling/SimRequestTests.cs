using KvCache.Scheduling;
using KvCache.Traces;

namespace KvCache.Tests.Scheduling;

public class SimRequestTests
{
    private static TraceRequest Trace(int input, int output, params ulong[] keys) =>
        new(42, keys, input - keys.Length * 512 + output, input, output);

    [Fact]
    public void A_trace_request_becomes_a_waiting_request_with_nothing_computed()
    {
        var r = SimRequest.From(7, Trace(1100, 9, 1, 2), blockSize: 512);

        Assert.Equal((7L, 42L), (r.Id, r.ArrivalMs));
        Assert.Equal([1UL, 2UL], r.PromptKeys);
        Assert.Equal((1100, 9), (r.PromptTokens, r.OutputTokens));
        Assert.Equal(RequestState.Waiting, r.State);
        Assert.Equal((0, 0, 0), (r.ComputedTokens, r.GeneratedTokens, r.Preemptions));
        Assert.Null(r.FirstTokenMs);
        Assert.Null(r.FinishMs);
    }

    [Fact]
    public void Tokens_to_compute_cover_the_prompt_and_what_has_been_generated()
    {
        var r = SimRequest.From(0, Trace(1100, 9, 1, 2), blockSize: 512);
        Assert.Equal(1100, r.TokensToCompute);

        r.ComputedTokens = 1100;
        r.GeneratedTokens = 1;
        Assert.Equal(1, r.TokensToCompute);

        // After a recompute pre-emption, the prompt and the tokens written so far are computed again.
        r.ComputedTokens = 0;
        r.GeneratedTokens = 4;
        Assert.Equal(1104, r.TokensToCompute);
    }

    [Fact]
    public void Blocks_needed_count_every_token_held_so_far()
    {
        var r = SimRequest.From(0, Trace(1100, 9, 1, 2), blockSize: 512);

        Assert.Equal(0, r.BlocksFor(0));
        Assert.Equal(1, r.BlocksFor(1));
        Assert.Equal(1, r.BlocksFor(512));
        Assert.Equal(3, r.BlocksFor(1100));
        Assert.Equal(3, r.BlocksFor(1536));
        Assert.Equal(4, r.BlocksFor(1537));
    }

    [Fact]
    public void A_request_is_done_when_every_output_token_is_written()
    {
        var r = SimRequest.From(0, Trace(512, 2, 5), blockSize: 512);
        Assert.False(r.IsDone);
        r.GeneratedTokens = 2;
        Assert.True(r.IsDone);
    }

    [Fact]
    public void Counts_that_cannot_happen_are_refused()
    {
        var r = SimRequest.From(0, Trace(1100, 9, 1, 2), blockSize: 512);

        Assert.Throws<InvalidOperationException>(() => r.ComputedTokens = 1101);
        Assert.Throws<InvalidOperationException>(() => r.ComputedTokens = -1);
        Assert.Throws<InvalidOperationException>(() => r.GeneratedTokens = 10);
        Assert.Throws<InvalidOperationException>(() => r.GeneratedTokens = -1);

        r.GeneratedTokens = 9;
        r.ComputedTokens = 1109;
        Assert.Equal(0, r.TokensToCompute);
    }

    [Fact]
    public void A_trace_request_that_does_not_add_up_is_refused()
    {
        // Output larger than the tokens outside full blocks.
        var bad = new TraceRequest(0, [1UL], PrivateTokens: 3, InputTokens: 512, OutputTokens: 5);
        Assert.Throws<ArgumentException>(() => SimRequest.From(0, bad, 512));

        // Private tokens that aren't the prompt's partial block (88) plus the output (5), though the output fits.
        var tail = new TraceRequest(0, [1UL], PrivateTokens: 100, InputTokens: 600, OutputTokens: 5);
        Assert.Throws<ArgumentException>(() => SimRequest.From(0, tail, 512));

        // Keys must match the prompt's full blocks.
        var keys = new TraceRequest(0, [1UL, 2UL], PrivateTokens: 10, InputTokens: 600, OutputTokens: 0);
        Assert.Throws<ArgumentException>(() => SimRequest.From(0, keys, 512));

        // Each adds up, so only the at-least-one-token check can catch it.
        var noOutput = new TraceRequest(0, [], PrivateTokens: 3, InputTokens: 3, OutputTokens: 0);
        Assert.Throws<ArgumentException>(() => SimRequest.From(0, noOutput, 512));
        var noPrompt = new TraceRequest(0, [], PrivateTokens: 4, InputTokens: 0, OutputTokens: 4);
        Assert.Throws<ArgumentException>(() => SimRequest.From(0, noPrompt, 512));
        Assert.Throws<ArgumentNullException>(() => SimRequest.From(0, null!, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => SimRequest.From(0, Trace(512, 1, 5), 0));
    }
}
