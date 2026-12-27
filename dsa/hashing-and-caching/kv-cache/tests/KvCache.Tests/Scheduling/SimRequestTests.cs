using KvCache.Blocks;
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

    // Writes n more tokens as the scheduler does: computes what the request holds, then writes, at times after
    // arrival. The request's state is restored after.
    private static void Written(SimRequest r, int n)
    {
        var state = r.State;
        r.State = RequestState.Running;
        for (int i = 0; i < n; i++)
            Write(r, r.ArrivalMs + r.GeneratedTokens);
        r.State = state;
    }

    [Fact]
    public void Tokens_to_compute_cover_the_prompt_and_what_has_been_generated()
    {
        var r = SimRequest.From(0, Trace(1100, 9, 1, 2), blockSize: 512);
        Assert.Equal(1100, r.TokensToCompute);

        Written(r, 1);
        Assert.Equal(1, r.TokensToCompute);

        // After a recompute pre-emption, the prompt and the tokens written so far are computed again.
        Written(r, 3);
        r.ComputedTokens = 0;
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
        Written(r, 2);
        Assert.True(r.IsDone);
    }

    [Fact]
    public void Counts_that_cannot_happen_are_refused()
    {
        var r = SimRequest.From(0, Trace(1100, 9, 1, 2), blockSize: 512);

        Assert.Throws<InvalidOperationException>(() => r.ComputedTokens = 1101);
        Assert.Throws<InvalidOperationException>(() => r.ComputedTokens = -1);

        Written(r, 9);
        r.ComputedTokens = 1109;
        Assert.Equal(0, r.TokensToCompute);
        // A tenth token can't be written for an output of 9, and the refusal changes nothing.
        r.State = RequestState.Running;
        Assert.Throws<InvalidOperationException>(() => r.WriteToken(100));
        Assert.Equal((9, 9, 42.0), (r.GeneratedTokens, r.TokenTimesMs.Count, r.FirstTokenMs));
    }

    // Prompt 10 tokens in blocks of 4: keys 1 and 2 for the two full blocks, 2 tokens left. Output 7: 17 in all,
    // 16 with KV at most (the last token written never gets KV), so 4 blocks can be full.
    private static SimRequest Small(long id) =>
        SimRequest.From(id, new TraceRequest(0, [1UL, 2UL], PrivateTokens: 9, InputTokens: 10, OutputTokens: 7), blockSize: 4);

    private static ulong OutputKey(ulong parent, long id, int block) =>
        BlockHash.Chain(parent, [(int)id, (int)(id >> 32), block]);

    [Fact]
    public void Block_keys_are_the_prompt_keys_then_output_keys_chained_from_the_last_one()
    {
        var r = Small(id: 5);
        ulong k2 = OutputKey(2, 5, 2), k3 = OutputKey(k2, 5, 3);

        Assert.Equal([1UL], r.BlockKeys(1));
        Assert.Equal([1UL, 2UL], r.BlockKeys(2));
        Assert.Equal([1UL, 2UL, k2, k3], r.BlockKeys(4));
        Assert.Empty(r.BlockKeys(0));
    }

    [Fact]
    public void Output_keys_belong_to_one_request_and_never_change()
    {
        var a = Small(id: 5).BlockKeys(4);
        var again = Small(id: 5).BlockKeys(4);
        var other = Small(id: 6).BlockKeys(4);
        var far = Small(id: 5L + (1L << 32)).BlockKeys(4);

        Assert.Equal(a, again);
        Assert.Equal(a.Take(2), other.Take(2));
        Assert.Empty(a.Skip(2).Intersect(other.Skip(2)));
        Assert.Empty(a.Skip(2).Intersect(far.Skip(2)));
        Assert.Equal(4, a.Distinct().Count());
        Assert.DoesNotContain(1UL, a.Skip(2));
        Assert.DoesNotContain(2UL, a.Skip(2));
    }

    [Fact]
    public void A_prompt_shorter_than_a_block_chains_its_output_keys_from_the_root()
    {
        var r = SimRequest.From(3, new TraceRequest(0, [], PrivateTokens: 9, InputTokens: 2, OutputTokens: 7), blockSize: 4);
        ulong k0 = OutputKey(BlockHash.Root(), 3, 0);

        Assert.Equal([k0, OutputKey(k0, 3, 1)], r.BlockKeys(2));
    }

    [Fact]
    public void Block_keys_stop_at_the_blocks_that_can_ever_be_full()
    {
        var r = Small(id: 5);

        Assert.Equal(4, r.MostFullBlocks);
        Assert.Equal(4, r.BlockKeys(4).Length);
        Assert.Throws<ArgumentOutOfRangeException>(() => r.BlockKeys(5));
        Assert.Throws<ArgumentOutOfRangeException>(() => r.BlockKeys(-1));

        // Prompt 8 and output 1: the one token written never gets KV, so only the two prompt blocks fill.
        var exact = SimRequest.From(1, new TraceRequest(0, [1UL, 2UL], PrivateTokens: 1, InputTokens: 8, OutputTokens: 1), blockSize: 4);
        Assert.Equal(2, exact.MostFullBlocks);
        // Prompt 8 and output 2: 9 tokens with KV at most, still two full blocks.
        var two = SimRequest.From(1, new TraceRequest(0, [1UL, 2UL], PrivateTokens: 2, InputTokens: 8, OutputTokens: 2), blockSize: 4);
        Assert.Equal(2, two.MostFullBlocks);
        // Prompt 8 and output 4: 12 tokens fill three blocks, but only 11 get KV, so two can be full.
        var edge = SimRequest.From(1, new TraceRequest(0, [1UL, 2UL], PrivateTokens: 4, InputTokens: 8, OutputTokens: 4), blockSize: 4);
        Assert.Equal(2, edge.MostFullBlocks);
        // Prompt 8 and output 5: 12 with KV, three full blocks.
        var three = SimRequest.From(1, new TraceRequest(0, [1UL, 2UL], PrivateTokens: 5, InputTokens: 8, OutputTokens: 5), blockSize: 4);
        Assert.Equal(3, three.MostFullBlocks);
    }

    [Fact]
    public void A_recompute_preemption_sends_the_request_back_with_nothing_computed()
    {
        var r = Small(id: 5);
        r.State = RequestState.Running;
        Written(r, 3);
        r.ComputedTokens = 12;

        r.PreemptForRecompute();

        Assert.Equal(RequestState.Waiting, r.State);
        Assert.Equal((0, 3, 1), (r.ComputedTokens, r.GeneratedTokens, r.Preemptions));
        Assert.Equal(13, r.TokensToCompute);
        Assert.Throws<InvalidOperationException>(() => r.PreemptForRecompute());
    }

    [Fact]
    public void A_swap_preemption_keeps_what_was_computed()
    {
        var r = Small(id: 5);
        r.State = RequestState.Running;
        Written(r, 3);
        r.ComputedTokens = 12;

        r.PreemptForSwap();

        Assert.Equal(RequestState.Swapped, r.State);
        Assert.Equal((12, 3, 1, 1), (r.ComputedTokens, r.GeneratedTokens, r.Preemptions, r.SwapOuts));
        Assert.Equal(1, r.TokensToCompute);
        Assert.Throws<InvalidOperationException>(() => r.PreemptForSwap());

        // A recompute pre-emption counts as a pre-emption but not as a swap.
        r.State = RequestState.Running;
        r.PreemptForRecompute();
        Assert.Equal((2, 1), (r.Preemptions, r.SwapOuts));
    }

    [Theory]
    [InlineData(RequestState.Waiting)]
    [InlineData(RequestState.Running)]
    [InlineData(RequestState.Swapped)]
    public void A_cancelled_request_keeps_what_it_did_and_records_when(RequestState from)
    {
        var r = Small(id: 5);
        r.State = from;
        Written(r, 3);
        r.ComputedTokens = 12;

        r.Cancel(atMs: 50.5);

        Assert.Equal(RequestState.Cancelled, r.State);
        Assert.Equal(50.5, r.CancelledMs);
        Assert.Equal((12, 3, 0), (r.ComputedTokens, r.GeneratedTokens, r.Preemptions));
        Assert.Null(r.FinishMs);

        // Nothing moves it after: the scheduler must have taken it out of every queue.
        Assert.Throws<InvalidOperationException>(() => r.State = RequestState.Running);
        Assert.Throws<InvalidOperationException>(() => r.ComputedTokens = 13);
        Assert.Throws<InvalidOperationException>(() => r.WriteToken(60));
        Assert.Equal((RequestState.Cancelled, 12, 3), (r.State, r.ComputedTokens, r.GeneratedTokens));
    }

    [Fact]
    public void Only_a_live_request_can_be_cancelled_and_not_before_it_arrives()
    {
        var r = SimRequest.From(5, Trace(1100, 9, 1, 2), blockSize: 512);
        Assert.Null(r.CancelledMs);

        // Arrival is 42 ms. A client can't cancel what it hasn't sent; vLLM skips an abort for a request it doesn't know.
        Assert.Throws<ArgumentOutOfRangeException>(() => r.Cancel(41.9));
        Assert.Throws<ArgumentOutOfRangeException>(() => r.Cancel(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => r.Cancel(double.PositiveInfinity));
        Assert.Equal(RequestState.Waiting, r.State);
        r.Cancel(42);
        Assert.Equal(42, r.CancelledMs);

        // Twice is an error, and so is cancelling a finished request; the scheduler skips those, as vLLM does.
        Assert.Throws<InvalidOperationException>(() => r.Cancel(60));
        Assert.Equal(42, r.CancelledMs);
        var done = SimRequest.From(6, Trace(1100, 9, 1, 2), blockSize: 512);
        done.State = RequestState.Finished;
        Assert.Throws<InvalidOperationException>(() => done.Cancel(60));
        Assert.Equal(RequestState.Finished, done.State);

        // A cancelled request can't be pre-empted either.
        Assert.Throws<InvalidOperationException>(() => r.PreemptForRecompute());
        Assert.Throws<InvalidOperationException>(() => r.PreemptForSwap());
    }

    // Computes what the request holds, then writes a token, as the scheduler does at the end of a step.
    private static void Write(SimRequest r, double atMs)
    {
        r.ComputedTokens = r.PromptTokens + r.GeneratedTokens;
        r.WriteToken(atMs);
    }

    [Fact]
    public void Each_token_written_records_its_time()
    {
        var r = Small(id: 5);
        r.State = RequestState.Running;
        Assert.Empty(r.TokenTimesMs);

        Write(r, 10);
        Write(r, 12.5);
        Write(r, 12.5);

        Assert.Equal([10, 12.5, 12.5], r.TokenTimesMs);
        Assert.Equal(3, r.GeneratedTokens);
        Assert.Equal(10, r.FirstTokenMs);
    }

    [Fact]
    public void A_token_time_must_be_real_not_before_arrival_and_not_before_the_last_token()
    {
        // Trace arrives at 42 ms.
        var r = SimRequest.From(5, Trace(1100, 9, 1, 2), blockSize: 512);

        // Only a running request with everything computed can write: not a waiting or swapped one, even with all
        // computed, and not a running one with tokens left to compute.
        r.ComputedTokens = 1100;
        Assert.Throws<InvalidOperationException>(() => r.WriteToken(50));
        r.State = RequestState.Swapped;
        Assert.Throws<InvalidOperationException>(() => r.WriteToken(50));
        r.ComputedTokens = 1000;
        r.State = RequestState.Running;
        Assert.Throws<InvalidOperationException>(() => r.WriteToken(50));
        r.ComputedTokens = 1100;

        Assert.Throws<ArgumentOutOfRangeException>(() => r.WriteToken(41));
        Assert.Throws<ArgumentOutOfRangeException>(() => r.WriteToken(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => r.WriteToken(double.PositiveInfinity));
        r.WriteToken(50);
        // Its new token has no KV yet, so it can't write another until that is computed.
        Assert.Throws<InvalidOperationException>(() => r.WriteToken(51));
        r.ComputedTokens = 1101;
        Assert.Throws<ArgumentOutOfRangeException>(() => r.WriteToken(49.9));
        Assert.Equal([50.0], r.TokenTimesMs);

        // No more tokens than the output, and none once cancelled.
        var full = Small(id: 6);
        full.State = RequestState.Running;
        for (int i = 0; i < 7; i++)
            Write(full, i);
        Assert.Throws<InvalidOperationException>(() => full.WriteToken(8));
        Assert.Equal(7, full.TokenTimesMs.Count);
        r.Cancel(60);
        Assert.Throws<InvalidOperationException>(() => r.WriteToken(70));
        Assert.Single(r.TokenTimesMs);
    }

    /// <summary>
    /// Prompt 10, block 4. The request computes 8, reuses nothing, is pre-empted (computed back to 0), then reuses one
    /// block (4 tokens) on return and computes 6: the 4 tokens from 4 to 8 were computed before, the 2 after are new.
    /// </summary>
    [Fact]
    public void Tokens_computed_again_after_a_preemption_are_counted()
    {
        var r = Small(id: 5);
        r.State = RequestState.Running;
        r.AddComputed(8);
        Assert.Equal((8, 0), (r.ComputedTokens, r.RecomputedTokens));

        r.PreemptForRecompute();
        r.State = RequestState.Running;
        r.ComputedTokens = 4;
        Assert.Equal(0, r.RecomputedTokens);
        r.AddComputed(6);

        Assert.Equal((10, 4), (r.ComputedTokens, r.RecomputedTokens));
        Assert.Throws<ArgumentOutOfRangeException>(() => r.AddComputed(-1));

        // A chunk that redoes part of what was lost counts only that part: 3 of the 8 lost, in a chunk.
        var c = Small(id: 6);
        c.State = RequestState.Running;
        c.AddComputed(8);
        c.PreemptForRecompute();
        c.State = RequestState.Running;
        c.AddComputed(3);
        Assert.Equal(3, c.RecomputedTokens);
    }

    [Fact]
    public void Tokens_reused_from_the_cache_raise_the_mark_for_counting_recomputation()
    {
        // Reusing 8 tokens, then pre-empted, then computing all 10: the 8 were held before, so they count.
        var r = Small(id: 5);
        r.State = RequestState.Running;
        r.ComputedTokens = 8;
        r.PreemptForRecompute();
        r.State = RequestState.Running;
        r.AddComputed(10);
        Assert.Equal(8, r.RecomputedTokens);

        // A swap keeps what was computed, so nothing is recomputed after it.
        var s = Small(id: 6);
        s.State = RequestState.Running;
        s.AddComputed(9);
        s.PreemptForSwap();
        s.State = RequestState.Running;
        s.AddComputed(1);
        Assert.Equal(0, s.RecomputedTokens);

        // Reuse on return from swap raises the mark too: after resuming with 10 reused, a later recompute of all 10
        // counts them all.
        var w = Small(id: 7);
        w.State = RequestState.Running;
        w.AddComputed(5);
        w.PreemptForSwap();
        w.State = RequestState.Running;
        w.ComputedTokens = 10;
        w.PreemptForRecompute();
        w.State = RequestState.Running;
        w.AddComputed(10);
        Assert.Equal(10, w.RecomputedTokens);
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

    [Fact]
    public void Found_at_first_start_is_kept_from_the_first_start_only()
    {
        var r = Small(1);
        Assert.Null(r.FoundAtFirstStart);

        r.NoteStart(4);
        r.State = RequestState.Running;
        r.PreemptForRecompute();
        r.NoteStart(8);

        Assert.Equal(4, r.FoundAtFirstStart);
    }

    [Theory]
    [InlineData(-4)]
    [InlineData(10)]
    [InlineData(3)]
    public void Found_tokens_are_whole_blocks_short_of_the_prompt(int tokens)
    {
        // Small's prompt is 10 tokens in blocks of 4: 0, 4 or 8 can be found; never all of it, nor part of a block.
        Assert.Throws<ArgumentOutOfRangeException>(() => Small(1).NoteStart(tokens));
    }

    [Fact]
    public void A_prompt_of_whole_blocks_can_never_be_found_whole()
    {
        var r = SimRequest.From(1, new TraceRequest(0, [1UL, 2UL], PrivateTokens: 1, InputTokens: 8, OutputTokens: 1), blockSize: 4);
        Assert.Throws<ArgumentOutOfRangeException>(() => r.NoteStart(8));
        r.NoteStart(4);
        Assert.Equal(4, r.FoundAtFirstStart);
    }

    [Fact]
    public void Only_a_waiting_request_can_start()
    {
        var r = Small(1);
        r.State = RequestState.Running;
        Assert.Throws<InvalidOperationException>(() => r.NoteStart(0));
    }
}
