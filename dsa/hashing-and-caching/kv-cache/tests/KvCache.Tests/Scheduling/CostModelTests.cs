using KvCache.Scheduling;

namespace KvCache.Tests.Scheduling;

public class CostModelTests
{
    private static readonly CostModel A100 = new(ModelProfile.Llama3_8B, HardwareProfile.A100Sxm80GB);

    [Fact]
    public void Llama_3_8B_sizes_come_from_its_config()
    {
        var m = ModelProfile.Llama3_8B;

        // 2 (K and V) x 32 layers x 8 KV heads x 128 dims x 2 bytes.
        Assert.Equal(131_072, m.KvBytesPerToken);
        Assert.Equal(64L * 1024 * 1024, m.KvBytesPerBlock(512));
        // Matrix weights per token, 32 layers of attention and MLP, plus the output projection.
        Assert.InRange(m.MatmulParameters, 7.4e9, 7.6e9);
    }

    [Fact]
    public void A_decode_step_costs_about_the_time_to_read_the_weights()
    {
        // 15 GB of BF16 matrix weights at 60% of 2,039 GB/s.
        Assert.InRange(A100.WeightReadMs, 12.0, 12.6);
        Assert.Equal(A100.WeightReadMs, A100.StepMs(batchedTokens: 1, contextTokensRead: 0, blocksCopied: 0, blockSize: 512), 9);
    }

    [Fact]
    public void Small_batches_cost_the_same_and_large_ones_grow_with_tokens()
    {
        double one = A100.StepMs(1, 0, 0, 512);
        double sixty = A100.StepMs(60, 0, 0, 512);
        double big = A100.StepMs(2048, 0, 0, 512);
        double bigger = A100.StepMs(4096, 0, 0, 512);

        Assert.Equal(one, sixty, 9);
        Assert.Equal(2 * big, bigger, 6);
    }

    [Fact]
    public void The_compute_efficiency_is_calibrated_so_the_knee_matches_Sarathi_Serve()
    {
        // Sarathi-Serve states that "the cost of linear operation for 1 decode token is nearly same as 128 prefill
        // tokens". The 0.5 compute efficiency has no source of its own and was chosen to land here, so this is a
        // calibration check, not independent evidence.
        Assert.InRange(A100.KneeTokens, 110, 150);
    }

    [Fact]
    public void Reading_the_kv_of_earlier_context_adds_time()
    {
        double without = A100.StepMs(1, 0, 0, 512);
        double with = A100.StepMs(1, contextTokensRead: 8192, 0, 512);

        // 8,192 tokens x 128 KiB = 1 GiB at 60% of 2,039 GB/s.
        Assert.InRange(with - without, 0.85, 0.90);
    }

    [Fact]
    public void Attention_pairs_count_each_new_token_with_every_token_up_to_itself()
    {
        // 3 tokens after 10 of context meet 11, 12 and 13 tokens, themselves included.
        Assert.Equal(36, CostModel.AttentionPairs(tokens: 3, contextBefore: 10));
        Assert.Equal(1, CostModel.AttentionPairs(1, 0));
        Assert.Equal(0, CostModel.AttentionPairs(0, 500));
        // However a prompt is cut into chunks, the pairs are the same.
        Assert.Equal(CostModel.AttentionPairs(4096, 0), CostModel.AttentionPairs(2048, 0) + CostModel.AttentionPairs(2048, 2048));
        // The longest Mooncake prompt in one go is past the range of an int.
        Assert.Equal(7_962_652_110L, CostModel.AttentionPairs(126_195, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => CostModel.AttentionPairs(-1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => CostModel.AttentionPairs(1, -1));
    }

    [Fact]
    public void Attention_arithmetic_grows_with_the_context_and_matches_the_weights_at_about_28_600_tokens()
    {
        // 4 operations x 4,096 hidden x 32 layers = 524,288 a pair, at half of 312 TFLOPS: 3.36 ms a million pairs.
        double none = A100.StepMs(2048, 0, 0, 512);
        Assert.InRange(A100.StepMs(2048, 0, 0, 512, attentionPairs: 1_000_000) - none, 3.360, 3.362);
        // Llama-3-8B has 32 layers and 32 heads; with 16 heads only the layers may count.
        var fewerHeads = A100 with { Model = ModelProfile.Llama3_8B with { AttentionHeads = 16 } };
        Assert.Equal(A100.AttentionMs(1_000_000), fewerHeads.AttentionMs(1_000_000), 9);
        // 2 x 7.5e9 matrix weights a token, over 524,288 a pair.
        double equal = 2 * ModelProfile.Llama3_8B.MatmulParameters / 524_288;
        Assert.InRange(equal, 28_500, 28_700);
        Assert.Equal(2 * none, A100.StepMs(2048, 0, 0, 512, (long)Math.Round(2048 * equal)), 3);
    }

    [Fact]
    public void A_single_decode_token_stays_bound_by_reading_the_weights_even_with_a_long_context()
    {
        // Its arithmetic, attention over 100,000 tokens included, is still far below the time to read the weights.
        Assert.Equal(A100.StepMs(1, 100_000, 0, 512), A100.StepMs(1, 100_000, 0, 512, CostModel.AttentionPairs(1, 100_000)), 9);
    }

    [Fact]
    public void Copying_a_block_between_cpu_and_gpu_takes_about_2_6_ms()
    {
        // 64 MiB at the 26 GB/s CachedAttention measured over PCIe Gen4.
        Assert.InRange(A100.CopyMs(1, 512), 2.55, 2.62);
        Assert.Equal(A100.CopyMs(3, 512), A100.StepMs(0, 0, 3, 512), 9);
    }

    /// <summary>
    /// The independent check. NVIDIA's NIM benchmark (docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance, Llama-3.1-8B-Instruct,
    /// NIM 1.8.0, bf16 TP1, 1000 input and 1000 output tokens, one H100 80GB in a DGX H100) gives inter-token
    /// latency 6.52, 9.34, 15.99 and 25.68 ms at concurrency 1, 25, 100 and 200. The model, given only the
    /// datasheet, is checked against those within 30%. Two approximations, both labelled. Concurrency is taken as
    /// the decode batch, and each request's context as 1,500 tokens (halfway through its 1,000 output tokens).
    /// Llama-3.1-8B has the same sizes as Llama-3-8B. Up to 200 tokens the H100 stays memory-bound, so the
    /// unprinted dense compute figure doesn't enter.
    /// </summary>
    [Theory]
    [InlineData(1, 6.52)]
    [InlineData(25, 9.34)]
    [InlineData(100, 15.99)]
    [InlineData(200, 25.68)]
    public void Decode_times_land_near_NVIDIAs_measurements_on_an_H100(int batch, double measuredMs)
    {
        var h100 = new CostModel(ModelProfile.Llama3_8B, HardwareProfile.H100Sxm80GB);
        // Memory-bound, attention included, so this checks the memory side only.
        Assert.True(batch * h100.ComputeMsPerToken + h100.AttentionMs(batch * CostModel.AttentionPairs(1, 1500)) < h100.WeightReadMs);

        double modelMs = h100.StepMs(batch, contextTokensRead: batch * 1500L, blocksCopied: 0, blockSize: 512,
            attentionPairs: batch * CostModel.AttentionPairs(1, 1500));

        Assert.InRange(modelMs / measuredMs, 0.7, 1.3);
    }

    [Fact]
    public void An_empty_step_costs_nothing()
    {
        Assert.Equal(0, A100.StepMs(0, 0, 0, 512));
    }

    [Fact]
    public void Hardware_half_as_fast_takes_twice_as_long()
    {
        var hw = HardwareProfile.A100Sxm80GB;
        var slow = A100 with { Hardware = hw with { MemoryBandwidthGBps = hw.MemoryBandwidthGBps / 2, PeakTflops = hw.PeakTflops / 2, HostLinkGBps = hw.HostLinkGBps / 2 } };
        var lessEfficient = A100 with { BandwidthEfficiency = 0.3, ComputeEfficiency = 0.25 };

        Assert.Equal(2 * A100.StepMs(1, 4096, 2, 512), slow.StepMs(1, 4096, 2, 512), 6);
        Assert.Equal(2 * A100.StepMs(4096, 0, 0, 512), slow.StepMs(4096, 0, 0, 512), 6);
        Assert.Equal(2 * A100.StepMs(4096, 0, 0, 512, 9_000_000), slow.StepMs(4096, 0, 0, 512, 9_000_000), 6);
        Assert.Equal(2 * A100.StepMs(4096, 4096, 0, 512), lessEfficient.StepMs(4096, 4096, 0, 512), 6);
    }

    [Fact]
    public void Bad_inputs_throw()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(-1, 0, 0, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(1, -1, 0, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(1, 0, -1, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(1, 0, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(1, 0, 0, 512, attentionPairs: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => (A100 with { BandwidthEfficiency = 0 }).StepMs(1, 0, 0, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => (A100 with { ComputeEfficiency = 1.5 }).StepMs(1, 0, 0, 512));
    }

    [Fact]
    public void Llama_3_8B_has_8_03_billion_weights_counted_from_its_config()
    {
        var m = ModelProfile.Llama3_8B;

        // Per layer: Q and O 4096 x 4096 each, K and V 4096 x 1024 each, three MLP matrices 4096 x 14336, two norms
        // of 4096: 218,112,000. Times 32 layers, plus separate input and output embeddings 4096 x 128256 each
        // (tie_word_embeddings is false) and the final norm: 8,030,261,248, which the model card rounds to "8B params".
        Assert.Equal(8_030_261_248L, m.Parameters);
        Assert.Equal(16_060_522_496L, m.WeightBytes);
    }

    [Fact]
    public void Tied_embeddings_are_counted_once()
    {
        var tied = ModelProfile.Llama3_8B with { TiedEmbeddings = true };

        Assert.Equal(8_030_261_248L - 4096L * 128256, tied.Parameters);
    }

    [Fact]
    public void Weights_take_their_bytes_per_value()
    {
        var eightBit = ModelProfile.Llama3_8B with { BytesPerValue = 1 };

        Assert.Equal(8_030_261_248L, eightBit.WeightBytes);
    }

    [Fact]
    public void About_952_blocks_of_512_fit_beside_llama_3_8b_in_80gb_by_published_sizes()
    {
        // (80e9 - 16,060,522,496 bytes of weights) / 67,108,864 bytes per block = 952.8, rounded down.
        Assert.Equal(952, A100.KvBlocks(512));
        // The same room in blocks of 16 (2,097,152 bytes each): 30,488.7.
        Assert.Equal(30_488, A100.KvBlocks(16));
        Assert.Equal(952, new CostModel(ModelProfile.Llama3_8B, HardwareProfile.H100Sxm80GB).KvBlocks(512));
    }

    [Fact]
    public void A_gpu_too_small_for_the_weights_has_no_room_for_kv()
    {
        var small = new CostModel(ModelProfile.Llama3_8B, HardwareProfile.A100Sxm80GB with { MemoryGB = 16 });

        Assert.Throws<InvalidOperationException>(() => small.KvBlocks(512));
        // Room for half a block beside the weights is room for none.
        var half = new CostModel(ModelProfile.Llama3_8B, HardwareProfile.A100Sxm80GB with { MemoryGB = (16_060_522_496 + 33_554_432) / 1e9 });
        Assert.Throws<InvalidOperationException>(() => half.KvBlocks(512));
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.KvBlocks(0));
    }
}
