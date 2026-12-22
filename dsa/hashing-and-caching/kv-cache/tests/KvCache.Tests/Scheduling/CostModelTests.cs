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
        Assert.True(batch < h100.KneeTokens);

        double modelMs = h100.StepMs(batch, contextTokensRead: batch * 1500L, blocksCopied: 0, blockSize: 512);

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
        Assert.Equal(2 * A100.StepMs(4096, 4096, 0, 512), lessEfficient.StepMs(4096, 4096, 0, 512), 6);
    }

    [Fact]
    public void Bad_inputs_throw()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(-1, 0, 0, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(1, -1, 0, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(1, 0, -1, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => A100.StepMs(1, 0, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => (A100 with { BandwidthEfficiency = 0 }).StepMs(1, 0, 0, 512));
        Assert.Throws<ArgumentOutOfRangeException>(() => (A100 with { ComputeEfficiency = 1.5 }).StepMs(1, 0, 0, 512));
    }
}
