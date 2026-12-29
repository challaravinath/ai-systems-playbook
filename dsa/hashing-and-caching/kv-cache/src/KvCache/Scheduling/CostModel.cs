namespace KvCache.Scheduling;

/// <summary>
/// A model's sizes, from its published config. Step time needs its matrix weights, the bytes of KV each token
/// keeps, and for attention its hidden size and layers; how many KV blocks fit also needs the bytes of all its weights.
/// </summary>
public sealed record ModelProfile(
    string Name, int Layers, int HiddenSize, int AttentionHeads, int KvHeads, int IntermediateSize, int VocabSize, int BytesPerValue,
    bool TiedEmbeddings)
{
    /// <summary>
    /// Llama-3-8B, from its config.json (public mirror NousResearch/Meta-Llama-3-8B). It gives hidden_size 4096,
    /// num_attention_heads 32, num_hidden_layers 32, num_key_value_heads 8, intermediate_size 14336,
    /// vocab_size 128256, torch_dtype bfloat16, "tie_word_embeddings": false and "attention_bias": false.
    /// </summary>
    public static ModelProfile Llama3_8B { get; } = new("Llama-3-8B", 32, 4096, 32, 8, 14336, 128256, 2, TiedEmbeddings: false);

    public int HeadDim => HiddenSize / AttentionHeads;

    /// <summary>K and V, for every layer and KV head.</summary>
    public long KvBytesPerToken => 2L * Layers * KvHeads * HeadDim * BytesPerValue;

    public long KvBytesPerBlock(int blockSize) => KvBytesPerToken * blockSize;

    /// <summary>
    /// Weights in matrix multiplies for one token. Per layer that is the Q, K, V and O projections (K and V are
    /// smaller, one per KV head) and the three MLP matrices, plus the output projection to the vocabulary. The
    /// input embedding is a lookup, not a multiply, and norms are tiny, so both are left out.
    /// </summary>
    public double MatmulParameters
    {
        get
        {
            double attention = (double)HiddenSize * HiddenSize * 2 + 2.0 * HiddenSize * KvHeads * HeadDim;
            double mlp = 3.0 * HiddenSize * IntermediateSize;
            return Layers * (attention + mlp) + (double)HiddenSize * VocabSize;
        }
    }

    /// <summary>
    /// Every weight: the matrices above, the input embedding unless it shares the output projection's weights, and
    /// the norms (two per layer and one at the end, one weight per hidden dimension each). No biases, as in Llama.
    /// </summary>
    public long Parameters
    {
        get
        {
            long attention = 2L * HiddenSize * HiddenSize + 2L * HiddenSize * KvHeads * HeadDim;
            long mlp = 3L * HiddenSize * IntermediateSize;
            long norms = 2L * HiddenSize;
            long embeddings = (TiedEmbeddings ? 1L : 2L) * HiddenSize * VocabSize;
            return Layers * (attention + mlp + norms) + embeddings + HiddenSize;
        }
    }

    /// <summary>Bytes the weights take in GPU memory.</summary>
    public long WeightBytes => Parameters * BytesPerValue;
}

/// <summary>A GPU's published memory and speeds, plus the measured CPU to GPU copy speed. GB here means 10^9 bytes.</summary>
public sealed record HardwareProfile(string Name, double MemoryBandwidthGBps, double PeakTflops, double HostLinkGBps, double MemoryGB)
{
    /// <summary>
    /// A100 80GB SXM. NVIDIA's A100 datasheet gives "GPU Memory Bandwidth ... 2,039GB/s" for the 80GB SXM,
    /// "GPU Memory ... 80GB" in the same column, and "BFLOAT16 Tensor Core 312 TFLOPS" (dense, 624 is with
    /// sparsity). The host link is from CachedAttention (arXiv 2403.19708), which states that "16 lanes of PCIe
    /// Gen4 has about 26 GB/s of effective data transmission bandwidth".
    /// </summary>
    public static HardwareProfile A100Sxm80GB { get; } = new("A100 80GB SXM", 2039, 312, 26, 80);

    /// <summary>
    /// H100 80GB SXM, used to check the model against NVIDIA's own measurements. NVIDIA's H100 datasheet gives
    /// "GPU Memory Bandwidth 3.35TB/s" and "BFLOAT16 Tensor Core* 1,979 teraFLOPS" with "*With sparsity". The
    /// sheet prints no dense figure, so half of it, 989.5, is used here (NVIDIA's Hopper architecture blog gives
    /// the same 1 to 2 split, in figures it calls preliminary). NVIDIA's H100 page gives "GPU Memory | 80GB" for
    /// the H100 SXM. Host link as for the A100.
    /// </summary>
    public static HardwareProfile H100Sxm80GB { get; } = new("H100 80GB SXM", 3350, 1979 / 2.0, 26, 80);
}

/// <summary>
/// Simulated time for one scheduler step. The shape comes from the sources and the efficiencies are labelled
/// assumptions. To see how much a result depends on them, run it again with the hardware speeds halved and
/// doubled (a <see cref="HardwareProfile"/> made with <c>with</c>), since an efficiency can't go above 1.
/// <list type="bullet">
/// <item>The model takes the longer of reading the weights (small batches are memory-bound) and doing all
/// its arithmetic, matrix multiplies and attention (large batches are compute-bound).</item>
/// <item>Every scheduled request reads the KV of the context before its new tokens in this step. A decode reads
/// its whole context. A prompt chunk reads what came before it, cached prefix included. That is memory time,
/// added on top with no overlap with the arithmetic, which is a little pessimistic for large batches.</item>
/// <item>Attention arithmetic is 4 operations per hidden dimension, per layer, for each pair of a new token and a
/// token up to it: a multiply and an add to compare them, and again to add up the values. It is small for short
/// prompts and equals the matrix multiplies' arithmetic at about 28,600 tokens of context for Llama-3-8B.
/// Sarathi-Serve states that "linear operators still contribute more than 80% to the total time even at high
/// sequence lengths", but the Mooncake prompts go up to 126,195 tokens.</item>
/// <item>Every block the caller says was copied between CPU and GPU adds its full copy time, with no overlap with
/// compute or between directions. That is an upper bound on the cost of those copies.</item>
/// <item>The matrix multiplies take 2 operations per matrix weight per token. Kaplan et al. 2020 say "the factor of two comes
/// from the multiply-accumulate operation used in matrix multiplication". The output projection is charged for
/// every token, though a server computes it only where it samples, which overcharges prompt tokens by about 7%
/// of their arithmetic.</item>
/// </list>
/// <see cref="BandwidthEfficiency"/> 0.6 is the share of peak memory bandwidth reached in practice (Databricks
/// measured 55% to 60% at batch size 1). <see cref="ComputeEfficiency"/> 0.5 has no source of its own. With
/// these two values the A100's knee falls at about 128 tokens, which matches Sarathi-Serve's statement that "the
/// cost of linear operation for 1 decode token is nearly same as 128 prefill tokens". That makes the 0.5 a
/// calibration against Sarathi-Serve, not an independent check. The CPU to GPU copy speed is already a measured
/// figure, so it has no efficiency of its own.
/// </summary>
public sealed record CostModel(ModelProfile Model, HardwareProfile Hardware)
{
    public double BandwidthEfficiency { get; init; } = 0.6;

    public double ComputeEfficiency { get; init; } = 0.5;

    private double BytesPerMs => Hardware.MemoryBandwidthGBps * 1e9 * BandwidthEfficiency / 1000;

    /// <summary>Time to read every matrix weight once, the floor of any step that runs the model.</summary>
    public double WeightReadMs => Model.MatmulParameters * Model.BytesPerValue / BytesPerMs;

    /// <summary>Arithmetic time per token in the batch, attention aside.</summary>
    public double ComputeMsPerToken => 2 * Model.MatmulParameters / (Hardware.PeakTflops * 1e12 * ComputeEfficiency / 1000);

    /// <summary>Batch size in tokens where arithmetic, attention aside, starts to cost more than reading the weights.</summary>
    public double KneeTokens => WeightReadMs / ComputeMsPerToken;

    /// <summary>
    /// Pairs of a new token and a token up to it, itself included, when <paramref name="tokens"/> are computed after
    /// <paramref name="contextBefore"/> earlier ones. The same however the tokens are split over steps.
    /// </summary>
    public static long AttentionPairs(int tokens, int contextBefore)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(tokens);
        ArgumentOutOfRangeException.ThrowIfNegative(contextBefore);
        return (long)tokens * contextBefore + (long)tokens * (tokens + 1) / 2;
    }

    /// <summary>Arithmetic time for these pairs.</summary>
    public double AttentionMs(long pairs) =>
        4.0 * pairs * Model.HiddenSize * Model.Layers / (Hardware.PeakTflops * 1e12 * ComputeEfficiency / 1000);

    public double KvReadMs(long tokens) => tokens * (double)Model.KvBytesPerToken / BytesPerMs;

    /// <summary>
    /// KV blocks that fit beside the weights in the GPU's published memory: an estimate from published sizes, not a
    /// bound. vLLM, by default on CUDA, sizes the KV cache from the memory the device reports as free after loading
    /// the weights, warming up and capturing CUDA graphs (cache.py: "the cache is sized from the memory actually free
    /// after CUDA graph capture rather than from a profiling estimate", with gpu_memory_utilization "1.0 with the
    /// extensible KV cache"; it "falls back to estimate-based sizing where the driver lacks VMM support"). Besides the
    /// weights it takes off the CUDA context and other memory outside PyTorch, the activation peak and the CUDA
    /// graphs, none of which can be known without the GPU. And the memory the device reports may differ from the
    /// datasheet's rounded figure used here. So the real count may be somewhat higher or lower.
    /// </summary>
    public int KvBlocks(int blockSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        double room = Hardware.MemoryGB * 1e9 - Model.WeightBytes;
        if (room < Model.KvBytesPerBlock(blockSize))
            throw new InvalidOperationException($"{Model.Name} leaves no room for a KV block on {Hardware.Name}.");
        return (int)Math.Floor(room / Model.KvBytesPerBlock(blockSize));
    }

    public double CopyMs(int blocks, int blockSize) =>
        blocks * (double)Model.KvBytesPerBlock(blockSize) / (Hardware.HostLinkGBps * 1e9 / 1000);

    /// <param name="batchedTokens">Tokens computed in this step, prompt chunks and decode tokens together.</param>
    /// <param name="contextTokensRead">
    /// For every scheduled request, the tokens before this step's new tokens (cached, loaded or computed earlier),
    /// summed. Their KV is read by attention.
    /// </param>
    /// <param name="blocksCopied">Blocks charged as copies between CPU and GPU in this step.</param>
    /// <param name="attentionPairs"><see cref="AttentionPairs"/> summed over the scheduled requests.</param>
    public double StepMs(int batchedTokens, long contextTokensRead, int blocksCopied, int blockSize, long attentionPairs = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(attentionPairs);
        ArgumentOutOfRangeException.ThrowIfNegative(batchedTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(contextTokensRead);
        ArgumentOutOfRangeException.ThrowIfNegative(blocksCopied);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        CheckShare(BandwidthEfficiency, nameof(BandwidthEfficiency));
        CheckShare(ComputeEfficiency, nameof(ComputeEfficiency));

        double model = batchedTokens == 0 ? 0 : Math.Max(WeightReadMs, batchedTokens * ComputeMsPerToken + AttentionMs(attentionPairs));
        return model + KvReadMs(contextTokensRead) + CopyMs(blocksCopied, blockSize);
    }

    private static void CheckShare(double value, string name)
    {
        if (value is not (> 0 and <= 1))
            throw new ArgumentOutOfRangeException(name, value, "Must be above 0 and at most 1.");
    }
}
