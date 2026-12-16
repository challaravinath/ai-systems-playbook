namespace KvCache.Blocks;

/// <summary>
/// Keys for full blocks, chained the way vLLM's prefix cache builds them: a block's key mixes its parent's key
/// with its own tokens. So block i of two requests gets the same key only if their first (i + 1) * blockSize
/// tokens match, and one lookup per block finds the longest cached prefix.
/// The hash is 64-bit FNV-1a: fixed across runs and machines, which the experiments rely on. Unlike a
/// cryptographic hash it can collide, and a collision would hand one request another's KV. A cache shared by
/// users who don't trust each other needs a hash that can't be made to collide on purpose.
/// </summary>
public static class BlockHash
{
    private const ulong OffsetBasis = 14695981039346656037UL;
    private const ulong Prime = 1099511628211UL;

    /// <summary>
    /// The parent of a request's first block. Different salts give separate key spaces, so tenants that must
    /// not share KV don't, even with identical prompts. Separate in practice, not guaranteed: the hash isn't
    /// keyed, so a collision across salts is possible like any other, and could even be built on purpose.
    /// </summary>
    public static ulong Root(ulong salt = 0) => Mix(OffsetBasis, salt);

    /// <summary>The key of one block, from its parent's key and its tokens.</summary>
    public static ulong Chain(ulong parent, ReadOnlySpan<int> tokens)
    {
        ulong hash = Mix(OffsetBasis, parent);
        hash = Mix(hash, (ulong)tokens.Length);
        foreach (int token in tokens)
            hash = Mix(hash, (uint)token);
        return hash;
    }

    /// <summary>Keys for every full block of a token sequence. A partly filled last block gets no key.</summary>
    public static ulong[] ForFullBlocks(ReadOnlySpan<int> tokens, int blockSize, ulong salt = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        var keys = new ulong[tokens.Length / blockSize];
        ulong parent = Root(salt);
        for (int i = 0; i < keys.Length; i++)
        {
            parent = Chain(parent, tokens.Slice(i * blockSize, blockSize));
            keys[i] = parent;
        }
        return keys;
    }

    private static ulong Mix(ulong hash, ulong value)
    {
        for (int shift = 0; shift < 64; shift += 8)
        {
            hash ^= (byte)(value >> shift);
            hash *= Prime;
        }
        return hash;
    }
}
