namespace VectorSearch.Tests;

/// <summary>
/// The seven-point example used across the topic: A(1,1) B(2,1) C(1,2) G(4,4) D(8,8) E(9,8) F(8,9), ids 0..6,
/// and the query (5.5, 5.5). Its true nearest is G (4.5); IVF with one probe returns D (12.5).
/// One definition, so every test traces the same points.
/// </summary>
internal static class SevenPointExample
{
    public static readonly VectorSet SevenPoints = new([1, 1, 2, 1, 1, 2, 4, 4, 8, 8, 9, 8, 8, 9], 2);
    public const int A = 0, B = 1, C = 2, G = 3, D = 4, E = 5, F = 6;
    public static readonly float[] SevenPointQuery = [5.5f, 5.5f];
}
