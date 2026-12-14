# How hard SIFT1M is for nearest-neighbour search

Run 2026-12-14 08:02. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: SIFT1M (TEXMEX, CC0). Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: the shipped ground truth.
Measured from exact distances only (no index, no timing), on the first 1,000 queries, medians over the queries. L2 distances (square roots of squared L2).

| Measure | Median |
|---|---|
| Relative contrast at 1 (mean distance to 1,000 random base vectors / distance to the nearest) | 2.69 |
| Relative contrast at 10 (the same, over the distance to the 10th nearest) | 2.32 |
| Local intrinsic dimension (maximum-likelihood estimate over the 100 nearest) | 22.6 |
