# Where Exact products fell out of the top 10

We examined the 179 held-out queries with more than 20 judged products. These
queries let BM25 and hybrid send different products to the same cross-encoder.
Across them, 2,872 query–product pairs had an ESCI Exact judgment. We followed
each pair through both systems using the saved first-stage and final rankings.

| Outcome for an Exact product | BM25 + reranker | Hybrid + reranker |
|---|---:|---:|
| Missed the top-20 shortlist | 1,161 | 1,150 |
| Reached the shortlist, finished at ranks 11–20 | 718 | 725 |
| Finished in the top 10 | 993 | 997 |
| Total Exact pairs | 2,872 | 2,872 |

Hybrid passed 11 more Exact pairs to the reranker overall and placed four more
in the final top 10. These are counts of product appearances. The benchmark
averages recall separately across queries, giving a query with few Exact products
the same weight as one with many. In 113 of these 179 queries, more than ten
products were judged Exact, so even an ideal ranking had to leave some Exact
products outside the top ten.

## Three examples from the saved rankings

All three products below have an Exact judgment. The arrows show first-stage
rank followed by final rank. Each example illustrates an observed rank change.
The title wording gives context but cannot establish what caused a model score.

| Query | Product | BM25 → final | Hybrid → final |
|---|---|---:|---:|
| ddj400 | Pioneer DJ DDJ-400 controller bundle (B07TYMJ74Z) | 27 → 27 | 6 → 2 |
| brita water filter | Brita Standard Filter Replacement, White (B00006J6WX) | 6 → 17 | 1 → 19 |
| 100 oz water bottle bpa free | 100oz Large Motivational Water Bottle, Leakproof & BPA Free (B0932WR7G6) | 30 → 30 | 13 → 3 |

For the Pioneer controller, the query joins the letters and digits while the
title uses a hyphen. BM25 left the controller below the cutoff. Once hybrid
included it, the reranker placed it second. The water-bottle example shows a
similar retrieval difference for a capacity written as “100 oz” and “100oz.”

For the Brita accessory, both first stages found the Exact replacement filter.
Hybrid even placed it first. The cross-encoder then moved it to 19th, so the
loss from the top ten occurred during reranking.

On this subset the mean nDCG@10 difference for hybrid plus reranking versus
BM25 plus reranking was +0.0055 (paired 95% interval −0.0027 to +0.0139).
The individual improvements illustrate how the shortlist matters, while the
interval leaves uncertainty about which reranked system has the higher mean.

Run `python scripts/analyze_errors.py` from the project root to reproduce the
counts and the product-level file `reports/held-out-evaluation/exact_product_ranks.csv`.
