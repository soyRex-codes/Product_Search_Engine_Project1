# Part A implementation plan

This file records the lexical baseline and local demo decisions, plus the checks that support the handoff to Parts B and C.

## Scope and acceptance criteria

1. **Preprocess queries and product text consistently.** Lowercase and normalize Unicode. Preserve numbers, mixed alphanumeric identifiers, hyphenated model codes, and decimal specifications. Keep the components of hyphenated model codes searchable. Index the prepared title and bounded bullet text supplied by the existing ESCI pipeline.
2. **Build the shared BM25 index.** Read only product IDs, titles and prepared text for indexing. Deduplicate identical products across the development and evaluation Parquet files and reject conflicting records. Store per-term postings with term frequencies, document lengths, and collection-wide document frequencies. Use positive Okapi IDF and the feasibility check's fixed defaults, k1 = 1.5 and b = 0.75.
3. **Expose a baseline for the team benchmark.** Build one index from the combined catalog and rank the supplied candidate IDs per query, including zero-score candidates. Break ties by product ID so input order cannot affect the ranking. Provide a development command that checks all queries, reports per-query ranking latency, and can export rankings by query ID without reading judgments.
4. **Build the search demo.** Build a separate index from the development catalog at startup. Provide a local search page with example queries, ranked matching products, and measured server-side ranking latency. Check blank, unmatched, and malformed input and keep the search layout usable on narrow screens.
5. **Verify and document.** Test preprocessing, the formula against a hand calculation, global collection statistics under candidate filtering, stable ties, and HTTP behavior. Run all 250 development queries against the shared index, then exercise the demo with actual catalog queries. Document how to run both modes and integrate the ranking API.

The neural models, rank fusion, and held-out relevance evaluation belong to the later team work. The demo searches the development catalog freely and the benchmark ranks the judged candidate pool for each query.

## Verification

- The shared benchmark index contained 24,354 distinct products. A development run ranked all 4,929 candidates across 250 supplied query pools. An independent calculation agreed with every BM25 score.
- All 13 automated tests passed, covering model codes, global scoring statistics, candidate filtering, stable ties, data loading, and HTTP behavior.
- The browser demo searched 4,913 development products. A search for `asus x55c charger` ranked a listing that explicitly names X55C first. Example links, the empty-results message, and visible ranking time were verified.
