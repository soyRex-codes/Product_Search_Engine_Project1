# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Show how the cross-encoder changes BM25 ranks for one development query."""

from pathlib import Path
import sys

from sentence_transformers import CrossEncoder

# Let Spyder find the project package when this file runs from the scripts folder.
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from product_search.esci import build_benchmark_index, load_query_pools
from product_search.reranker import rerank_shortlist

query = "asus x55c charger"
k = 10
prepared = root / "data/prepared"
pool = next(p for p in load_query_pools(prepared / "development.parquet") if p.query == query)

# BM25 uses catalog-wide word counts, then ranks this query's supplied candidates.
index = build_benchmark_index(prepared)
before = index.rank_candidates(query, pool.candidate_ids)

# Read the weights into memory. Memory-mapped loading gave invalid scores here.
model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    device="cpu",
    cache_folder=str(root / "data/model-cache"),
    model_kwargs={"disable_mmap": True},
)
after = rerank_shortlist(query, before, index.product, model, k=k)
old_rank = {item.product_id: rank for rank, item in enumerate(before, start=1)}

print(f"Query: {query} | Candidates: {len(before)} | Reranked: {min(k, len(before))}")
print("BM25 rank  Final rank  Product ID    Reranker score  Title")
for rank, item in enumerate(after, start=1):
    score = f"{item.score:.4f}" if rank <= k else "--"
    print(f"{old_rank[item.product_id]:9}  {rank:10}  {item.product_id}  "
          f"{score:>14}  {index.product(item.product_id).title[:80]}")

# Check membership, shortlist order, and the tail separately.
ids = [item.product_id for item in after]
assert len(ids) == len(set(ids)) == len(pool.candidate_ids)
assert set(ids) == set(pool.candidate_ids)
assert set(ids[:k]) == {item.product_id for item in before[:k]}
assert after[:k] == sorted(after[:k], key=lambda item: (-item.score, item.product_id))
assert after[k:] == before[k:]
print("PASS: all candidates accounted for, shortlist sorted, original tail preserved.")
