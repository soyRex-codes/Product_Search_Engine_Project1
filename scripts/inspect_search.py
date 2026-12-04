# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
# %% 1. Open the development data for one query
"""Run the cells in order in Spyder. Each cell leaves its results in Variable Explorer."""

import sys
from pathlib import Path

import duckdb
import numpy as np

# In Spyder, set the working directory to the repository root when running cells.
if "__file__" in globals():
    project = Path(__file__).resolve().parents[1]
else:
    project = Path.cwd()
if str(project) not in sys.path:
    sys.path.insert(0, str(project))

from product_search.bm25 import BM25Index, tokenize
from product_search.catalog import MODEL, REVISION, SentenceTransformer, snapshot_download
from product_search.dense import DenseIndex
from product_search.esci import load_products
from product_search.hybrid import fuse_retrieved, reciprocal_rank_fusion

prepared = project / "data/prepared"
query = "asus x55c charger"
with duckdb.connect() as db:
    rows = db.execute("""
        SELECT product_id, product_title, product_bullet_point, product_text, esci_label
        FROM read_parquet(?) WHERE query = ? ORDER BY product_id
    """, [str(prepared / "development.parquet"), query]).fetchall()

candidate_ids = [row[0] for row in rows]
labels = {row[0]: row[4] for row in rows}
candidate_table = np.rec.fromrecords(
    [(pid, title, bullets or "", text, label) for pid, title, bullets, text, label in rows],
    names="product_id,title,bullets,product_text,label",
)
print(query, "| Judged products:", len(rows))
print(candidate_table[0].product_text)

# %% 2. See what BM25 matches
products = load_products(prepared / "development.parquet", prepared / "evaluation.parquet")
bm25 = BM25Index(products)
lexical = bm25.rank_candidates(query, candidate_ids)
print("Query tokens:", tokenize(query))
for rank, item in enumerate(lexical[:5], 1):
    print(rank, round(item.score, 3), bm25.product(item.product_id).title)

# %% 3. Inspect one product vector and reproduce its dense score
checkpoint = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
model = SentenceTransformer(checkpoint, device="cpu")
dense = DenseIndex(model, products, cache_dir=project / "data/embedding-cache",
                   model_key=f"{MODEL}@{REVISION}")
semantic = dense.rank_candidates(query, candidate_ids)
example_id = semantic[0].product_id
query_vector = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
product_vector = dense.embeddings[dense.product_rows[example_id]]
dot_product = float(product_vector @ query_vector)
print("Loaded from disk cache:", dense.cache_hit, "| Catalog matrix:", dense.embeddings.shape)
print("Highest dense match:", example_id, bm25.product(example_id).title)
print("Query vector, first 8 values:", query_vector[:8])
print("Product vector, first 8 values:", product_vector[:8])
print("Dot product:", round(dot_product, 6), "| Dense score:", round(semantic[0].score, 6))
assert np.isclose(dot_product, semantic[0].score, atol=1e-6)

# %% 4. Compare the same 16 products across all three rankings
c = 60
hybrid = reciprocal_rank_fusion(lexical, semantic, c)
bm_positions = {item.product_id: (rank, item.score) for rank, item in enumerate(lexical, 1)}
dense_positions = {item.product_id: (rank, item.score) for rank, item in enumerate(semantic, 1)}
comparison_rows = []
for hybrid_rank, item in enumerate(hybrid, 1):
    pid = item.product_id
    bm_rank, bm_score = bm_positions[pid]
    dense_rank, dense_score = dense_positions[pid]
    comparison_rows.append((pid, labels[pid], bm_rank, bm_score, dense_rank, dense_score,
                            hybrid_rank, item.score, bm25.product(pid).title))
ranking_table = np.rec.fromrecords(comparison_rows, names=(
    "product_id,label,bm25_rank,bm25_score,dense_rank,dense_score,hybrid_rank,rrf_score,title"
))
first = ranking_table[0]
print("First hybrid result:", first.product_id, first.title)
print(f"1/({c}+{first.bm25_rank}) + 1/({c}+{first.dense_rank}) = {first.rrf_score:.6f}")

# %% 5. Search the full catalog with only the query text
bm_top = bm25.search(query, limit=100)
dense_top = dense.search(query, limit=100)
full_hybrid = fuse_retrieved(bm_top, dense_top, c=c, limit=100)
catalog_table = np.rec.fromrecords(
    [(rank, item.product_id, labels.get(item.product_id, "unjudged"), item.score,
      bm25.product(item.product_id).title) for rank, item in enumerate(full_hybrid, 1)],
    names="rank,product_id,label_for_this_query,rrf_score,title",
)
print("Catalog products:", len(products), "| Hybrid results:", len(catalog_table))
for row in catalog_table[:5]:
    print(row.rank, row.product_id, row.label_for_this_query, row.title[:85])
