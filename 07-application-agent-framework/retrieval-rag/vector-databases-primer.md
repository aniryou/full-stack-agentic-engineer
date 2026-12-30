# Vector Databases: A Comprehensive Primer

*August 2026, with a second check of the pgvector, Faiss and Google Cloud facts on 2026-12-27*

This primer starts from first principles and goes to production. It is for engineers and architects who already know what a machine-learning model is. They want a complete mental model of vector search:

- why vector search exists,
- how the indexes work,
- what turns an index into a database,
- how to build retrieval that gives good results in practice,
- what shape the vendor landscape has,
- and where vector search goes next.

If you already know what an embedding is, go to Part 2. Parts 3 and 4 are the most important parts of the document. Part 3 tells what makes a database different from an index library. Part 4 tells how to build retrieval that works. Part 5 shows the landscape and gives a decision framework.

**Contents**

- Part 1 (Foundations): why vector databases exist, embeddings, metrics, the nearest-neighbor problem
- Part 2 (Indexing): index families, tuning knobs, memory sizing
- Part 3 (From index to database): mutability, freshness, filtering, hybrid search, scale-out
- Part 4 (Building retrieval systems): the pipeline, embedding strategy, evaluation
- Part 5 (The landscape): taxonomy, decision framework, use-case patterns, the map to Google Cloud
- Part 6: Operations, pitfalls, and trends
- Appendix A (Glossary) and Appendix B (Further reading)

---

## Part 1 — Foundations

### 1. Why vector databases exist

Traditional databases answer questions about exact values and ranges: `WHERE customer_id = 42`, `WHERE price < 100`, `WHERE name LIKE 'Jo%'`. They use B-trees, hash indexes and inverted indexes. These structures use the order of the keys or exact token matches.

A full class of modern questions has no exact-match formulation. Some examples are:

- "find documents that mean roughly the same thing as this query"
- "find images that look like this one"
- "find products this user would like"
- "have we seen a support ticket like this before?"

Neural networks answer these questions. They map objects into a high-dimensional vector space, where geometric proximity approximates semantic similarity. Then the database question becomes this: for a query vector, find the $k$ stored vectors that are nearest to it. This is nearest-neighbor search.

```mermaid
flowchart LR
  X(["an input: text,<br/>image, code"]) --> M["embedding<br/>model"]
  M --> V[("stored<br/>vectors")]
  Q([a query]) --> M2["the same<br/>model"]
  M2 --> QV["query vector"]
  subgraph NN["nearest-neighbor search"]
    direction LR
    E["exact k-NN:<br/>brute force"]
    A["ANN index"]
  end
  QV --> NN
  V --> NN
  NN --> K(["the k nearest<br/>vectors"])
```

*An embedding model maps each input to a stored vector, and the same model maps the query to a query vector (§2). Then nearest-neighbor search returns the k stored vectors nearest to the query vector. Exact k-NN compares the query with every vector, and an ANN index gives up some recall for speed (§4).*

Nearest-neighbor search in hundreds or thousands of dimensions defeats every classic index. There is no total order to use, so B-trees fail. There is no exact key to hash, so hash indexes fail. There are no discrete tokens to invert, so inverted indexes fail. Only brute force stays: you compare the query with every vector. This scan costs $O(N \cdot d)$ per query, which is fine for 100k vectors, but not for 100 million at 1,000 queries per second.

Vector databases exist to solve two problems at the same time:

1. **Approximate nearest-neighbor (ANN) search.** Specialized index structures find near-optimal neighbors in sub-linear time. They give up a small quantity of recall to get orders of magnitude more speed.
2. **Everything a database does.** This is persistence, updates and deletes, metadata filtering, consistency guarantees, replication, sharding, access control, backups and day-two operability.

The first problem has thirty years of literature. Most of the complexity in production, and most of the differences between products, are in the second problem.

### 2. Embeddings and vector spaces

An **embedding** is a fixed-length array of floating-point numbers. A model produces it. The model maps an input to a point in $\mathbb{R}^d$. The input can be text, an image, audio, code, the behaviour history of a user, or a molecule. The training of a good embedding model puts inputs with a similar meaning near each other. Usually this training uses contrastive objectives.

Key properties:

- **Dimensionality (d).** Common values are 384, 768, 1024, 1536, 3072 and 4096. A higher d usually carries more information. But it also costs linearly more memory and compute. Models trained with Matryoshka Representation Learning (§13) let you truncate the vector to the first 256 or 512 dimensions, with a small loss of quality.
- **Dense and sparse.** Dense embeddings have a nonzero value in every dimension. Sparse vectors (BM25 term weights, SPLADE, the sparse head of BGE-M3) have tens of thousands of dimensions, and most of the values are zero. Inverted lists serve them, not ANN graphs. Modern systems store both kinds more and more often.
- **Single vector and multi-vector.** Most systems store one vector per item. Late-interaction models (ColBERT for text, ColPali for document images) produce one vector per token or per image patch. That is dozens to hundreds of vectors per item. These models score with MaxSim. They give higher quality on many tasks, but they use much more storage.
- **Model coupling.** You cannot compare vectors from different models, or from different versions of the same model. An embedding has a meaning only relative to the model that produced it. This dependence on the model has large operational consequences (§13).

### 3. Similarity and distance metrics

| Metric | Definition (for vectors $a$, $b$) | Use when |
|---|---|---|
| Cosine similarity | $a \cdot b \,/\, (\lVert a \rVert \, \lVert b \rVert)$ | The direction is important. The magnitude is not. This is the default for most text embeddings. |
| Dot (inner) product | $a \cdot b$ | The training of the model used the dot product. The magnitude carries a signal (for example, item popularity in recsys). This is "Maximum inner-product search" (MIPS). |
| Euclidean (L2) | $\lVert a - b \rVert$ | The training of the model used L2. Some image and scientific embeddings use it. |
| Manhattan (L1) | $\lVert a - b \rVert_1$ | Rare. Some sparse or robustness settings use it. |
| Hamming | number of bits that are different | Binary-quantized vectors. |
| Jaccard | $\operatorname{size}(A \cap B) \div \operatorname{size}(A \cup B)$ | Set-valued data (tags, shingles). |

Two things to know well:

- **If the vectors are L2-normalized (unit length), cosine, dot product and Euclidean give the same ranking.** The reason is that $\lVert a - b \rVert^2 = 2 - 2(a \cdot b)$ on the unit sphere. When you select cosine, most vector databases normalize the vectors at ingest. The normalization turns cosine into a low-cost dot product.
- **Use the metric that the training of the embedding model used.** If you mix metrics, the quality decreases silently, and you get no error.

### 4. The nearest-neighbor problem

**Exact k-NN** (brute force, "flat" search) calculates every distance and keeps the top k. It is embarrassingly parallel. With SIMD (AVX-512, NEON) or GPUs, it is faster than people expect: one node scans a few million 768-d vectors in tens of milliseconds. Exact search is the correct answer more often than vendors admit. It is simple and always gives 100% recall. It supports arbitrary filters with no extra work, and it needs no index build.

**Approximate NN (ANN)** gives up recall to get speed. Here, **Recall@k** means this: of the true k nearest neighbors, what fraction did the index return? Production systems usually aim for 0.90–0.99. We accept less than 1.0 for these reasons:

- **The curse of dimensionality.** In high dimensions, the distances between random points concentrate: the nearest and the farthest neighbors become almost equidistant. Above approximately 20 dimensions, space-partitioning structures such as KD-trees become almost as slow as a linear scan.
- **Real embedding data is not random.** It is on a manifold of much lower dimension, and it has cluster structure. ANN indexes use exactly this structure. This structure is also the reason why a benchmark on synthetic random vectors tells you nothing.

The fundamental trade-off is a triangle. Its three corners are **recall**, **query latency and throughput**, and **memory and build time**. Every index family and every tuning knob moves you around this triangle.

---

## Part 2 — Indexing: how ANN search works

### 5. Index families

**Flat / brute force.** There is no index, and the engine scans everything. It is best for fewer than ~1M vectors and for highly selective filtered queries (scan the filtered subset with brute force). It is also the ground truth when you measure recall. GPU flat search (Faiss GPU, NVIDIA cuVS) extends this to tens of millions of vectors.

**Tree-based (KD-tree, ball tree, random-projection forests).** These indexes partition the space recursively. Annoy (Spotify) builds many random-hyperplane trees and takes the union of their leaves. It is simple, memory-mappable, and immutable after the build. For high-dimensional data, graphs now mostly replace tree indexes.

**Locality-sensitive hashing (LSH).** LSH hashes vectors so that vectors near each other collide with high probability. It uses random hyperplanes for cosine and p-stable distributions for L2. It has elegant sublinear guarantees. But to get high recall in practice, it needs many tables and much memory. Today it is rarely the production choice, except for streaming and near-duplicate detection (SimHash, MinHash).

**Inverted file (IVF) / clustering.** Run k-means to get `nlist` centroids, and assign each vector to the list of its nearest centroid. At query time, find the `nprobe` nearest centroids and scan only their lists. This is the main index of Faiss. The build is low-cost (one k-means pass), and the memory holds only the vectors plus the centroids. IVF also combines with compression (IVF-PQ).

IVF has three weaknesses. Recall depends on the quality of the clusters. Boundary effects occur: a true neighbor can be in a cluster that the query does not probe. Also, the lists need new training when the data distribution drifts. General rules: `nlist` $\approx 4\sqrt{N}$ to $16\sqrt{N}$, and train on at least ~30–50 × `nlist` samples.

> **New on Google Cloud (GA, 2026-10-28).** The ScaNN index of AlloyDB is also a tree of partitions, and it can now have four levels. The four-level index is GA for PostgreSQL 17 and later (AlloyDB release notes). Google's post of 2026-08-20 gives the search cost as $O(N^{1/2})$ with two levels and $O(N^{1/4})$ with four. In [Google's own test](https://cloud.google.com/blog/products/databases/alloydb-scann-index-four-level-tree-improves-vector-search), ten billion vectors gave a p95 latency of at most 51 ms at 95% recall. (verify)

**Graph-based (NSW, HNSW, NSG, Vamana/DiskANN, CAGRA).** Build a proximity graph in which each vector links to a small number of near neighbors and to a few far neighbors. Then search with a greedy traversal: start at a point, and move to the neighbor that is nearest to the query. Do this step again and again, and keep a candidate beam.

**HNSW** (Hierarchical Navigable Small World, by Malkov and Yashunin, 2016) adds a hierarchy of sparser layers for fast coarse navigation, like a skip list. Most vector databases use HNSW as the default, for three reasons. It gives the best recall per millisecond at moderate scale, it supports incremental inserts, and engineers know it well. Its costs are memory (graph links on top of the raw vectors), a slow single-threaded build (approximately $O(N \log N)$ with a large constant), and awkward deletes.

**Disk-resident graphs (DiskANN/Vamana, SPANN).** DiskANN (Microsoft, 2019) builds a single-layer graph, and adds long-range edges on purpose. It keeps a product-quantized copy of every vector in RAM for navigation. It stores the graph and the full-precision vectors on an NVMe SSD. The result is billion-scale search on a single machine with tens of gigabytes of RAM, ~95% recall and single-digit-millisecond latency. Streaming/fresh variants handle inserts and deletes in place.

Azure (Cosmos DB, Bing), pgvectorscale (StreamingDiskANN), Milvus, JVector (Cassandra/Astra) and others use or adapt the design. SPANN uses an approach like that of IVF: the centroids are in memory and the posting lists are on disk.

**Quantization: compression, orthogonal to the choice of index.** Quantization decreases the bytes per vector. Thus more vectors fit in RAM and in cache, and the distance calculations become faster:

- **Scalar quantization (SQ):** float32 to int8 (4×), or to float16/bfloat16 (2×). For most embeddings it is near-lossless. Usually it is the gain that costs nothing.
- **Product quantization (PQ):** divide the vector into `m` sub-vectors. Run k-means in each subspace to get 256 centroids, and store one byte per sub-vector. For example, a 1536-d float vector (6,144 bytes) becomes 96 bytes, which is 64× smaller. The distances come from precomputed lookup tables (asymmetric distance computation). PQ is lossy, so use it with **rescoring**: retrieve 2–5× more candidates with the compressed vectors, then rerank them with the exact vectors from disk. OPQ (a learned rotation applied before PQ) decreases the error.
- **Binary quantization (BQ):** one bit per dimension (the sign). This gives 32× compression, and the distances become Hamming distances (a popcount). With rescoring, it works surprisingly well for high-dimensional (≥768) embeddings. Below ~384 dimensions, it works poorly. **RaBitQ** (2024) gave this method a theoretical basis with provable error bounds, and extended it to multi-bit codes. Its ideas are now the basis of the "binary plus rescore" modes in Elasticsearch (BBQ), Milvus, and others.
- **Matryoshka truncation:** this is not quantization, but it is the same move. Search with the first 256 dims, then rescore with all 1,536.

> **New on Google Cloud (announced 2026-12-03).** The ScaNN index of AlloyDB does [this compression itself](https://cloud.google.com/blog/products/databases/alloydb-scann-index-automatic-vector-compression): principal component analysis (PCA) decreases the dimensions, then SQ8 stores one byte for each. In Google's example, a 1536-d float32 vector (6,144 bytes) becomes 256 bytes in the index, which is 24× smaller. The table keeps the full vectors for the rescoring, and the index build skips PCA if no smaller dimension keeps a high recall. (verify)

![An IVF-PQ index: k-means cells with nlist centroids, of which a query scans only the nprobe nearest, and product quantization, which stores one byte per sub-vector from a codebook of 256 centroids and scores codes with a lookup table.](figures/ivf-pq-index.svg)

*On the left, k-means gives `nlist` centroids, and a query scans only the lists of its `nprobe` nearest centroids. On the right, product quantization divides a vector into `m` sub-vectors and stores one byte per sub-vector: a 1536-d float vector becomes 96 bytes. `IndexIVFPQ` in `vector_stores/minifaiss/pq.py` stores the PQ codes in the lists and scans each probed list with its own lookup table.*

**GPU-native indexes.** NVIDIA cuVS supplies CAGRA, a graph index whose build and search run on the GPU. Its build is usually 10–50× faster than a CPU HNSW build, and you can export its graphs to the CPU HNSW format. Milvus, OpenSearch, Faiss, and Qdrant (build-time) integrate GPU indexing. GPUs are best for bulk index builds and for batch search at high QPS. For latency-sensitive single queries with filters, CPU graphs still dominate.

**Hybrid structures.** Real engines combine these methods. Examples are IVF with an HNSW index over the centroids (Faiss `IVF_HNSW`), HNSW over SQ/PQ/BQ codes, and DiskANN with PQ in memory. Tiered layouts are another example: hot data in RAM, warm data on SSD, cold data in object storage.

Newer indexes go in the same direction. Faiss 1.16.1 (2026-12-04) adds `IndexIVFRaBitQSSD`, an IVF index that divides its RaBitQ codes between RAM and SSD ([changelog](https://github.com/facebookresearch/faiss/blob/main/CHANGELOG.md), verify). Two more items come only from search extracts of the vendors' posts. Weaviate 1.38 made its disk-based HFresh index GA. Qdrant 1.21 builds the HNSW graph of a large new segment with PiPNN by default, not with incremental inserts (verify both).

**Cheat sheet**

| Family | Recall / latency | Memory | Build | Updates | Sweet spot |
|---|---|---|---|---|---|
| Flat | 100% / linear in N | vectors only | none | simple | < 1M vectors, ground truth, heavy filters |
| IVF (-PQ) | good / fast | low with PQ | fast | needs periodic new training | 10M–1B, memory-constrained, batch |
| HNSW | excellent / fastest | high (vectors + graph) | slow | inserts fine, deletes awkward | 100k–100M, low latency |
| DiskANN | very good / fast | low RAM, SSD-heavy | slow | streaming variants | 100M–1B+ on one box, cost-sensitive |
| GPU (CAGRA) | excellent / very fast | GPU memory | very fast | rebuild | bulk builds, high-QPS batch |
| LSH | fair / fast | high | fast | simple | streaming dedup, theory |

### 6. Tuning knobs

![HNSW as three layers: a greedy descent on the sparse upper layers moves to the neighbor nearest to the query, and a beam search of width efSearch on layer 0, where every vector lives with up to 2M links, returns the top-k.](figures/hnsw-layers-search.svg)

*The greedy descent of one HNSW search (§5) starts at the entry point on the top layer. On each upper layer, it moves to the neighbor nearest to the query until no neighbor is nearer (`IndexHNSWFlat._greedy_descend` in `vector_stores/minifaiss/hnsw.py`). On layer 0, where every vector has up to $2\,M$ links, a beam search of width `efSearch` returns the top-k (`_search_layer`).*

**HNSW**

- `M`: the maximum number of links per node per layer, usually 8–64. A common default is 16. A higher M gives better recall, more memory and a slower build. High-dimensional or hard datasets need 32–48.
- `efConstruction`: the beam width during the build (usually 100–500). A higher value gives better graph quality and a slower build. It is a one-time cost, so if you are not sure, select a high value.
- `efSearch` (also named `ef` or `hnsw_ef`): the beam width at query time. It must be $\ge k$, and it is usually 50–500. **This is the runtime recall dial.** Adjust it for each query class. Many systems accept it per request.

**IVF**

- `nlist` (the number of partitions) and `nprobe` (the partitions that a query visits). Recall increases with `nprobe / nlist`. Latency increases approximately linearly with `nprobe`.

**Quantization**

- The quantizer itself, and the oversampling/rescore factor (how many compressed candidates the engine reranks with exact vectors).

**Universal**

- `k`, and the filter. A highly selective filter changes the best strategy completely (§9).

The correct way to adjust the knobs is empirical. Take a representative sample of real queries. Calculate the exact top-k as ground truth (flat search). Then sweep the knobs and plot recall against p99 latency. Never adjust the knobs on latency alone.

### 7. Memory sizing (worked example)

For HNSW, the memory per vector is approximately the sum of these parts:

- $4 \cdot d$ bytes (float32),
- ${\sim}8 \cdot M$ bytes for the layer-0 graph links ($2\,M$ links × 4-byte ids),
- a small overhead for the upper layers.

Ten million vectors, $d = 1536$, $M = 16$:

- Raw float32: 10M × 6,144 B ≈ **61 GB**
- Graph links: 10M × 128 B ≈ 1.3 GB
- Total: approximately **63 GB of RAM** for the index alone, before payloads, replicas and headroom.

The same collection with compression:

- int8 scalar quantization: 10M × (1,536 + 128) ≈ **17 GB**
- binary quantization with rescoring: 10M × (192 + 128) ≈ **3.2 GB** in RAM, and the full-precision vectors on SSD or in object storage for the rescoring
- Matryoshka-truncated to 512 dims + int8: 10M × (512 + 128) ≈ **6.4 GB**

There are two lessons. First, dimensionality and precision dominate the bill. Second, compression is what turns "needs a 128 GB box" into "runs on a laptop". Then add the payload and metadata storage (often larger than the vectors), the write-ahead logs, and one or two replicas.

---

## Part 3 — From index to database

An ANN library (Faiss, hnswlib, USearch) gives you an in-memory index and a search call. A vector *database* must handle everything that occurs after the demo.

### 8. What the database layer adds

**Mutability.** An insert into HNSW is natural, because the build makes the graph with inserts. **A delete is not:** when you remove a node, graph paths break. Thus engines mark deletions with tombstones, filter them out at query time, and periodically rebuild or compact the index. A collection carrying 30% tombstones has worse recall and latency than its size suggests. Monitor the ratio and vacuum the collection.

An update is a delete plus an insert. IVF lists tolerate churn, but they drift away from their centroids.

**Segments and compaction (the LSM pattern).** Most modern engines (Milvus, Qdrant, Weaviate, LanceDB, and the Lucene-based systems) write new vectors into a small mutable "growing" segment. They often search this segment by brute force. Then they seal it into an immutable indexed segment, and they merge segments in the background.

Queries fan out across segments and merge the top-k. The LSM pattern gives fast writes, and immutable index files that are easy to replicate and back up. The cost is the query fan-out and the background CPU.

```mermaid
flowchart LR
  U(["upsert<br/>or delete"]) --> L[("write-ahead<br/>log +<br/>snapshots")]
  L --> G["growing<br/>segment"]
  G -->|seal| S["immutable<br/>indexed<br/>segments"]
  L -->|delete| D["tombstone"]
  D -.-> S
  S -->|"background<br/>merge"| C["compaction<br/>and vacuum"]
```

*A write goes through the write-ahead log into a small mutable segment, and the engine seals that segment into immutable indexed segments. A delete leaves a tombstone that marks rows in the segments (the dotted edge), and the engine filters out these rows at query time. The background merge does the compaction and vacuum.*

**Freshness and consistency.** The question "Is my just-written vector searchable?" has a range of answers. They go from immediately (Postgres/pgvector, single-node Qdrant) to eventually (Pinecone serverless, Milvus at its default level, any sharded system with asynchronous replication). Some engines expose tunable levels (Milvus: Strong, Bounded, Session, Eventual). RAG usually tolerates seconds of lag. It is possible that fraud detection or within-session agent memory does not.

**Durability and transactions.** A write-ahead log plus snapshots is standard. Full ACID transactions over vectors and relational data together exist almost only inside general-purpose databases (Postgres/pgvector, Oracle, SQL Server, Cosmos DB, MongoDB). Purpose-built vector databases usually give per-operation atomicity and eventual cross-shard consistency. These guarantees are fine for most workloads, but know this limit before you rely on the database.

**Payload and metadata storage.** Vectors are pointers to things. The database must store the things (text chunks, document ids, tenant ids, timestamps, ACLs, JSON), index them for filters, and return them with the results. Payload indexing (keyword, numeric range, geo, full-text) is a major difference between products.

**Operability.** This means backup and restore, rolling upgrades, observability (recall drift, segment counts, tombstone ratio, cache hit rates), RBAC, encryption, quotas and multi-region.

### 9. Metadata filtering — the hardest "easy" problem

Almost every real query is "nearest neighbors *where* tenant = X *and* date > Y *and* category in (…)". There are three strategies:

- **Post-filtering.** Run ANN for the top $k'$ ($k' > k$), then drop the results that fail the filter. This is simple. But with a selective filter (for example, 1% of rows match), you either return nothing or need a $k'$ in the hundreds of thousands. Implementations that do not handle this case fail silently and return short result lists.
- **Pre-filtering.** Apply the filter first to get the set of permitted ids, then search only in that set. When the filter is selective, this is exact and simple: brute force over the subset that matches. But when you restrict an HNSW traversal to a sparse permitted set, graph connectivity breaks, and the greedy walk hits dead ends. Thus recall collapses.
- **In-traversal (single-stage) filtering.** Apply the predicate during the graph traversal, but continue the traversal through nodes that do not match, to keep the connectivity. Serious engines do this now. Qdrant's "filterable HNSW" adds more links per payload value. Weaviate implements ACORN (predicate-agnostic expansion). Milvus, Vespa and Pinecone apply filters inline. Lucene-based engines intersect a bitset with the HNSW walk, and use exact search instead when the filter is highly selective.

pgvector shows the post-filter trap and one solution. Before 1.0, its HNSW index applied the filter after the scan by default. With the default `hnsw.ef_search` of 40 and a filter that 10% of the rows match, a query got approximately 4 rows.

From 1.0.0 (2026-12-08), iterative index scans are on by default for HNSW, with `hnsw.iterative_scan = strict_order`. The scan continues until it has sufficient rows or comes to a limit, such as `hnsw.max_scan_tuples` (20,000 by default). On 0.8.x, set `hnsw.iterative_scan` yourself. On 1.0, a query that filters on the distance itself can become slower ([changelog](https://github.com/pgvector/pgvector/blob/v1.0.0/CHANGELOG.md) and [upgrade notes](https://github.com/pgvector/pgvector/blob/v1.0.0/README.md), verify).

Good engines select a strategy for each query from the **estimated filter selectivity**. If the subset is small, they scan it with brute force. If it is large, they use filtered-graph search. If the filter aligns with a partition key, they use partition-scoped search. This selection has a design implication. **If a filter is always present and highly selective (tenant, user, document set), make it a partition or namespace, not a filter.**

```mermaid
flowchart LR
  Q(["query<br/>+ filter"]) --> E{"estimated<br/>filter<br/>selectivity?"}
  E -->|"small"| B["brute force<br/>over the<br/>permitted ids"]
  E -->|"large"| T["filtered-graph<br/>search"]
  E -->|"on a<br/>partition<br/>key"| P["partition-scoped<br/>search"]
  B --> F["fan out to<br/>the segments,<br/>merge top-k"]
  T --> F
  P --> F
  F --> O(["results<br/>+ payload"])
```

*The diamond is the choice for each query: the estimated filter selectivity selects brute force, filtered-graph search or partition-scoped search. Each path then fans out across the segments, merges the per-segment top-k and drops the tombstones (§8).*

### 10. Hybrid search, multi-vector, and reranking

Dense vectors are strong on semantics and weak on exact tokens: product codes, names, rare terms, numbers. Lexical search (BM25) is the reverse. Production retrieval combines them.

```mermaid
flowchart LR
  Q([a query]) --> D["dense ANN:<br/>semantics"]
  Q --> S["BM25 or<br/>learned sparse:<br/>exact tokens"]
  D --> F["Reciprocal<br/>Rank Fusion"]
  S --> F
  F -->|"top 50–200"| R["cross-encoder<br/>rerank"]
  R --> K(["the final k"])
```

*A hybrid query sends the same query to dense ANN and to sparse retrieval, because each side finds what the other side misses. Reciprocal Rank Fusion merges the two ranked lists, and then a cross-encoder reranks the candidates. The full pipeline in §12 also shows the fusion and the rerank.*

**Hybrid search** is dense ANN, plus sparse/lexical retrieval, plus fusion.

- Sparse side: classic BM25 over an inverted index, or *learned sparse* models (SPLADE, Elastic's ELSER, BGE-M3's sparse head). These models add related terms to the text, with learned weights. Thus they capture synonyms and stay friendly to exact matches.
- Fusion: **Reciprocal Rank Fusion** ($\operatorname{score}(d) = \sum_{i} 1 / (k + \operatorname{rank}_{i}(d))$ with $k \approx 60$) is the robust default, because it ignores score scales that are not comparable. Weighted score fusion (normalize each list, then $\alpha \cdot \text{dense} + (1 - \alpha) \cdot \text{sparse}$) gives more control, but it needs calibration.
- Native support: Elasticsearch/OpenSearch, Vespa, Weaviate, Qdrant, Milvus, Pinecone (sparse-dense), Azure AI Search, MongoDB Atlas. pgvector supports hybrid search through a join with `tsvector`.

**Reranking.** ANN returns the top 50–200 by approximate similarity. Then a **cross-encoder** (Cohere Rerank, bge-reranker, Jina, Voyage, or an LLM) scores each (query, document) pair jointly and puts the list in a new order. Rerankers cost more per pair, but they are far more accurate. Most of the quality in a RAG pipeline comes from this stage. Several databases now include reranking as a query step.

> **New on Google Cloud (GA, March 2026).** Agent Retrieval (the former Vector Search 2.0) does the full step in one API. A collection makes the embeddings itself, and one request joins semantic, text and vector searches with weighted RRF. An optional reranker then scores the result, but [the v1 API](https://github.com/googleapis/googleapis/blob/master/google/cloud/vectorsearch/v1/data_object_search_service.proto) accepts only one model, `semantic-ranker-fast@latest`. (verify)

**Multi-vector / late interaction.** ColBERT-style models keep one vector per token and score with MaxSim. For each query token, MaxSim takes the highest similarity to a document token, and then adds these similarities over the query tokens. The quality approaches that of a cross-encoder at near-ANN speed, but the storage is 50–300× that of a single vector. Native multi-vector fields (Vespa, Weaviate, Qdrant, Milvus, LanceDB) support late interaction, usually with compression (token pooling, 2-bit quantization). ColPali/ColQwen apply the idea to page images, and thus document RAG does not need OCR.

### 11. Scale-out: multi-tenancy, sharding, replication, storage tiers

**Multi-tenancy patterns**, in rough order of isolation:

1. Shared collection + `tenant_id` filter. This is the simplest pattern. It depends on the quality of filtered search, and it has a noisy-neighbour risk.
2. Partitions or namespaces in a collection (Pinecone namespaces, Milvus partition keys, Turbopuffer namespaces). This gives low-cost isolation. The scope of a query is one partition.
3. Collection or shard per tenant (Weaviate native multi-tenancy, Qdrant per-tenant shards). This gives strong isolation, and you can offload inactive tenants to cold storage. Be careful with thousands of small indexes.
4. Cluster per tenant. Use it only for enterprise accounts that are regulated or very large.

**Sharding.** The system distributes vectors across shards by id hash (or by partition key). A query goes to every shard, each shard returns its top-k, and the coordinator merges the results (scatter-gather). The latency is equal to that of the slowest shard, and more shards give more fan-out. Partition-aligned routing prevents the fan-out.

**Replication.** It is for availability and read throughput. Immutable segments make replication easy (copy the files). The write path replicates through consensus (Raft) or through a log.

**Storage architectures: the large shift of 2024–2026.**

- *Memory-resident:* everything is in RAM (classic HNSW deployments). This is the fastest architecture and the one with the highest cost.
- *SSD-resident:* DiskANN-style. RAM holds the compressed vectors and the graph metadata.
- *Object-storage-native / serverless:* the vectors and indexes are in S3/GCS/Azure Blob as immutable files. Stateless query nodes fetch and cache what they need, and writes go through a log. A cold query has a higher latency. The latency is hundreds of milliseconds until the cache is warm. But the cost per million vectors decreases by an order of magnitude or more, and idle collections cost almost nothing. Pinecone serverless, Turbopuffer, LanceDB, Chroma Cloud, Milvus's tiered designs, and Amazon S3 Vectors use this pattern.

  This pattern is a good fit for the long tail of many small tenants and bursty agent workloads. It is the incorrect fit for sub-10 ms p99 on hot data, unless you keep the cache warm.

  Milvus 3.0 (July 2026) goes one step more: it searches data in place in a data lake, through external collections (from a search extract, verify).

> **New on Google Cloud (GA, announced 2026-08-07).** [BigQuery](https://cloud.google.com/blog/products/data-analytics/bigquery-search-innovations-unify-structured-unstructured-data) keeps the vectors in the warehouse, beside the rows. A column with `GENERATED ALWAYS AS (AI.EMBED(...))` gets its embeddings asynchronously when the source text changes, and `AI.SEARCH` takes the query as text and uses the same model. The generated column is GA from 2026-06-17 (BigQuery release notes). The hybrid mode (BM25 and RRF) is a Preview from 2026-06-25 (the same notes). (verify)

---

## Part 4 — Building retrieval systems

### 12. The retrieval pipeline end to end

![The retrieval pipeline of §12: the ingest path parses, chunks, embeds and upserts the source content into the vector database, and the query path embeds the query, retrieves candidates from the database, fuses the lists, reranks the candidates and logs the outcomes.](figures/retrieval-pipeline.svg)

*The top row, the ingest path, keeps the raw source as the system of record and writes vectors with the model name and version. The bottom row is the query path, with the typical p95 latency budget of three steps. The warm rerank box marks the reranker, which usually dominates the latency, not the vector database.*

**Ingest**

1. Parse and clean the source content. Keep the raw source as the system of record, not the vector database.
2. Chunk the content (§13), and attach metadata: source, tenant, ACL, timestamps, section titles.
3. Embed in batches: dense, plus sparse or multi-vector if you use them. Record the model name and version with every vector.
4. Upsert with idempotent ids (a hash of the source + the chunk position). Thus a re-run does not make duplicates.

**Query**

1. Optionally, rewrite the query: LLM expansion or decomposition, HyDE, multi-query.
2. Embed the query with the same model. If the model uses a query-side instruction or prefix, include it.
3. Retrieve candidates: dense ANN (plus sparse) with filters, with $k'$ ≈ 50–200.
4. Fuse the lists (RRF), and remove duplicates by source. Apply business rules (recency boosts, ACL checks).
5. Rerank to the final $k$ ≈ 5–20.
6. Assemble the context or return the results. Log the query, the candidates and the outcomes for evaluation.

A typical p95 latency budget is: embedding 20–50 ms, then ANN 5–30 ms, then reranking 50–200 ms. Usually the reranker dominates the latency, not the vector database. Usually the vector database dominates the cost.

### 13. Embedding strategy

**Model choice.** Start from the MTEB/BEIR leaderboards, but measure the models on your own data. For a specific domain, the gaps on a leaderboard are often in the noise. Examine language coverage, maximum input length, dimension, license, and the cost and latency of a self-hosted model against an API. Also examine if a reranker that matches the model exists. Fine-tuning an embedding model on even a few thousand in-domain (query, positive passage) pairs often gives better results than a change to a larger model.

**Asymmetric and symmetric.** Retrieval is asymmetric (short query, long passage). Many models expect different prefixes or instructions for the two sides (`query:` / `passage:`, or an instruction such as "Represent this sentence for searching relevant passages"). If you omit them, you lose several points of recall.

**Chunking.** It is the decision with the most under-investment. The options are:

- fixed token windows with overlap (the baseline),
- sentence- or paragraph-aware chunks,
- structure-aware chunks (headings, tables, code blocks),
- semantic chunks (split where the embedding similarity decreases),
- and "contextual" chunking, which puts a generated summary of the document or section before each chunk, so that the chunk embeds with its context.

A typical sweet spot is 200–500 tokens for question-and-answer tasks, and larger for summarization-style tasks. Store parent/child relations, so that you can match on a small chunk and return its larger parent.

**Dimensions.** More dimensions are not automatically better. Matryoshka-trained models (OpenAI text-embedding-3, Gemini embeddings, Nomic, Jina, and many open models) permit truncation to 256–512 dimensions, at a cost of a few points. The truncation gives a 3–6× reduction in storage and compute. Combine it with int8 or binary quantization for another 4–32×.

**Versioning and migration.** A change of the embedding model means that you must embed everything again, because you cannot mix vectors from two models. Store `embedding_model` and `embedding_version` on every record. Keep the raw text, so that a new embedding pass is a batch job and not a data-recovery exercise.

To migrate, write to a new collection and to the old one at the same time. Then make sure that recall and quality are acceptable. After that, move the traffic to the new collection. Budget for this from day one, because models improve every few months.

**Multimodal.** CLIP- and SigLIP-family models embed images and text into one space. Audio and video encoders do the same. The same database machinery applies, and the payloads point to blobs in object storage.

### 14. Evaluation and benchmarks

Measure three different things, and do not confuse them:

1. **Index quality: recall@k against exact search.** This is only about the ANN approximation. Calculate the ground truth by flat search over a sample of real queries. Aim for ≥ 0.95 for RAG, and higher for dedup and for recsys candidate generation.
2. **Retrieval quality: does the correct material come back?** This needs a labelled set of (query, relevant documents). Metrics: nDCG@k, MRR, precision/recall@k, hit rate. Build the set from real logs plus labels made with LLM help, with spot checks by a person. To start, 200–500 queries are sufficient. This set is the yardstick for decisions about chunking, embedding, hybrid search and reranking.
3. **End-to-end task quality.** For RAG: answer correctness, faithfulness/groundedness, citation accuracy. For recsys: CTR and conversion in A/B tests.

Also, there are the operational metrics: p50/p95/p99 query latency, QPS per node, ingest throughput, index build time, RAM/SSD per million vectors, cost per million queries.

The public benchmarks are:

- **ANN-Benchmarks**: algorithm-level recall/QPS curves on standard datasets.
- **VectorDBBench**: database-level, with filters and streaming inserts.
- **BigANN**: billion-scale challenges, with filtered and streaming tracks.
- **BEIR/MTEB**: embedding and retrieval quality, not databases.

Treat the benchmarks that vendors publish as sales material until you reproduce them on your data.

---

## Part 5 — The landscape

### 15. Taxonomy of options (2026)

The market now has four stable shapes. The names in this section are representative, not exhaustive. The space changes fast, so make sure of the current status and pricing before you commit.

**A. ANN libraries: you put them in your process, and you own persistence and operations.**

- **Faiss** (Meta): the reference toolkit, with flat, IVF, PQ, HNSW and GPU indexes. It has research-grade breadth.
- **hnswlib**: the canonical HNSW implementation. Many databases use it inside.
- **USearch**: a compact, fast HNSW with quantization and many language bindings. It powers the vector indexes in ClickHouse and DuckDB.
- **ScaNN** (Google): anisotropic quantization, with strong results on a CPU. It powers the vector index of AlloyDB.
- **DiskANN/Vamana** (Microsoft), **cuVS/CAGRA** (NVIDIA), **Voyager** (Spotify's successor to Annoy), **Annoy** (legacy).

**B. Purpose-built vector databases.**

- **Milvus / Zilliz Cloud**: distributed and cloud-native, with the broadest index menu (HNSW, IVF, DiskANN, GPU, RaBitQ-style quantizers) and tiered storage. Its design is for billion scale.
- **Qdrant**: written in Rust, with filterable HNSW, rich payload indexing, scalar/binary/product quantization, multi-vector, and GPU-assisted builds. Its single-binary ergonomics are excellent.
- **Weaviate**: written in Go. It has HNSW with PQ/BQ/SQ compression, native multi-tenancy, hybrid BM25 + dense, multi-vector, and modular embedding and reranker integrations.
- **Pinecone**: fully managed and serverless (object-storage-native). It has namespaces, sparse-dense hybrid, and integrated inference and reranking. Its market position is zero-ops.
- **Chroma**: developer-first. It has an embedded mode for prototypes, plus a distributed, Rust-based cloud product.
- **LanceDB**: built on the Lance columnar format. It runs embedded, or serverless on object storage. It is strong for multimodal and versioned datasets.
- **Turbopuffer**: object-storage-native, with a namespace-per-tenant model and hybrid search. It is popular with SaaS products that have very many tenants, and with assistants that write code.
- **Vespa**: older and broader than a "vector DB". It is a full search and ranking engine with HNSW, tensors, multi-vector, and multi-phase ranking. It is the choice when the ranking logic is the product.

**C. Vector search inside general-purpose databases and search engines.** For most teams, this is the default answer.

- **PostgreSQL + pgvector**: HNSW and IVFFlat, half-precision and binary vector types, sparse vectors, and iterative index scans for filtered queries. From 1.0.0, these scans are on by default for HNSW (§9). **pgvectorscale** adds StreamingDiskANN and label-based filtering. It is available on AlloyDB, Aurora, Neon, Supabase, Timescale, and every other managed Postgres. AlloyDB also has a ScaNN index.
- **Elasticsearch / OpenSearch**: Lucene HNSW, and BM25 + learned sparse + dense hybrid. Both systems have BBQ and int8 quantization. OpenSearch also has Faiss and NMSLIB engines and GPU-accelerated index builds. This is the natural choice if you already operate them.
- Also:
  - **MongoDB Atlas Vector Search**
  - **Redis (Query Engine)**
  - **Cassandra / DataStax Astra (JVector)**
  - **ClickHouse**
  - **DuckDB (vss)**
  - **SQLite (sqlite-vec)**
  - **Oracle AI Vector Search**
  - **SQL Server / Azure SQL (native vector type)**
  - **MySQL HeatWave**
  - **Snowflake Cortex Search**
  - **BigQuery vector search** (`VECTOR_SEARCH`, and `AI.SEARCH`, §11)
  - **Databricks Mosaic AI Vector Search**
  - **Azure Cosmos DB (DiskANN)**

**D. Cloud-native managed search and vector services.**

- This group contains **Azure AI Search** (HNSW, hybrid, semantic ranker, agentic retrieval) and Google Cloud **Agent Retrieval** (ScaNN, large scale, §10). Google's price page also has the earlier product, **Vector Search**, with index endpoints that cost money per node hour (2026-12-27, verify). The group also contains **Amazon OpenSearch Serverless** and **Amazon S3 Vectors** (vectors as an S3-native primitive, for low-cost cold and warm storage). Also, **Amazon Bedrock Knowledge Bases** gives managed RAG over the services before it in this list.

The through-line of 2025–2026 is this: vectors moved from a database *category* to a *data type*. Standalone vendors now differentiate on scale, tenancy, and retrieval sophistication, not on the presence of vectors.

### 16. Choosing: a decision framework

Ask these questions, in this order:

1. **Do you need ANN at all?** Under ~1M vectors with modest QPS, flat search is correct, exact, and filter-friendly. Do the flat search in any database that you already have, or in NumPy.
2. **Where does the source-of-truth data live?** If it is in Postgres, Mongo, or Elastic, start with the vector support of that system. One system means one consistency model, one backup, one ACL model, and joins at no cost. Move out only when you hit a *measured* wall: index build time, memory, filtered recall, QPS.
3. **What are the scale and shape?**
   - 1–50M vectors, single tenant, latency-sensitive: HNSW in pgvector, Qdrant, Weaviate, or Elasticsearch.
   - 100M–1B+, high QPS, or GPU builds: Milvus/Zilliz, Vespa, Agent Retrieval.
   - Thousands of tenants, bursty, cost-first: object-storage-native (Turbopuffer, Pinecone serverless, LanceDB, S3 Vectors).
   - Laptop, edge, or prototype: Chroma, LanceDB, sqlite-vec, DuckDB, Faiss.
4. **How complex is retrieval?** For heavy hybrid, complex ranking, or multi-vector, use Vespa, Elastic/OpenSearch, Weaviate, Qdrant, or Milvus.
5. **What is the filtering profile?** For an always-present selective filter, use a partition-based design. For arbitrary rich filters, use engines with in-traversal filtering and payload indexes.
6. **What is your posture for operations?** Think about managed against self-hosted, and about data residency, VPC and compliance. Think about vendor risk: several vendors are venture-funded startups, so examine their longevity. Think about the exit cost. The export of vectors and payloads is easy. But the reproduction of filter and hybrid semantics in another system is not easy.

A useful heuristic for 2026: **treat vector search as a feature of your data platform first and as a separate database second.** The dedicated systems win when scale, tenancy, or retrieval complexity *is* the product.

### 17. Use-case patterns

- **RAG and enterprise search**: chunk-level dense + sparse hybrid, ACL filtering through metadata, reranking, parent-document retrieval. A freshness lag of some seconds is fine.
- **Agent memory**: the system stores episodic (conversation turns), semantic (facts), and procedural (successful tool sequences) memories as vectors with rich metadata: time, user, task, importance. Queries are frequent and small-k, and they have heavy filters by user or session. Retention, decay, and deduplication are important. Per-user namespaces fit well, and freshness in a session must be immediate. Agents also send far more queries per task than a person. This query volume puts stress on per-query latency and cost.
- **Semantic caching**: cache LLM responses with the query embedding as the key. When a near-duplicate query arrives, return the cached answer (with an adjusted similarity threshold). The cache decreases cost and latency. Be careful with over-eager matches on questions that are subtly different.
- **Recommendations / two-tower retrieval**: a user vector queries the item index for candidates (MIPS with dot product), and a heavier ranker comes after this retrieval step. This pattern has high QPS, moderate recall requirements, and frequent new embeddings.
- **Deduplication and near-duplicate detection**: high recall is necessary. This pattern often uses binary or MinHash codes plus rescoring. It is batch-oriented.
- **Anomaly and fraud detection**: the distance to the nearest known-good or known-bad examples is a feature. This pattern needs low latency and streaming inserts.
- **Multimodal search**: image, video, and audio retrieval with CLIP-family embeddings. Large blobs are in object storage.
- **Code search and repository intelligence**: code-specific embeddings, symbol-aware chunking, and hybrid search with exact identifier match. This pattern uses per-repository namespaces.

### On Google Cloud

Google Cloud has vector search in three forms: a managed vector service, vector indexes in its databases, and vector search in the warehouse. The table maps the concepts of this primer to them. The labs of this topic are T0 only, and no concept needs a Google Cloud account.

| Concept (section) | On Google Cloud | Stage | In this repository |
|---|---|---|---|
| Embedding step (§2, §13) | Gemini Embedding 2 on the Gemini platform (the former Vertex AI). It gives 3,072 dimensions. A pgvector index takes at most 2,000 for `vector` and 4,000 for `halfvec`, so truncate the vector or use `halfvec`. EmbeddingGemma 2 is the open-weight model. | GA, 2026-04-22 (model page and release notes). The price page still says Preview (verify) | T0 only, with other models: [`rag-from-scratch/`](rag-from-scratch/README.md) |
| Flat, exact search (§5) | An Agent Retrieval collection with no index does exact k-NN. | GA, March 2026 | T0 only: [`flat.py`](vector_stores/minifaiss/flat.py) |
| IVF and ScaNN (§5) | The ScaNN index of AlloyDB, and the ScaNN index of Agent Retrieval. | GA. Four levels in AlloyDB: GA, 2026-10-28, for PostgreSQL 17 and later | T0 only: [`ivf.py`](vector_stores/minifaiss/ivf.py) |
| HNSW (§5, §6) | pgvector on Cloud SQL (0.8.7 for PostgreSQL 13 and later, the extensions page of 2026-12-22) and on AlloyDB. | GA | T0: [`hnsw.py`](vector_stores/minifaiss/hnsw.py). T3: [the deploy of the memory lab](../agent-memory/memory-lab/deploy/gcp/README.md) |
| Index on SSD (§5, §11) | The storage-optimized mode of Agent Retrieval: each capacity unit includes 1 TB of SSD. | GA, March 2026 | not in a lab |
| Quantization (§5, §7) | PCA and SQ8 in the ScaNN index of AlloyDB. | announced 2026-12-03 | T0 only: [`pq.py`](vector_stores/minifaiss/pq.py) |
| Filtering (§9) | Agent Retrieval filters inside the index, on the fields that you list in `filter_fields`. With an index, it rejects most unsupported filters, but it ignores some silently. On Cloud SQL, set `hnsw.iterative_scan` yourself while pgvector is 0.8.x. | GA | T0 only: [the filter trap in notebook 04](embeddings-lab/notebooks/04_vector_search.ipynb) |
| Hybrid search and RRF (§10) | Weighted RRF in Agent Retrieval, and the hybrid mode of BigQuery. | GA. The BigQuery mode: Preview, 2026-06-25 | T0 only: [notebook 03](rag-from-scratch/notebooks/03_hybrid_search.ipynb) |
| Reranking (§10) | The ranking API, with `semantic-ranker-default-005` and `semantic-ranker-fast-005`. | the API: GA (2024-05-31). The 005 models: release date 2026-09-01 | T0 only: [notebook 04](rag-from-scratch/notebooks/04_reranking.ipynb) |
| Vectors beside the rows (§15, C) | BigQuery, AlloyDB, Cloud SQL, and k-NN search in Firestore. | GA | not in a lab, except Cloud SQL (HNSW row) |
| Managed pipeline (§12) | RAG Engine. Its serverless mode is new. | serverless: Preview, 2026-04-03, in `us-central1` only | T0 only: the notebooks of [`rag-from-scratch/`](rag-from-scratch/README.md) write each step by hand |

The decision is question 2 of §16: where is the source of truth?

- If the rows are in PostgreSQL, start with pgvector on Cloud SQL. Think about AlloyDB when the memory of the HNSW index is the measured limit, because its ScaNN index compresses the vectors.
- If the rows are in BigQuery and the queries are analytical, keep the vectors there.
- If retrieval is a service of its own, with hybrid search and reranking, use Agent Retrieval.

An index of Agent Retrieval does not scale to zero. The minimum is one replica, and the default is two. On 2026-12-27, one capacity unit of the performance mode (2 GB of RAM) cost \$0.065 per hour. One unit of the storage-optimized mode cost \$2.30 per hour. The [price page](https://cloud.google.com/products/gemini-enterprise-agent-platform/pricing) bills the storage and the operations separately.

For a small collection, exact search with no index prevents the cost of the replicas. But each query then has its own cost. It is one read operation for each batch of 100 objects in the scan, plus one for each document in the result. 100,000 read operations cost \$0.06, and 100,000 write operations cost \$0.18.

Checked 2026-12-27 (verify).

---

## Part 6 — Operations, pitfalls, and trends

### 18. Operating a vector database in production

- **Capacity planning.** Decide the quantization strategy at the start. Then size RAM and SSD from §7. Keep 2× headroom for index rebuilds and migrations.
- **Index lifecycle.** Build the index offline where possible (GPU, or CPU builds with a high `efConstruction`), and swap it atomically. Schedule compaction and vacuum. Alert on the tombstone ratio and the segment count.
- **Recall monitoring.** Sample queries daily, calculate the exact ground truth, and track recall@k over time. Recall decreases silently with deletes, distribution drift, and stale IVF centroids.
- **Embedding drift and model upgrades.** Pin the model versions and keep the raw text. Do a test run of the migration to new embeddings before you need it.
- **Security.** Use tenant isolation. Where the isolation must be hard, use partitions, not filters. Put row- or document-level ACLs in the metadata, and enforce them at query time. Use encryption at rest, private networks, and audit logs. Treat the embeddings themselves as sensitive: inversion attacks recover a large fraction of the source text from a vector.
- **Cost levers**, in rough order of impact: dimensions, quantization, storage tier, replica count, reranker calls.
- **Backups and disaster recovery.** Take snapshots of the immutable segments together with the payload store. Do a test of the restores, and include the index rebuild time in the test.

### 19. Common pitfalls

1. You use an incorrect or mismatched distance metric, or you use unnormalized vectors under cosine.
2. You use the vector database as the system of record, and you lose the raw text and metadata.
3. You never measure recall, and you adjust `ef` or `nprobe` on latency alone.
4. You use post-filtering with selective filters, and you get empty or truncated result sets.
5. You ignore the accumulation of tombstones and the index degradation after heavy deletes.
6. You make chunks too large (diluted embeddings) or too small (no context), and you use no parent retrieval.
7. You forget the query and passage instruction prefixes.
8. You mix embeddings from different models or versions in one collection.
9. You skip the reranker and blame the database for irrelevant results.
10. You size RAM for float32 when int8 or binary with rescoring gives quality that you cannot distinguish from float32 quality.
11. You assume that vector similarity equals relevance. Recency, authority, and ACLs still need explicit logic.
12. You model tenants as a filter when partitions are correct for them (or the reverse, for thousands of small tenants).
13. You run benchmarks on synthetic random vectors. These vectors do not have the manifold structure of real data, so the results do not transfer.
14. You ignore the cold-start latency in serverless and object-storage designs.
15. You trust benchmarks that vendors run. Each major vendor publishes a suite that flatters its own architecture.

### 20. Where things are heading (2025–2026)

- **Vector search is a feature, not a category.** Every major relational, document, and analytical database ships vector types and ANN indexes. Standalone vendors differentiate on scale, tenancy, and retrieval sophistication.
- **Quantization by default.** Binary or int8 with rescoring (RaBitQ-family methods) becomes the out-of-the-box path more and more. Float32 in RAM is now the exception.
- **Storage–compute separation.** Object-storage-native architectures with local caches win on cost for the long tail more and more. Tiered hot/warm/cold storage gradually becomes table stakes.
- **GPU-accelerated index builds** remove the largest operational pain of HNSW.
- **Better filtered search.** ACORN-style graphs, partition-aware planners, and cost-based selection between brute force and graph traversal now make the historical gap between vector and relational query planning smaller.
- **Multi-vector and late interaction** move from research to product, especially for visual document retrieval.
- **Agentic retrieval.** Agents send many small, iterative, filtered queries, not one large query. This query pattern puts pressure on per-query latency, freshness, per-user namespaces, and "memory" APIs on top of vector stores.
- **Retrieval survives long context.** Million-token windows change *how much* you retrieve, not *if* you retrieve. Cost, latency, freshness, and access control keep retrieval in the loop.
- **Learned sparse + dense hybrid** is the default retrieval stack, with LLM-based rerankers where the latency budget permits.
- **Edge and on-device vector search** (SQLite/DuckDB extensions, embedded engines) is for data that cannot leave the device or the premises.

---

## Appendix A — Glossary

- **ANN**: approximate nearest-neighbor search.
- **Recall@k**: the fraction of the true top-k neighbors that an approximate method returns.
- **HNSW**: Hierarchical Navigable Small World graph index.
- **IVF**: inverted file index. It makes clusters, then probes a few clusters.
- **PQ / SQ / BQ**: product / scalar / binary quantization.
- **RaBitQ**: a quantization method with provable error bounds. It is the basis of several "binary + rescore" implementations.
- **DiskANN / Vamana**: an SSD-resident graph index and its graph construction algorithm.
- **efSearch / nprobe**: the runtime recall dials for HNSW / IVF.
- **Rescoring (refinement)**: reranking of the compressed-vector candidates with exact vectors.
- **RRF**: reciprocal rank fusion, which combines ranked lists.
- **BM25 / SPLADE**: a classic lexical score function / learned sparse retrieval.
- **Cross-encoder**: a model that scores a (query, document) pair jointly. Reranking uses it.
- **Late interaction / ColBERT / MaxSim**: multi-vector retrieval and its score function.
- **MRL (Matryoshka)**: embeddings whose first dimensions form a usable shorter embedding.
- **Tombstone**: a deletion marker in an immutable index segment.
- **Scatter-gather**: send a query to all shards and merge the top-k.
- **MIPS**: maximum inner-product search.
- **ACORN**: a filtered-graph-search technique that keeps the HNSW traversal connected under arbitrary predicates.

## Appendix B — Further reading

- Malkov and Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs* (2016), arXiv:1603.09320
- Subramanya et al., *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node* (NeurIPS 2019)
- Jégou, Douze and Schmid, *Product Quantization for Nearest Neighbor Search* (IEEE TPAMI 2011)
- Guo et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization*, ScaNN (ICML 2020)
- Gao and Long, *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound* (SIGMOD 2024)
- Patel et al., *ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data* (SIGMOD 2024)
- Kusupati et al., *Matryoshka Representation Learning* (NeurIPS 2022)
- Khattab and Zaharia, *ColBERT* (SIGIR 2020), and Faysse et al., *ColPali* (2024)
- Douze et al., *The Faiss library* (2024), arXiv:2401.08281
- Pan, Wang and Li, *Survey of Vector Database Management Systems* (VLDB Journal 2024)
- ANN-Benchmarks (ann-benchmarks.com), VectorDBBench, and the BigANN benchmark, for reproducible comparisons
