-- Replace the IVFFlat index on Jina embeddings with HNSW.
--
-- IVFFlat was created with 100 lists while the table was nearly empty, and
-- queries probe only 1 list by default. After filtering by user, semantic
-- search often returned no results at all (153 chunks across 100 lists).
-- HNSW needs no training data, stays accurate as rows are added, and the
-- search query enables pgvector 0.8 iterative scans for filtered searches.
DROP INDEX IF EXISTS idx_content_chunks_jina_embedding;

CREATE INDEX IF NOT EXISTS idx_content_chunks_jina_embedding_hnsw
	ON content_chunks
	USING hnsw (jina_embedding vector_cosine_ops)
	WHERE jina_embedding IS NOT NULL;
