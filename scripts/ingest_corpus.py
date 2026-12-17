"""Ingest the first 100 Open RAG Benchmark (arXiv) papers into Qdrant.

Chunking follows the README: split by section, then RecursiveCharacterTextSplitter
(1500 chars / 300 overlap) for sections longer than 1500 chars. Dense vectors come
from OpenAI embeddings (1024-d), sparse vectors from Qdrant/bm25 (hybrid retrieval).

Usage:
  QDRANT_HOST=localhost QDRANT_PORT=6333 python scripts/ingest_corpus.py [corpus_dir]
"""
import json
import sys
import uuid
from pathlib import Path

from fastembed import SparseTextEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from Research_agent.backend.AI_architecture.openai_embeddings import OpenAIEmbedder
from Research_agent.backend.core.config import embedding_model, qdrant

N_PAPERS = 100
CHUNK_SIZE, CHUNK_OVERLAP = 1500, 300
BATCH = 128

corpus_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/open_ragbench/pdf/arxiv/corpus")
files = sorted(corpus_dir.glob("*.json"))[:N_PAPERS]
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

chunks = []
for f in files:
    paper = json.loads(f.read_text(encoding="utf-8"))
    for section in paper.get("sections", []):
        text = section.get("text", "")
        if not text.strip():
            continue
        parts = splitter.split_text(text) if len(text) > CHUNK_SIZE else [text]
        for idx, part in enumerate(parts):
            chunks.append({
                "text": f"Paper Title :{paper['title']}\n{part}" if len(text) > CHUNK_SIZE else text,
                "paper_id": paper["id"],
                "paper_title": paper["title"],
                "section_id": section.get("section_id"),
                "chunk_index": idx,
            })
print(f"{len(files)} papers -> {len(chunks)} chunks")

client = QdrantClient(host=qdrant.HOST, port=qdrant.PORT, timeout=300)
name = qdrant.TEXT_COLLECTION_NAME
if client.collection_exists(name):
    client.delete_collection(name)
client.create_collection(
    name,
    vectors_config={"dense": models.VectorParams(size=embedding_model.dense_dimensions, distance=models.Distance.COSINE)},
    sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
)

dense = OpenAIEmbedder(embedding_model.dense_text_model, embedding_model.dense_dimensions)
bm25 = SparseTextEmbedding(model_name=embedding_model.sparse_text_model)

for i in range(0, len(chunks), BATCH):
    batch = chunks[i:i + BATCH]
    texts = [c["text"] for c in batch]
    dvecs = dense.encode(texts)
    svecs = list(bm25.embed(texts))
    client.upsert(name, points=[
        models.PointStruct(
            id=str(uuid.uuid4()),
            payload=c,
            vector={
                "dense": dv.tolist(),
                "sparse": models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist()),
            },
        )
        for c, dv, sv in zip(batch, dvecs, svecs)
    ])
    print(f"  {min(i + BATCH, len(chunks))}/{len(chunks)}")

print("points in collection:", client.count(name).count)
