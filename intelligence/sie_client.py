"""Superlinked Search Inference Engine (SIE) Serverless client for Py2Go."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from dotenv import load_dotenv
from sie_sdk import SIEClient
from sie_sdk.types import Item

DEFAULT_SIE_BASE_URL = "https://api.superlinked.com"
DEFAULT_EMBEDDING_MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"
DEFAULT_RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"


class SIEConfigurationError(ValueError):
    """Raised when required SIE configuration is missing or invalid."""


@dataclass(frozen=True)
class EmbeddingStats:
    """Summary metadata for an embedding batch."""

    model: str
    base_url: str
    item_count: int
    dimensions: int


@dataclass(frozen=True)
class RetrievedPattern:
    """A migration pattern retrieved via SIE embeddings and optionally reranked."""

    pattern_id: str
    title: str
    category: str
    guidance: str
    target_example: str
    embedding_score: float
    rerank_score: float | None
    reranked: bool
    embedding_model: str
    rerank_model: str | None


class SIEMigrationClient:
    """Wrapper around ``sie_sdk.SIEClient`` for Py2Go code intelligence."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = DEFAULT_EMBEDDING_MODEL,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        timeout_s: float = 60.0,
    ) -> None:
        load_dotenv(override=True)

        resolved_key = (
            (api_key or os.getenv("SIE_API_KEY") or "").strip().strip('"').strip("'")
        )
        if not resolved_key:
            raise SIEConfigurationError(
                "SIE_API_KEY is missing. Set it in your .env file before using SIE."
            )

        resolved_url = (
            (base_url or os.getenv("SIE_BASE_URL") or DEFAULT_SIE_BASE_URL)
            .strip()
            .strip('"')
            .strip("'")
        )
        if not resolved_url:
            raise SIEConfigurationError("SIE_BASE_URL cannot be empty.")

        self.base_url = resolved_url
        self.model = model
        self.rerank_model = rerank_model
        self._client = SIEClient(
            self.base_url,
            api_key=resolved_key,
            timeout_s=timeout_s,
        )

    def __enter__(self) -> SIEMigrationClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        is_query: bool | None = None,
        instruction: str | None = None,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Generate dense L2-normalized embeddings for a sequence of texts.

        Returns an array of shape ``(len(texts), dim)``.
        """
        cleaned = [text if text.strip() else " " for text in texts]
        if not cleaned:
            return np.empty((0, 0), dtype=np.float32)
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        vectors: list[np.ndarray] = []
        for start in range(0, len(cleaned), batch_size):
            batch = cleaned[start : start + batch_size]
            items: list[Item] = [Item(text=text) for text in batch]
            results = self._client.encode(
                self.model,
                items,
                output_types=["dense"],
                instruction=instruction,
                is_query=is_query,
            )
            if not isinstance(results, list):
                results = [results]
            for res in results:
                vec = np.asarray(res["dense"], dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec = vec / norm
                vectors.append(vec)

        return np.vstack(vectors)

    def embed_text(
        self,
        text: str,
        *,
        is_query: bool | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Generate a dense L2-normalized embedding vector for a single string."""
        matrix = self.embed_texts(
            [text],
            is_query=is_query,
            instruction=instruction,
            batch_size=1,
        )
        return matrix[0]

    def verify_connection(self) -> EmbeddingStats:
        """Execute a minimal real encode call to confirm SIE Serverless connectivity."""
        vec = self.embed_text("Py2Go SIE connectivity verification")
        return EmbeddingStats(
            model=self.model,
            base_url=self.base_url,
            item_count=1,
            dimensions=int(vec.shape[0]),
        )

    def rank_documents(
        self,
        query: str,
        documents: Sequence[dict[str, Any]],
        *,
        doc_embeddings: np.ndarray | None = None,
        text_key: str = "embedding_text",
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Rank documents semantically against a query using SIE embeddings."""
        if not documents:
            return []
        if not query.strip():
            raise ValueError("Query must not be empty.")

        if doc_embeddings is None:
            texts = [str(doc.get(text_key, "")) for doc in documents]
            doc_embeddings = self.embed_texts(texts, is_query=False)

        if doc_embeddings.shape[0] != len(documents):
            raise ValueError(
                "doc_embeddings row count does not match documents length."
            )

        query_vec = self.embed_text(query, is_query=True)
        scores = doc_embeddings @ query_vec

        k = max(1, min(top_k, len(documents)))
        top_indices = np.argsort(-scores)[:k]
        ranked: list[dict[str, Any]] = []
        for idx in top_indices:
            item = dict(documents[int(idx)])
            item["similarity_score"] = round(float(scores[int(idx)]), 4)
            ranked.append(item)
        return ranked

    def rerank_items(
        self,
        query: str,
        texts: Sequence[str],
    ) -> list[tuple[int, float]]:
        """Score candidate texts against a query using SIE's cross-encoder reranker."""
        if not texts:
            return []
        items = [Item(text=t) for t in texts]
        score_result = self._client.score(
            self.rerank_model,
            Item(text=query),
            items,
        )
        raw_scores = score_result.get("scores", []) if isinstance(score_result, dict) else []
        indexed_scores: list[tuple[int, float]] = []
        for pos, entry in enumerate(raw_scores):
            item_id = str(entry.get("item_id", f"item-{pos}"))
            try:
                orig_idx = int(item_id.split("-")[-1])
            except ValueError:
                orig_idx = pos
            indexed_scores.append((orig_idx, float(entry.get("score", 0.0))))
        indexed_scores.sort(key=lambda pair: pair[1], reverse=True)
        return indexed_scores

    def retrieve_and_rerank_patterns(
        self,
        query: str,
        patterns: Sequence[Any],
        *,
        pattern_embeddings: np.ndarray | None = None,
        candidate_k: int = 5,
        top_k: int = 3,
        use_reranker: bool = True,
    ) -> list[RetrievedPattern]:
        """Retrieve relevant target migration patterns via SIE embeddings and rerank via SIE score."""
        if not patterns:
            return []
        if not query.strip():
            raise ValueError("Query must not be empty.")

        pattern_texts = [p.to_retrieval_text() for p in patterns]
        if pattern_embeddings is None:
            pattern_embeddings = self.embed_texts(pattern_texts, is_query=False)

        query_vec = self.embed_text(query, is_query=True)
        dense_scores = pattern_embeddings @ query_vec

        cand_n = max(1, min(candidate_k, len(patterns)))
        cand_indices = [int(i) for i in np.argsort(-dense_scores)[:cand_n]]

        rerank_map: dict[int, float] = {}
        rerank_used = False
        if use_reranker and cand_indices:
            cand_texts = [pattern_texts[i] for i in cand_indices]
            try:
                reranked_pairs = self.rerank_items(query, cand_texts)
                for local_idx, score in reranked_pairs:
                    if 0 <= local_idx < len(cand_indices):
                        rerank_map[cand_indices[local_idx]] = score
                rerank_used = bool(rerank_map)
            except Exception:
                rerank_used = False

        if rerank_used:
            ordered_indices = sorted(
                cand_indices,
                key=lambda idx: (rerank_map.get(idx, -1.0), float(dense_scores[idx])),
                reverse=True,
            )
        else:
            ordered_indices = cand_indices

        results: list[RetrievedPattern] = []
        for idx in ordered_indices[: max(1, min(top_k, len(ordered_indices)))]:
            pat = patterns[idx]
            results.append(
                RetrievedPattern(
                    pattern_id=pat.pattern_id,
                    title=pat.title,
                    category=pat.category,
                    guidance=pat.guidance,
                    target_example=pat.target_example,
                    embedding_score=round(float(dense_scores[idx]), 4),
                    rerank_score=(
                        round(rerank_map[idx], 4) if idx in rerank_map else None
                    ),
                    reranked=idx in rerank_map,
                    embedding_model=self.model,
                    rerank_model=self.rerank_model if idx in rerank_map else None,
                )
            )
        return results
