"""Local FastEmbed wrapper using `BAAI/bge-small-en-v1.5` ONNX embeddings."""

from functools import lru_cache

from fastembed import TextEmbedding

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EXPECTED_BGE_SMALL_DIM = 384
QUERY_EMBED_CACHE_MAXSIZE = 64


class LocalEmbedder:
    """Reusable local embedding model backed by FastEmbed (no PyTorch or external API)."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: str | None = None,
    ) -> None:
        cleaned_name = model_name.strip()
        if not cleaned_name:
            raise ValueError("embedding model_name must not be empty.")
        self._model_name = cleaned_name
        self._model = TextEmbedding(model_name=cleaned_name, cache_dir=cache_dir)
        self._embedding_dim = self._resolve_embedding_dim()
        model = self._model

        @lru_cache(maxsize=QUERY_EMBED_CACHE_MAXSIZE)
        def _cached_query_embed(cleaned_query: str) -> tuple[float, ...]:
            if hasattr(model, "query_embed"):
                vector = next(iter(model.query_embed(cleaned_query)))
            else:
                vector = next(iter(model.embed([cleaned_query])))
            return tuple(vector.astype("float32").tolist())

        self._cached_query_embed = _cached_query_embed

    def _resolve_embedding_dim(self) -> int:
        if hasattr(TextEmbedding, "get_embedding_size"):
            return int(TextEmbedding.get_embedding_size(self._model_name))
        if self._model_name == DEFAULT_EMBEDDING_MODEL:
            return EXPECTED_BGE_SMALL_DIM
        sample_vec = next(iter(self._model.embed(["dimension probe"])))
        return len(sample_vec)

    @property
    def model_name(self) -> str:
        """Configured FastEmbed model identifier."""
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        """Vector dimensionality produced by this embedding model."""
        return self._embedding_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunk strings into float32-precision Python lists."""
        if not texts:
            return []
        return [vector.astype("float32").tolist() for vector in self._model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single non-empty search query into a fresh Python float list."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query text must not be empty.")
        return list(self._cached_query_embed(cleaned))
