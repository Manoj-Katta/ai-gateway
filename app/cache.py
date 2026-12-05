import asyncio
import time
import uuid

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)

from app.config import (
    CACHE_TTL_SECONDS,
    COLLECTION_NAME,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    QDRANT_HOST,
    QDRANT_PORT,
    estimate_tokens,
)

embedder = None
embed_lock: asyncio.Lock = None
qdrant: AsyncQdrantClient = None

KEYWORD_FIELDS = ("org_id", "model", "ctx_hash")


async def init_cache():
    global embedder, embed_lock, qdrant
    # Imported here so tests (and tools) can use this module without torch installed.
    from sentence_transformers import SentenceTransformer

    embed_lock = asyncio.Lock()
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    qdrant = AsyncQdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    await ensure_collection()


async def ensure_collection():
    collections = await qdrant.get_collections()
    if not any(c.name == COLLECTION_NAME for c in collections.collections):
        await qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    # Payload indexes keep filtered lookups fast. Creating one that exists is a no-op.
    for field in KEYWORD_FIELDS:
        await qdrant.create_payload_index(
            COLLECTION_NAME, field_name=field, field_schema=PayloadSchemaType.KEYWORD
        )
    await qdrant.create_payload_index(
        COLLECTION_NAME, field_name="ts", field_schema=PayloadSchemaType.FLOAT
    )


async def close_cache():
    if qdrant:
        await qdrant.close()


def fits_embedding_window(text: str) -> bool:
    """True when the embedder sees the whole text.

    The embedder truncates input past max_seq_length (256 word pieces for
    MiniLM), so two long prompts that only differ after that point would get
    identical vectors and a false cache hit.
    """
    limit = getattr(embedder, "max_seq_length", None)
    tokenizer = getattr(embedder, "tokenizer", None)
    if not limit:
        return True
    if tokenizer is not None:
        n_tokens = len(tokenizer(text, add_special_tokens=True)["input_ids"])
    else:
        n_tokens = estimate_tokens(text)
    return n_tokens <= limit


async def encode_prompt(text: str) -> list[float]:
    """Serialize PyTorch inference to prevent CPU thread contention."""
    async with embed_lock:
        vec = await asyncio.to_thread(embedder.encode, text, normalize_embeddings=True)
        return vec.tolist()


def _scope_filter(org_id: str, model: str, ctx_hash: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(key="org_id", match=MatchValue(value=org_id)),
            FieldCondition(key="model", match=MatchValue(value=model)),
            FieldCondition(key="ctx_hash", match=MatchValue(value=ctx_hash)),
            FieldCondition(key="ts", range=Range(gte=time.time() - CACHE_TTL_SECONDS)),
        ]
    )


async def query_semantic_cache(
    vector: list[float], org_id: str, model: str, ctx_hash: str
):
    """Nearest cached answer from the same org, model and conversation context."""
    return await qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        query_filter=_scope_filter(org_id, model, ctx_hash),
        limit=1,
    )


async def upsert_cache_record(
    org_id: str,
    model: str,
    ctx_hash: str,
    prompt: str,
    response: str,
    vector: list[float],
):
    await qdrant.upsert(
        collection_name=COLLECTION_NAME,
        wait=True,
        points=[
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "org_id": org_id,
                    "model": model,
                    "ctx_hash": ctx_hash,
                    "prompt": prompt,
                    "response": response,
                    "ts": time.time(),
                },
            )
        ],
    )
