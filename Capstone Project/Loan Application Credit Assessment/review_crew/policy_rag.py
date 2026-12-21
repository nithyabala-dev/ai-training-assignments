from functools import lru_cache
import re
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

POLICY_DIR = Path(__file__).parent / "policies"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

BM25_TOP_K = 8
VECTOR_TOP_K = 8
FINAL_TOP_K = 5

RRF_K = 60


# ============================================================
# DATA MODEL
# ============================================================

@dataclass
class PolicyChunk:
    chunk_id: str
    text: str
    policy_id: str
    source: str
    page: int


# ============================================================
# REGULAR EXPRESSIONS
# ============================================================

POLICY_ID_PATTERN = re.compile(
    r"\bPOL-[A-Z0-9]+(?:-[A-Z0-9]+)+\b",
    re.IGNORECASE
)

POLICY_HEADING_PATTERN = re.compile(
    r"(?im)^\s*(POL-[A-Z0-9]+(?:-[A-Z0-9]+)+)"
    r"\s*[—–-]\s*(.+?)\s*$"
)

TEST_SCENARIO_PATTERN = re.compile(
    r"\bRAG\s+development\s+test\s+scenarios\b",
    re.IGNORECASE
)


# ============================================================
# DOCUMENT EXTRACTION
# ============================================================

def _read_pdf(file_path: Path) -> list[tuple[int, str]]:
    """
    Extract text from a PDF page by page.

    Returns:
        List of (page_number, page_text) tuples.
    """

    reader = PdfReader(str(file_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append((page_number, text))

    return pages


def _read_text_file(file_path: Path) -> list[tuple[int, str]]:
    """
    Read a TXT or Markdown file.

    Treats the entire file as one logical page.
    """

    text = file_path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    return [(1, text)] if text.strip() else []


def _read_document(file_path: Path) -> list[tuple[int, str]]:
    """
    Select the appropriate document reader.
    """

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return _read_pdf(file_path)

    if extension in [".txt", ".md"]:
        return _read_text_file(file_path)

    return []


# ============================================================
# CLEANING AND FILTERING
# ============================================================

def _clean_text(text: str) -> str:
    """
    Normalize extracted document text.
    """

    text = text.replace("\x00", " ")
    text = text.replace("\u00a0", " ")

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


def _remove_test_scenarios(text: str) -> str:
    """
    Remove development test scenarios from the document.

    The synthetic manual contains test prompts that should
    not be treated as actual policy passages.
    """

    match = TEST_SCENARIO_PATTERN.search(text)

    if match:
        text = text[:match.start()]

    return text.strip()


# ============================================================
# POLICY SECTION SPLITTING
# ============================================================

def _split_policy_sections(
    page_text: str
) -> list[tuple[str, str]]:
    """
    Split a page into policy sections.

    Each section inherits its policy ID from its heading.

    Returns:
        List of (policy_id, section_text) tuples.
    """

    page_text = _remove_test_scenarios(page_text)
    page_text = _clean_text(page_text)

    if not page_text:
        return []

    matches = list(
        POLICY_HEADING_PATTERN.finditer(page_text)
    )

    if not matches:
        # No policy heading found on this page.
        # Keep the text as a general passage.
        return [("", page_text)]

    sections = []

    # Include any text before the first policy heading.
    if matches[0].start() > 0:
        preamble = page_text[:matches[0].start()].strip()

        if preamble:
            sections.append(("", preamble))

    # Extract each policy section.
    for index, match in enumerate(matches):

        section_start = match.start()

        if index + 1 < len(matches):
            section_end = matches[index + 1].start()
        else:
            section_end = len(page_text)

        section_text = page_text[
            section_start:section_end
        ].strip()

        policy_id = match.group(1).upper()

        if section_text:
            sections.append(
                (policy_id, section_text)
            )

    return sections


# ============================================================
# CHUNKING
# ============================================================


def _split_into_chunks(
    text: str,
    policy_id: str,
    source: str,
    page: int
) -> list[PolicyChunk]:
    """
    Split a policy section into chunks without breaking words.

    Chunk IDs include the policy ID to ensure uniqueness.
    """

    text = text.strip()

    if not text:
        return []

    chunks = []

    start = 0
    chunk_number = 1

    # Make the policy ID part of the chunk identifier.
    policy_slug = policy_id if policy_id else "GENERAL"

    while start < len(text):

        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):

            sentence_boundary = max(
                text.rfind(". ", start, end),
                text.rfind("? ", start, end),
                text.rfind("! ", start, end),
                text.rfind("\n", start, end)
            )

            if sentence_boundary > start + CHUNK_SIZE // 2:
                end = sentence_boundary + 1

        chunk_text = text[start:end].strip()

        if chunk_text:

            chunk_id = (
                f"{Path(source).stem}_"
                f"{policy_slug}_"
                f"p{page}_c{chunk_number}"
            )

            chunks.append(
                PolicyChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    policy_id=policy_id,
                    source=source,
                    page=page
                )
            )

            chunk_number += 1

        if end >= len(text):
            break

        # Calculate overlap and move to the next word boundary.
        next_start = max(start + 1, end - CHUNK_OVERLAP)

        while (
            next_start < end
            and not text[next_start].isspace()
        ):
            next_start += 1

        start = next_start

    return chunks



# ============================================================
# LOAD POLICY DOCUMENTS
# ============================================================

def load_policy_documents() -> list[PolicyChunk]:
    """
    Load supported policy documents recursively.

    Supported formats:
        PDF
        TXT
        Markdown

    Each page is split into policy sections before chunking.
    """

    if not POLICY_DIR.exists():
        raise FileNotFoundError(
            f"Policy directory not found: {POLICY_DIR}"
        )

    all_chunks = []

    supported_extensions = {
        ".pdf",
        ".txt",
        ".md"
    }

    files = sorted(
        file_path
        for file_path in POLICY_DIR.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in supported_extensions
    )

    for file_path in files:

        pages = _read_document(file_path)

        for page_number, page_text in pages:

            sections = _split_policy_sections(page_text)

            for policy_id, section_text in sections:

                chunks = _split_into_chunks(
                    text=section_text,
                    policy_id=policy_id,
                    source=file_path.name,
                    page=page_number
                )

                all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(
            "No policy content was extracted. "
            "Check the documents in the policies directory."
        )

    return all_chunks

@lru_cache(maxsize=1)
def get_policy_chunks() -> tuple[PolicyChunk, ...]:
    """
    Load and cache policy chunks.

    Documents are loaded only once during the process.
    Restart the application after modifying policy files.
    """

    return tuple(load_policy_documents())
# ============================================================
# TEXT TOKENIZATION
# ============================================================

def _tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase alphanumeric tokens.
    """

    return re.findall(
        r"[a-zA-Z0-9]+",
        text.lower()
    )


# ============================================================
# EMBEDDING MODEL
# ============================================================

@lru_cache(maxsize=1)
def _get_embedding_model():
    """
    Load the Sentence Transformer model only once.
    """

    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=2)
def _get_document_embeddings(
    document_texts: tuple[str, ...]
) -> np.ndarray:
    """
    Generate and cache document embeddings.

    The tuple of document texts acts as the cache key.
    If the document content changes, new embeddings
    are generated automatically.
    """

    model = _get_embedding_model()

    embeddings = model.encode(
        list(document_texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings


# ============================================================
# BM25 RETRIEVAL
# ============================================================

def _bm25_search(
    query: str,
    chunks: list[PolicyChunk]
) -> list[tuple[int, float]]:
    """
    Retrieve relevant chunks using BM25.

    Only chunks with positive BM25 scores are returned.
    """

    tokenized_documents = [
        _tokenize(chunk.text)
        for chunk in chunks
    ]

    tokenized_query = _tokenize(query)

    if not tokenized_query:
        return []

    bm25 = BM25Okapi(tokenized_documents)

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        if score <= 0:
            continue

        results.append(
            (int(index), score)
        )

        if len(results) >= BM25_TOP_K:
            break

    return results


# ============================================================
# VECTOR RETRIEVAL
# ============================================================

def _vector_search(
    query: str,
    chunks: list[PolicyChunk]
) -> list[tuple[int, float]]:
    """
    Retrieve relevant chunks using semantic similarity.

    Uses normalized embeddings and cosine similarity,
    calculated through the dot product.
    """

    if not chunks:
        return []

    model = _get_embedding_model()

    document_texts = tuple(
        chunk.text for chunk in chunks
    )

    document_embeddings = _get_document_embeddings(
        document_texts
    )

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    similarities = np.dot(
        document_embeddings,
        query_embedding
    )

    ranked_indices = np.argsort(similarities)[::-1]

    results = []

    for index in ranked_indices[:VECTOR_TOP_K]:

        results.append(
            (
                int(index),
                float(similarities[index])
            )
        )

    return results


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def _reciprocal_rank_fusion(
    bm25_results: list[tuple[int, float]],
    vector_results: list[tuple[int, float]]
) -> dict[int, float]:
    """
    Combine BM25 and vector rankings using RRF.

    RRF score:
        1 / (k + rank)

    A chunk appearing in both retrieval results receives
    contributions from both ranking lists.
    """

    fused_scores = {}

    for rank, (index, _) in enumerate(
        bm25_results,
        start=1
    ):

        fused_scores[index] = (
            fused_scores.get(index, 0.0)
            + 1.0 / (RRF_K + rank)
        )

    for rank, (index, _) in enumerate(
        vector_results,
        start=1
    ):

        fused_scores[index] = (
            fused_scores.get(index, 0.0)
            + 1.0 / (RRF_K + rank)
        )

    return fused_scores


# ============================================================
# MAIN RETRIEVAL FUNCTION
# ============================================================

def search_credit_policy(
    query: str
) -> list[dict[str, str]]:
    """
    Search credit policies using hybrid retrieval.

    Retrieval pipeline:
        1. Load policy documents.
        2. Retrieve candidates using BM25.
        3. Retrieve candidates using semantic vectors.
        4. Combine rankings using RRF.
        5. Return the top matching policy passages.

    Public interface retained for existing integration.
    """

    if not query or not query.strip():
        return []

    chunks = list(get_policy_chunks())

    # BM25 retrieval
    bm25_results = _bm25_search(
        query=query,
        chunks=chunks
    )

    # Semantic vector retrieval
    vector_results = _vector_search(
        query=query,
        chunks=chunks
    )

    # Reciprocal Rank Fusion
    fused_scores = _reciprocal_rank_fusion(
        bm25_results=bm25_results,
        vector_results=vector_results
    )

    # Detect an explicitly requested policy ID.
    requested_ids = {
        match.upper()
        for match in POLICY_ID_PATTERN.findall(query)
    }

    # Sort by RRF score.
    ranked_indices = sorted(
        fused_scores,
        key=lambda index: fused_scores[index],
        reverse=True
    )

    # Give an exact policy-ID match priority.
    if requested_ids:
        ranked_indices.sort(
            key=lambda index: (
                chunks[index].policy_id not in requested_ids,
                -fused_scores[index]
            )
        )

    results = []

    for index in ranked_indices[:FINAL_TOP_K]:

        chunk = chunks[index]

        results.append(
            {
                "policy_id": (
                    chunk.policy_id
                    if chunk.policy_id
                    else "GENERAL"
                ),
                "rule": chunk.text,
                "source": chunk.source,
                "page": str(chunk.page),
                "chunk_id": chunk.chunk_id,
                "rrf_score": str(
                    round(fused_scores[index], 6)
                )
            }
        )

    return results


# ============================================================
# RETRIEVAL DIAGNOSTICS
# ============================================================

def debug_retrieval(query: str) -> dict:
    """
    Display BM25, vector and RRF results separately.

    Useful for debugging retrieval quality.
    Does not change the public search function.
    """

    if not query or not query.strip():
        return {
            "bm25": [],
            "vector": [],
            "rrf": []
        }

    chunks = list(get_policy_chunks())

    bm25_results = _bm25_search(
        query,
        chunks
    )

    vector_results = _vector_search(
        query,
        chunks
    )

    fused_scores = _reciprocal_rank_fusion(
        bm25_results,
        vector_results
    )

    def format_results(ranked_results):

        formatted = []

        for index, score in ranked_results:

            chunk = chunks[index]

            formatted.append(
                {
                    "policy_id": chunk.policy_id or "GENERAL",
                    "chunk_id": chunk.chunk_id,
                    "page": chunk.page,
                    "score": round(score, 6),
                    "text": chunk.text[:300]
                }
            )

        return formatted

    rrf_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )[:FINAL_TOP_K]

    return {
        "bm25": format_results(bm25_results),
        "vector": format_results(vector_results),
        "rrf": format_results(rrf_results)
    }
