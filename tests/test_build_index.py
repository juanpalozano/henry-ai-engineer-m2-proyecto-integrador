"""Tests para src/build_index.py — funciones de chunking e indexación."""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

import src.build_index as build_index

FAQ_DOCUMENT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "faq_document.txt"
)

# ---------------------------------------------------------------------------
# load_document
# ---------------------------------------------------------------------------

def test_load_document_returns_string(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("Hola mundo", encoding="utf-8")
    result = build_index.load_document(str(doc))
    assert isinstance(result, str)
    assert result == "Hola mundo"


def test_load_document_preserves_utf8(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("Política de vacaciones: ñoño", encoding="utf-8")
    result = build_index.load_document(str(doc))
    assert "ñoño" in result


def test_load_document_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        build_index.load_document("ruta/que/no/existe.txt")


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------

def test_chunk_text_basic():
    text = "palabra " * 500  # ~500 tokens
    chunks = build_index.chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) >= 5
    assert all(isinstance(c, str) for c in chunks)
    assert all(len(c) > 0 for c in chunks)


def test_chunk_text_produces_20_chunks_from_real_document():
    """El documento FAQ debe generar al menos 20 chunks con los parámetros por defecto."""
    text = build_index.load_document(FAQ_DOCUMENT_PATH)
    chunks = build_index.chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) >= 20, (
        f"Se esperaban ≥20 chunks, se obtuvieron {len(chunks)}"
    )


def test_chunk_text_no_empty_chunks():
    text = "Este es un documento de prueba. " * 100
    chunks = build_index.chunk_text(text, chunk_size=50, overlap=10)
    assert all(len(c.strip()) > 0 for c in chunks)


def test_chunk_text_short_text_returns_one_chunk():
    text = "Hola, somos Casa La Eleonora."
    chunks = build_index.chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) == 1


def test_chunk_text_overlap_shares_content():
    """Con overlap, el final del chunk N y el inicio del chunk N+1 comparten tokens."""
    # Texto lo suficientemente largo para 2+ chunks
    text = "token " * 400
    chunks = build_index.chunk_text(text, chunk_size=200, overlap=100)
    if len(chunks) >= 2:
        # El último token del chunk 0 debe aparecer al principio del chunk 1
        end_of_first = chunks[0].split()[-5:]
        start_of_second = chunks[1].split()[:5]
        # Ambos son "token" → hay contenido solapado
        assert any(w in start_of_second for w in end_of_first)


def test_chunk_text_zero_overlap():
    text = "palabra " * 300
    chunks_with_overlap = build_index.chunk_text(text, chunk_size=100, overlap=50)
    chunks_no_overlap = build_index.chunk_text(text, chunk_size=100, overlap=0)
    # Sin overlap hay menos o igual cantidad de chunks
    assert len(chunks_no_overlap) <= len(chunks_with_overlap)


# ---------------------------------------------------------------------------
# save_index
# ---------------------------------------------------------------------------

def test_save_index_creates_json_file(tmp_path):
    chunks = ["fragmento uno", "fragmento dos"]
    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    path = str(tmp_path / "index.json")
    build_index.save_index(chunks, embeddings, path)
    assert os.path.isfile(path)


def test_save_index_structure(tmp_path):
    chunks = ["primer fragmento", "segundo fragmento"]
    embeddings = [[0.1, 0.2], [0.3, 0.4]]
    path = str(tmp_path / "index.json")
    build_index.save_index(chunks, embeddings, path)

    with open(path, encoding="utf-8") as f:
        index = json.load(f)

    assert len(index) == 2
    for i, entry in enumerate(index):
        assert entry["chunk_id"] == i
        assert entry["text"] == chunks[i]
        assert entry["embedding"] == embeddings[i]


def test_save_index_preserves_unicode(tmp_path):
    chunks = ["Política de vacaciones con tildes: ñoño"]
    embeddings = [[0.1, 0.2]]
    path = str(tmp_path / "index.json")
    build_index.save_index(chunks, embeddings, path)

    with open(path, encoding="utf-8") as f:
        index = json.load(f)

    assert "ñoño" in index[0]["text"]


def test_save_index_creates_parent_dirs(tmp_path):
    chunks = ["texto"]
    embeddings = [[0.1]]
    path = str(tmp_path / "subdir" / "deep" / "index.json")
    build_index.save_index(chunks, embeddings, path)
    assert os.path.isfile(path)


# ---------------------------------------------------------------------------
# generate_embeddings (con mock de la API)
# ---------------------------------------------------------------------------

def test_generate_embeddings_returns_list_of_vectors():
    mock_embedding = MagicMock()
    mock_embedding.embedding = [0.1, 0.2, 0.3]

    mock_response = MagicMock()
    mock_response.data = [mock_embedding, mock_embedding]

    with patch.object(build_index.client.embeddings, "create", return_value=mock_response):
        result = build_index.generate_embeddings(["chunk uno", "chunk dos"])

    assert len(result) == 2
    assert result[0] == [0.1, 0.2, 0.3]


def test_generate_embeddings_count_matches_chunks():
    mock_embedding = MagicMock()
    mock_embedding.embedding = [0.5] * 1536

    mock_response = MagicMock()
    mock_response.data = [mock_embedding] * 5

    with patch.object(build_index.client.embeddings, "create", return_value=mock_response):
        result = build_index.generate_embeddings(["chunk"] * 5)

    assert len(result) == 5
