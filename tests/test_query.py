"""Tests para src/query.py — búsqueda vectorial, contexto y pipeline RAG."""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import src.query as query

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_chunks():
    return [
        "Puedes traer tu propio licor sin recargo.",
        "La política de cancelación devuelve el 80% con 60 días de anticipación.",
        "Tenemos menús sin gluten preparados en área separada.",
        "El salón tiene capacidad para 300 personas.",
        "El horario máximo del evento es hasta las 3:00 a.m.",
    ]


@pytest.fixture
def sample_embeddings():
    """Embeddings de dimensión 4 para tests rápidos."""
    np.random.seed(42)
    return np.random.rand(5, 4).astype(np.float32)


@pytest.fixture
def index_file(tmp_path, sample_chunks, sample_embeddings):
    """Crea un archivo index.json temporal para tests de load_index."""
    index = [
        {"chunk_id": i, "text": chunk, "embedding": sample_embeddings[i].tolist()}
        for i, chunk in enumerate(sample_chunks)
    ]
    path = tmp_path / "index.json"
    path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# load_index
# ---------------------------------------------------------------------------

def test_load_index_returns_chunks_and_embeddings(index_file, sample_chunks):
    chunks, embeddings = query.load_index(index_file)
    assert chunks == sample_chunks
    assert isinstance(embeddings, np.ndarray)


def test_load_index_embedding_shape(index_file, sample_chunks, sample_embeddings):
    chunks, embeddings = query.load_index(index_file)
    assert embeddings.shape == sample_embeddings.shape


def test_load_index_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        query.load_index("ruta/inexistente/index.json")


# ---------------------------------------------------------------------------
# search_similar_chunks
# ---------------------------------------------------------------------------

def test_search_returns_top_k_results(sample_chunks, sample_embeddings):
    query_vec = sample_embeddings[0].copy()
    results = query.search_similar_chunks(query_vec, sample_embeddings, sample_chunks, top_k=3)
    assert len(results) == 3


def test_search_top_k_clipped_to_available(sample_chunks, sample_embeddings):
    query_vec = sample_embeddings[0].copy()
    results = query.search_similar_chunks(query_vec, sample_embeddings, sample_chunks, top_k=100)
    assert len(results) == len(sample_chunks)


def test_search_result_structure(sample_chunks, sample_embeddings):
    query_vec = sample_embeddings[0].copy()
    results = query.search_similar_chunks(query_vec, sample_embeddings, sample_chunks, top_k=2)
    for r in results:
        assert "chunk_id" in r
        assert "text" in r
        assert "similarity_score" in r


def test_search_scores_between_minus1_and_1(sample_chunks, sample_embeddings):
    query_vec = sample_embeddings[2].copy()
    results = query.search_similar_chunks(query_vec, sample_embeddings, sample_chunks, top_k=5)
    for r in results:
        assert -1.0 <= r["similarity_score"] <= 1.0


def test_search_identical_vector_scores_1(sample_chunks, sample_embeddings):
    """Buscar con el mismo vector que un chunk debe devolver similitud ~1.0."""
    query_vec = sample_embeddings[1].copy()
    results = query.search_similar_chunks(query_vec, sample_embeddings, sample_chunks, top_k=1)
    assert results[0]["similarity_score"] == pytest.approx(1.0, abs=1e-5)


def test_search_results_sorted_descending(sample_chunks, sample_embeddings):
    query_vec = sample_embeddings[0].copy()
    results = query.search_similar_chunks(query_vec, sample_embeddings, sample_chunks, top_k=5)
    scores = [r["similarity_score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_chunk_id_matches_text(sample_chunks, sample_embeddings):
    query_vec = sample_embeddings[0].copy()
    results = query.search_similar_chunks(query_vec, sample_embeddings, sample_chunks, top_k=5)
    for r in results:
        assert r["text"] == sample_chunks[r["chunk_id"]]


# ---------------------------------------------------------------------------
# build_context
# ---------------------------------------------------------------------------

def test_build_context_format():
    chunks = [
        {"chunk_id": 0, "text": "Texto A", "similarity_score": 0.9},
        {"chunk_id": 1, "text": "Texto B", "similarity_score": 0.8},
    ]
    context = query.build_context(chunks)
    assert "[Fragmento 1]:" in context
    assert "[Fragmento 2]:" in context
    assert "Texto A" in context
    assert "Texto B" in context


def test_build_context_empty_list():
    assert query.build_context([]) == ""


def test_build_context_single_chunk():
    chunks = [{"chunk_id": 0, "text": "Solo este", "similarity_score": 0.95}]
    context = query.build_context(chunks)
    assert "[Fragmento 1]:" in context
    assert "Solo este" in context


def test_build_context_chunks_separated_by_newlines():
    chunks = [
        {"chunk_id": 0, "text": "A", "similarity_score": 0.9},
        {"chunk_id": 1, "text": "B", "similarity_score": 0.8},
    ]
    context = query.build_context(chunks)
    assert "\n\n" in context


# ---------------------------------------------------------------------------
# embed_query (con mock de la API)
# ---------------------------------------------------------------------------

def test_embed_query_returns_numpy_array():
    mock_data = MagicMock()
    mock_data.embedding = [0.1, 0.2, 0.3, 0.4]
    mock_response = MagicMock()
    mock_response.data = [mock_data]

    with patch.object(query.client.embeddings, "create", return_value=mock_response):
        result = query.embed_query("¿Tienen menú sin gluten?")

    assert isinstance(result, np.ndarray)
    assert result.tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])


# ---------------------------------------------------------------------------
# generate_answer (con mock de la API)
# ---------------------------------------------------------------------------

def test_generate_answer_returns_string():
    mock_message = MagicMock()
    mock_message.content = "Sí, tenemos menú sin gluten."
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    with patch.object(query.client.chat.completions, "create", return_value=mock_response):
        result = query.generate_answer("¿Tienen menú sin gluten?", "contexto de prueba")

    assert isinstance(result, str)
    assert len(result) > 0


# ---------------------------------------------------------------------------
# evaluate_response (con mock de la API)
# ---------------------------------------------------------------------------

def test_evaluate_response_returns_score_and_reason():
    mock_message = MagicMock()
    mock_message.content = json.dumps(
        {"score": 8, "reason": "Respuesta relevante y completa basada en los chunks."}
    )
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    chunks = [{"chunk_id": 0, "text": "Texto", "similarity_score": 0.9}]

    with patch.object(query.client.chat.completions, "create", return_value=mock_response):
        result = query.evaluate_response("pregunta", "respuesta", chunks)

    assert "score" in result
    assert "reason" in result
    assert 0 <= result["score"] <= 10
    assert len(result["reason"]) >= 50


# ---------------------------------------------------------------------------
# query_rag — estructura de salida (todo mockeado)
# ---------------------------------------------------------------------------

def test_query_rag_output_keys(index_file):
    mock_embed_data = MagicMock()
    mock_embed_data.embedding = [0.1, 0.2, 0.3, 0.4]
    mock_embed_response = MagicMock()
    mock_embed_response.data = [mock_embed_data]

    mock_chat_message = MagicMock()
    mock_chat_message.content = "Respuesta de prueba generada."
    mock_eval_message = MagicMock()
    mock_eval_message.content = json.dumps(
        {"score": 7, "reason": "Respuesta adecuada con chunks relevantes encontrados."}
    )

    def chat_side_effect(**kwargs):
        mock_response = MagicMock()
        if kwargs.get("response_format"):
            mock_response.choices = [MagicMock(message=mock_eval_message)]
        else:
            mock_response.choices = [MagicMock(message=mock_chat_message)]
        return mock_response

    with (
        patch.object(query.client.embeddings, "create", return_value=mock_embed_response),
        patch.object(query.client.chat.completions, "create", side_effect=chat_side_effect),
    ):
        result = query.query_rag("¿Tienen parqueadero?", index_path=index_file, top_k=2)

    assert "user_question" in result
    assert "system_answer" in result
    assert "chunks_related" in result
    assert "evaluation" in result


def test_query_rag_chunks_related_count(index_file):
    mock_embed_data = MagicMock()
    mock_embed_data.embedding = [0.1, 0.2, 0.3, 0.4]
    mock_embed_response = MagicMock()
    mock_embed_response.data = [mock_embed_data]

    mock_chat_message = MagicMock()
    mock_chat_message.content = "Respuesta."
    mock_eval_message = MagicMock()
    mock_eval_message.content = json.dumps(
        {"score": 5, "reason": "Respuesta parcialmente completa con información básica."}
    )

    def chat_side_effect(**kwargs):
        mock_response = MagicMock()
        if kwargs.get("response_format"):
            mock_response.choices = [MagicMock(message=mock_eval_message)]
        else:
            mock_response.choices = [MagicMock(message=mock_chat_message)]
        return mock_response

    with (
        patch.object(query.client.embeddings, "create", return_value=mock_embed_response),
        patch.object(query.client.chat.completions, "create", side_effect=chat_side_effect),
    ):
        result = query.query_rag("¿Tienen parqueadero?", index_path=index_file, top_k=2)

    assert len(result["chunks_related"]) == 2
