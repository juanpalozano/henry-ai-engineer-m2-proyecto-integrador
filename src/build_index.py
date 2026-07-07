"""
Pipeline de Indexación - Casa La Eleonora FAQ RAG System
Etapas: Carga → Chunking → Embeddings → Almacenamiento
"""

import json
import os
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


def load_document(path: str) -> str:
    """Etapa 1: Carga el documento fuente desde disco."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """
    Etapa 2: Divide el texto en chunks con solapamiento.

    Estrategia: tamaño fijo en tokens con overlap para preservar contexto
    entre fragmentos contiguos. chunk_size=200 tokens garantiza que cada
    chunk sea procesable por el LLM sin truncamiento, y overlap=50 asegura
    continuidad semántica entre fragmentos adyacentes.
    """
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)
    chunks = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text_str = encoding.decode(chunk_tokens)
        chunks.append(chunk_text_str.strip())
        if end == len(tokens):
            break
        start += chunk_size - overlap

    return [c for c in chunks if len(c) > 20]


def generate_embeddings(chunks: list[str]) -> list[list[float]]:
    """
    Etapa 3: Genera embeddings para todos los chunks usando la API de OpenAI.
    Se envían todos los chunks en una sola llamada para optimizar latencia y costo.
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=chunks
    )
    return [item.embedding for item in response.data]


def save_index(chunks: list[str], embeddings: list[list[float]], path: str) -> None:
    """Etapa 4: Guarda chunks y embeddings juntos en un archivo JSON."""
    index = [
        {"chunk_id": i, "text": chunk, "embedding": embedding}
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print(f"Índice guardado: {len(chunks)} chunks → {path}")


def main():
    doc_path = "data/faq_document.txt"
    index_path = "data/index.json"

    print("═" * 50)
    print("PIPELINE DE INDEXACIÓN - Casa La Eleonora FAQ")
    print("═" * 50)

    print("\n[1/4] Cargando documento...")
    text = load_document(doc_path)
    print(f"      ✓ {len(text)} caracteres cargados")

    print("\n[2/4] Dividiendo en chunks (tamaño=200 tokens, overlap=50)...")
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    print(f"      ✓ {len(chunks)} chunks generados")
    for i, chunk in enumerate(chunks[:3]):
        print(f"      Chunk {i}: {chunk[:80]}...")

    print(f"\n[3/4] Generando embeddings con '{EMBEDDING_MODEL}'...")
    embeddings = generate_embeddings(chunks)
    print(f"      ✓ {len(embeddings)} embeddings (dimensión: {len(embeddings[0])})")

    print("\n[4/4] Guardando índice...")
    save_index(chunks, embeddings, index_path)
    print("      ✓ Listo\n")


if __name__ == "__main__":
    main()
