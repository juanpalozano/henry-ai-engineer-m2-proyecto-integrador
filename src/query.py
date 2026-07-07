"""
Pipeline de Consultas + Agente Evaluador - Casa La Eleonora FAQ RAG System
Etapas: Embed Query → Búsqueda k-NN → Contexto → Generación → Evaluación
"""

import json
import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


def load_index(path: str) -> tuple[list[str], np.ndarray]:
    """Carga el índice vectorial desde el archivo JSON generado por build_index.py."""
    with open(path, "r", encoding="utf-8") as f:
        index = json.load(f)
    chunks = [item["text"] for item in index]
    embeddings = np.array([item["embedding"] for item in index], dtype=np.float32)
    return chunks, embeddings


def embed_query(question: str) -> np.ndarray:
    """Etapa 1: Convierte la pregunta del usuario en un vector de la misma dimensión que los chunks."""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[question]
    )
    return np.array(response.data[0].embedding, dtype=np.float32)


def search_similar_chunks(
    query_embedding: np.ndarray,
    embeddings: np.ndarray,
    chunks: list[str],
    top_k: int = 3
) -> list[dict]:
    """
    Etapa 2: Búsqueda k-NN usando similitud coseno.

    Se elige similitud coseno porque mide el ángulo entre vectores
    independientemente de su magnitud, lo que la hace robusta para
    comparar fragmentos de texto de distinta longitud.
    """
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    chunk_norms = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarities = np.dot(chunk_norms, query_norm)

    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [
        {
            "chunk_id": int(idx),
            "text": chunks[idx],
            "similarity_score": float(similarities[idx])
        }
        for idx in top_indices
    ]


def build_context(related_chunks: list[dict]) -> str:
    """Etapa 3: Ensambla los chunks recuperados en un bloque de contexto para el prompt."""
    return "\n\n".join([
        f"[Fragmento {i + 1}]:\n{chunk['text']}"
        for i, chunk in enumerate(related_chunks)
    ])


def generate_answer(question: str, context: str) -> str:
    """Etapa 4: Genera la respuesta usando el LLM con el contexto recuperado (RAG)."""
    system_prompt = (
        "Eres un asistente virtual de Casa La Eleonora, un salón de eventos. "
        "Responde únicamente basándote en la documentación proporcionada. "
        "Si la información no está disponible en los fragmentos, indícalo claramente. "
        "Sé amable, conciso y útil."
    )
    user_prompt = (
        f"DOCUMENTACIÓN RELEVANTE:\n{context}\n\n"
        f"PREGUNTA DEL USUARIO: {question}\n\n"
        f"RESPUESTA:"
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1
    )
    return response.choices[0].message.content.strip()


def evaluate_response(question: str, answer: str, related_chunks: list[dict]) -> dict:
    """
    Agente Evaluador (Bonus): puntúa la respuesta del 0 al 10 evaluando:
    - Relevancia de los chunks recuperados respecto a la pregunta
    - Calidad de la respuesta (usa la información de los chunks)
    - Completitud (¿la respuesta cubre completamente la pregunta?)
    """
    chunks_summary = "\n".join([
        f"- Chunk {c['chunk_id']} (similitud {c['similarity_score']:.2f}): {c['text'][:150]}..."
        for c in related_chunks
    ])
    prompt = (
        "Eres un evaluador experto de sistemas RAG (Retrieval-Augmented Generation).\n"
        "Evalúa la calidad de la siguiente respuesta generada del 0 al 10 considerando:\n"
        "1. Relevancia de los chunks: ¿los fragmentos recuperados son pertinentes a la pregunta?\n"
        "2. Calidad de la respuesta: ¿la respuesta usa correctamente la información de los chunks?\n"
        "3. Completitud: ¿la respuesta cubre completamente la pregunta del usuario?\n\n"
        f"PREGUNTA: {question}\n\n"
        f"CHUNKS RECUPERADOS:\n{chunks_summary}\n\n"
        f"RESPUESTA GENERADA: {answer}\n\n"
        "Devuelve ÚNICAMENTE un JSON con este formato exacto:\n"
        '{"score": <entero 0-10>, "reason": "<justificación de al menos 50 caracteres>"}'
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)


def query_rag(question: str, index_path: str = "data/index.json", top_k: int = 3) -> dict:
    """
    Pipeline RAG completo: recibe una pregunta y devuelve JSON estructurado
    con user_question, system_answer, chunks_related y evaluación de calidad.
    """
    chunks, embeddings = load_index(index_path)
    query_embedding = embed_query(question)
    related_chunks = search_similar_chunks(query_embedding, embeddings, chunks, top_k=top_k)
    context = build_context(related_chunks)
    answer = generate_answer(question, context)
    evaluation = evaluate_response(question, answer, related_chunks)

    return {
        "user_question": question,
        "system_answer": answer,
        "chunks_related": related_chunks,
        "evaluation": evaluation
    }


def main():
    sample_questions = [
        "¿Puedo traer mi propio licor al evento?",
        "¿Cuál es la política de cancelación si no puedo asistir?",
        "¿Tienen opciones de menú para personas con alergia al gluten?"
    ]

    results = []
    print("═" * 55)
    print("PIPELINE DE CONSULTAS - Casa La Eleonora FAQ RAG")
    print("═" * 55)

    for i, question in enumerate(sample_questions, 1):
        print(f"\n[Pregunta {i}] {question}")
        result = query_rag(question)
        print(f"Respuesta: {result['system_answer'][:120]}...")
        print(f"Evaluación: {result['evaluation']['score']}/10 — {result['evaluation']['reason'][:80]}...")
        results.append(result)

    os.makedirs("outputs", exist_ok=True)
    output_path = "outputs/sample_queries.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Resultados guardados en {output_path}")


if __name__ == "__main__":
    main()
