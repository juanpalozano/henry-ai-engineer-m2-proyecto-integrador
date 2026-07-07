# Casa La Eleonora FAQ — Sistema RAG de Soporte

Chatbot de soporte para preguntas frecuentes de un salón de eventos basado en RAG (Retrieval-Augmented Generation). El sistema procesa un documento de políticas y servicios, lo divide en fragmentos semánticos, genera embeddings vectoriales y responde preguntas del usuario recuperando los fragmentos más relevantes antes de generar la respuesta con un LLM.

**¿Por qué RAG?** En lugar de enviar todo el documento al LLM en cada consulta (costoso e ineficiente), RAG primero recupera solo los fragmentos relevantes y los inyecta como contexto. Esto reduce costos, mejora la precisión, permite actualizar la base de conocimiento sin re-entrenar el modelo y hace el sistema auditable (se sabe exactamente qué fragmentos se usaron para generar cada respuesta).

---

## Estructura del proyecto

```
Proyecto M2/
├── data/
│   ├── faq_document.txt      # Documento fuente con FAQs del salón
│   └── index.json            # Índice generado (chunks + embeddings)
├── src/
│   ├── build_index.py        # Pipeline de indexación
│   └── query.py              # Pipeline de consultas + agente evaluador
├── tests/
│   ├── conftest.py           # Configuración de pytest (sys.path, env vars)
│   ├── test_build_index.py   # Tests del pipeline de indexación
│   └── test_query.py         # Tests del pipeline de consultas
├── outputs/
│   └── sample_queries.json   # 3 ejemplos de salida documentados
├── .env.example              # Plantilla de variables de entorno
├── requirements.txt          # Dependencias del proyecto
└── README.md
```

---

## Requisitos

- Python 3.10 o superior
- API Key de OpenAI (no requerida para correr los tests)

---

## Instalación y configuración

**Paso 1 — Instalar dependencias:**
```bash
pip install -r requirements.txt
pip install pytest
```

**Paso 2 — Configurar la API key:**
```bash
# En Linux/Mac:
cp .env.example .env

# En Windows (PowerShell):
Copy-Item .env.example .env
```
Abrí el archivo `.env` y reemplazá `your-api-key-here` con tu API key de OpenAI.

**Paso 3 — Ejecutar el pipeline de indexación** (solo la primera vez o cuando cambie el documento):
```bash
python src/build_index.py
```
Esto genera `data/index.json` con todos los chunks y sus embeddings.

---

## Uso

**Ejecutar consultas de ejemplo:**
```bash
python src/query.py
```

**Ejemplo de entrada y salida esperada:**

Entrada:
```
¿Tienen opciones de menú para personas con alergia al gluten?
```

Salida (JSON):
```json
{
  "user_question": "¿Tienen opciones de menú para personas con alergia al gluten?",
  "system_answer": "Sí, contamos con menús certificados sin gluten preparados en área separada...",
  "chunks_related": [
    {
      "chunk_id": 11,
      "text": "¿Dispone de menús especiales?...",
      "similarity_score": 0.91
    }
  ],
  "evaluation": {
    "score": 10,
    "reason": "Puntaje 10: los chunks recuperados responden directamente la pregunta..."
  }
}
```

---

## Tests

Los tests cubren las funciones puras de ambos pipelines. Las funciones que llaman a la API de OpenAI se testean con mocks (`unittest.mock`), por lo que **no se requiere API key para correr los tests**.

**Correr todos los tests:**
```bash
pytest tests/ -v
```

**Correr un archivo específico:**
```bash
pytest tests/test_build_index.py -v
pytest tests/test_query.py -v
```

**Ver un resumen sin detalle:**
```bash
pytest tests/
```

### Cobertura de tests

| Módulo | Función | Tipo de test |
|---|---|---|
| `build_index` | `load_document` | Directo (E/S de archivo) |
| `build_index` | `chunk_text` | Directo (lógica pura) |
| `build_index` | `save_index` | Directo (E/S de archivo) |
| `build_index` | `generate_embeddings` | Mock de API OpenAI |
| `query` | `load_index` | Directo (E/S de archivo) |
| `query` | `search_similar_chunks` | Directo (lógica vectorial) |
| `query` | `build_context` | Directo (lógica pura) |
| `query` | `embed_query` | Mock de API OpenAI |
| `query` | `generate_answer` | Mock de API OpenAI |
| `query` | `evaluate_response` | Mock de API OpenAI |
| `query` | `query_rag` | Mock de API OpenAI (integración) |

---

## Decisiones técnicas

**Estrategia de chunking — Tamaño fijo con solapamiento:**
Se eligió chunking por tamaño fijo de 200 tokens con 50 tokens de solapamiento porque el documento está estructurado en preguntas y respuestas discretas. El tamaño de 200 tokens es suficiente para capturar una pregunta completa con su respuesta, y el overlap del 25% asegura que los fragmentos en los límites de preguntas no pierdan contexto.

**Método de búsqueda vectorial — k-NN con similitud coseno:**
Se eligió k-NN exacto (en lugar de ANN aproximado como FAISS) porque el volumen de datos es pequeño (< 100 chunks) y no justifica la complejidad adicional. La similitud coseno es la métrica preferida para comparar embeddings de texto porque mide la dirección semántica de los vectores independientemente de su magnitud, lo que produce resultados más robustos que la distancia euclidiana para fragmentos de distinto largo.
