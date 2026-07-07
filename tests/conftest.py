import os
import sys
from unittest.mock import MagicMock, patch

# Permite importar desde src/ sin instalar el paquete
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# API key ficticia para que OpenAI() no falle al importar los módulos
os.environ.setdefault("OPENAI_API_KEY", "test-key-for-unit-tests")


class _FakeEncoding:
    """
    Tokenizador falso para tests: agrupa caracteres de 4 en 4.
    Con el documento real (~14 000 chars) genera ~3500 'tokens',
    suficientes para producir 20+ chunks con chunk_size=200, overlap=50.
    """
    def encode(self, text: str) -> list:
        return [text[i : i + 4] for i in range(0, len(text), 4)]

    def decode(self, tokens: list) -> str:
        return "".join(tokens)


# Parcha tiktoken globalmente antes de que cualquier test importe build_index,
# evitando la descarga del archivo de encoding que requiere red.
_tiktoken_patcher = patch("tiktoken.get_encoding", return_value=_FakeEncoding())
_tiktoken_patcher.start()
