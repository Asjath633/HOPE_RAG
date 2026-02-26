"""
Local LLM wrapper — Ollama with retry logic, streaming,
timeout handling, and health monitoring.
"""

import logging
import time
from typing import Iterator, Optional

try:
    import ollama
except ImportError:
    raise ImportError("Please install ollama: pip install ollama")

from local_rag.src.config import (
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
)

logger = logging.getLogger(__name__)

# Maximum retries for transient failures
MAX_RETRIES = 2
RETRY_DELAY = 1.0  # seconds


class LocalLLM:
    """
    Production Ollama LLM wrapper.
    Features: health checks, auto-pull, retry logic, streaming.
    """

    def __init__(
        self,
        model_name: str = LLM_MODEL,
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS,
        verbose: bool = False,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.verbose = verbose
        self._is_available = False

        self._check_ollama()
        self._ensure_model()

        logger.info(
            f"Ollama LLM ready: model={model_name}, "
            f"temp={temperature}, max_tokens={max_tokens}"
        )

    def _check_ollama(self) -> None:
        """Verify the Ollama server is reachable."""
        try:
            ollama.list()
            self._is_available = True
            logger.info("✓ Ollama server is running")
        except Exception as e:
            self._is_available = False
            logger.error("✗ Ollama is not running!")
            raise RuntimeError(
                "Ollama server not found. "
                "Install from https://ollama.com and run 'ollama serve'"
            ) from e

    def _ensure_model(self) -> None:
        """Pull the model if it isn't already available locally."""
        try:
            ollama.show(self.model_name)
            logger.info(f"✓ Model '{self.model_name}' is available")
        except ollama.ResponseError:
            logger.info(f"⬇ Downloading model '{self.model_name}'...")
            try:
                ollama.pull(self.model_name)
                logger.info(f"✓ Model '{self.model_name}' downloaded")
            except Exception as e:
                logger.error(f"Failed to pull model: {e}")
                raise

    @property
    def is_available(self) -> bool:
        return self._is_available

    def generate(self, system_msg: str, user_msg: str) -> str:
        """Generate text from prompt (blocking, with retry)."""
        for attempt in range(MAX_RETRIES + 1):
            try:
                return "".join(self.generate_chat_stream(system_msg, user_msg))
            except Exception as e:
                if attempt < MAX_RETRIES:
                    logger.warning(
                        f"Generation attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {RETRY_DELAY}s..."
                    )
                    time.sleep(RETRY_DELAY)
                else:
                    raise

    def generate_chat_stream(
        self, system_msg: str, user_msg: str
    ) -> Iterator[str]:
        """Yield text tokens via chat interface with role-based instructions."""
        if self.verbose:
            logger.info(f"Generating — user_msg: {len(user_msg)} chars")

        start = time.time()

        try:
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]

            stream = ollama.chat(
                model=self.model_name,
                messages=messages,
                stream=True,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1,
                    "stop": [
                        "### QUESTION:",
                        "### CONTEXT:",
                        "CONTEXT (from uploaded documents):",
                    ],
                },
            )

            token_count = 0
            for chunk in stream:
                if "message" in chunk and "content" in chunk["message"]:
                    token = chunk["message"]["content"]
                    token_count += 1
                    yield token

            elapsed = time.time() - start
            if self.verbose or elapsed > 30:
                logger.info(
                    f"Generation complete: {token_count} tokens in {elapsed:.1f}s "
                    f"({token_count / max(elapsed, 0.01):.1f} tok/s)"
                )

        except Exception as e:
            logger.error(f"Chat generation failed: {e}")
            raise RuntimeError(f"LLM generation failed: {e}") from e

    def health_check(self) -> dict:
        """Return health status of the LLM backend."""
        try:
            ollama.list()
            return {"status": "healthy", "model": self.model_name}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}


class LowResourceLLM(LocalLLM):
    """Optimised for systems with limited RAM (< 8GB)."""

    def __init__(self, temperature: float = LLM_TEMPERATURE):
        super().__init__(
            model_name=LLM_MODEL,
            temperature=temperature,
            max_tokens=256,
        )