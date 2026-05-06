import asyncio
import atexit
import json
import logging
import os
from typing import List, Optional

import numpy as np
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

from prompts.question_prompt import get_prompt as get_question_prompt

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic schemas for structured LLM output
# ---------------------------------------------------------------------------

class QuestionItem(BaseModel):
    question: str
    correct_answer: str
    answer2: str
    answer3: str
    answer4: str


class QuestionBatch(BaseModel):
    questions: List[QuestionItem]


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class QuestionGenerator:
    """
    Generates MCQs in parallel batches and removes near-duplicate questions
    using semantic embedding similarity.

    Args:
        model: Ollama model tag (e.g. ``"llama3.1"``).
        language: Prompt language code (default ``"es"``).
        similarity_threshold: Cosine-similarity ceiling for deduplication.
    """

    def __init__(
        self,
        model: str = "llama3.1",
        language: str = "es",
        similarity_threshold: float = 0.8,
    ):
        self.model = model
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.temperature = 0.7
        self.language = language
        self.similarity_threshold = similarity_threshold

        self.embeddings_model = OllamaEmbeddings(
            model=model, base_url=self.base_url
        )
        self._runner = asyncio.Runner()
        atexit.register(self.close)

    def close(self) -> None:
        if hasattr(self, "_runner") and self._runner is not None:
            try:
                self._runner.close()
            except RuntimeError:
                pass
            finally:
                self._runner = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        artist_name: str,
        prompt_type: str,
        methodology_type: str,
        level: str = "easy",
        topics: Optional[List[str]] = None,
        context: Optional[str] = None,
        target_total: int = 100,
        batch_size: int = 10,
    ) -> List[QuestionItem]:
        """
        Generate up to *target_total* unique questions via parallel LLM calls.

        Returns:
            Deduplicated list of :class:`QuestionItem` objects (length ≤ target_total).
        """
        formatted_topics = ", ".join(topics) if topics else "general"
        formatted_context = context or "No additional context available."

        raw = self._run_async(
            self._generate_all_async(
                artist_name=artist_name,
                level=level,
                topics=formatted_topics,
                context=formatted_context,
                target_total=target_total,
                prompt_type=prompt_type,
                methodology_type=methodology_type,
                batch_size=batch_size,
            )
        )

        unique = self._deduplicate_semantic(raw)
        logger.info(
            "Generated %d questions; %d unique after deduplication.", len(raw), len(unique)
        )
        return unique[:target_total]

    def save_to_cache(
        self,
        artist_name: str,
        prompt_type: str,
        methodology_type: str,
        level: str,
        questions: List[QuestionItem],
    ) -> None:
        """Persist questions as JSON under ``data/questions/``."""
        cache_dir = os.path.join("data", "questions", prompt_type, methodology_type)
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"{artist_name}-{level}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump([q.model_dump() for q in questions], f, ensure_ascii=False, indent=2)
        logger.info("Saved %d questions to %s.", len(questions), path)

    # ------------------------------------------------------------------
    # Async internals
    # ------------------------------------------------------------------

    def _run_async(self, awaitable):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "QuestionGenerator.generate() cannot be called from within a running event loop. "
                "Use the async methods directly instead."
            )
        if self._runner is None:
            self._runner = asyncio.Runner()
        return self._runner.run(awaitable)

    def _build_structured_llm(self):
        llm = ChatOllama(
            model=self.model,
            base_url=self.base_url,
            format="json",
            temperature=self.temperature,
        )
        return llm.with_structured_output(QuestionBatch)

    async def _generate_batch_async(
        self,
        artist_name: str,
        level: str,
        topics: str,
        context: str,
        prompt_type: str,
        methodology_type: str,
        batch_size: int,
    ) -> List[QuestionItem]:
        template, level_description = get_question_prompt(
            self.language, prompt_type, methodology_type, level
        )
        prompt = template.format(
            artist_name=artist_name,
            topics=topics,
            context=context,
            batch_size=batch_size,
            level=level,
            level_description=level_description,
        )
        structured_llm = self._build_structured_llm()
        try:
            result: QuestionBatch = await structured_llm.ainvoke(prompt)
            return result.questions
        except Exception:
            logger.exception("Batch generation failed.")
            return []

    async def _generate_all_async(
        self,
        artist_name: str,
        level: str,
        topics: str,
        context: str,
        target_total: int,
        prompt_type: str,
        methodology_type: str,
        batch_size: int,
    ) -> List[QuestionItem]:
        num_batches = -(-target_total // batch_size)  # ceiling division
        tasks = [
            self._generate_batch_async(
                artist_name, level, topics, context, prompt_type, methodology_type, batch_size
            )
            for _ in range(num_batches)
        ]
        results = await asyncio.gather(*tasks)
        return [q for batch in results for q in batch]

    # ------------------------------------------------------------------
    # Semantic deduplication
    # ------------------------------------------------------------------

    def _deduplicate_semantic(self, questions: List[QuestionItem]) -> List[QuestionItem]:
        """
        Remove semantically near-duplicate questions using cosine similarity
        on question embeddings. Complexity: O(n²) in embedding space.
        """
        if not questions:
            return []

        texts = [q.question for q in questions]
        logger.info("Computing embeddings for %d questions.", len(texts))
        embeddings = np.array(self.embeddings_model.embed_documents(texts))

        accepted = [0]
        for i in range(1, len(embeddings)):
            sims = cosine_similarity(
                embeddings[i].reshape(1, -1), embeddings[accepted]
            ).flatten()
            if sims.max() < self.similarity_threshold:
                accepted.append(i)
            else:
                logger.debug(
                    "Discarded duplicate (sim=%.3f): %s", sims.max(), texts[i][:60]
                )

        unique = [questions[i] for i in accepted]
        logger.info(
            "Deduplication: %d → %d questions (threshold=%.2f).",
            len(questions), len(unique), self.similarity_threshold,
        )
        return unique
