import asyncio
import atexit
import json
import logging
import os
from typing import List, Optional

import numpy as np
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel

from prompts.evaluation_prompt import get_prompt as get_evaluation_prompt

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class DifficultyEval(BaseModel):
    difficulty_score: float
    evaluated_level: str
    cognitive_level_detected: str
    distractor_similarity: float = 0.0
    reasoning: str


class DifficultyBatch(BaseModel):
    evaluations: List[DifficultyEval]


class QuestionDifficultyScore(BaseModel):
    question: str
    cognitive_level: str = "unknown"
    level_match: Optional[bool] = None
    evaluated_level: str = "unknown"
    semantic_similarity: float = 0.0
    reason: Optional[str] = None
    final_difficulty: float


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class QuestionEvaluator:
    """
    LLM-as-Judge evaluator for MCQ difficulty.

    Each question is assessed by the configured LLM judge, which produces:
      - ``difficulty_score``  – float in [0, 1].
      - ``evaluated_level``   – predicted difficulty tier (easy/medium/hard).
      - ``cognitive_level_detected`` – Bloom's taxonomy level.
      - ``distractor_similarity`` – judged semantic proximity of distractors.

    Questions are loaded from ``data/questions/{prompt_type}/{methodology}/``.
    Results are saved to ``data/evaluation/{prompt_type}/{methodology}/``.

    Args:
        model: Ollama model tag used as judge (e.g. ``"phi4:14b"``).
        language: Prompt language code (default ``"es"``).
    """

    BATCH_SIZE = 10

    def __init__(self, model: str = "phi4:14b", language: str = "es"):
        self.model = model
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.temperature = 0.1
        self.language = language

        self._loop = asyncio.new_event_loop()
        atexit.register(self.close)

    def close(self) -> None:
        if hasattr(self, "_loop") and self._loop and not self._loop.is_closed():
            self._loop.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        artist_name: str,
        level: str,
        methodology_type: str,
        prompt_type: str,
        context: Optional[str] = None,
    ) -> List[QuestionDifficultyScore]:
        """
        Load questions for a given configuration and run LLM-based evaluation.

        Returns:
            List of :class:`QuestionDifficultyScore` objects.
        """
        questions = self._load_questions(artist_name, level, methodology_type, prompt_type)
        if not questions:
            logger.error("No questions found for evaluation.")
            return []

        logger.info(
            "Evaluating %d questions | prompt=%s, methodology=%s, level=%s",
            len(questions), prompt_type, methodology_type, level,
        )

        scores = self._run_async(self._evaluate_baseline(questions, level))

        difficulties = [s.final_difficulty for s in scores]
        valid = [s for s in scores if s.level_match is not None]
        matches = sum(1 for s in valid if s.level_match)
        logger.info(
            "Mean difficulty: %.3f | Level match: %d/%d (%.1f%%)",
            np.mean(difficulties),
            matches,
            len(valid),
            100 * matches / len(valid) if valid else 0.0,
        )
        return scores

    def save_results(
        self,
        artist_name: str,
        prompt_type: str,
        methodology_type: str,
        level: str,
        scores: List[QuestionDifficultyScore],
    ) -> None:
        """Persist evaluation results and summary statistics as JSON."""
        cache_dir = os.path.join("data", "evaluation", prompt_type, methodology_type)
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(
            cache_dir, f"{prompt_type}-{methodology_type}-{level}.json"
        )

        difficulties = [s.final_difficulty for s in scores]
        valid = [s for s in scores if s.level_match is not None]
        matches = sum(1 for s in valid if s.level_match)

        output = {
            "summary": {
                "artist": artist_name,
                "level": level,
                "methodology": methodology_type,
                "prompt_type": prompt_type,
                "total_questions": len(scores),
                "mean_difficulty": round(float(np.mean(difficulties)), 3),
                "min_difficulty": round(float(min(difficulties)), 3),
                "max_difficulty": round(float(max(difficulties)), 3),
                "level_matches": matches,
                "level_match_pct": round(100 * matches / len(valid), 1) if valid else 0.0,
            },
            "questions": [s.model_dump() for s in scores],
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        logger.info("Results saved to %s.", path)

    # ------------------------------------------------------------------
    # Async pipeline
    # ------------------------------------------------------------------

    def _run_async(self, coro):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "evaluate() cannot be called from within an active event loop."
            )
        if self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        return self._loop.run_until_complete(coro)

    def _build_structured_llm(self):
        llm = ChatOllama(
            model=self.model,
            base_url=self.base_url,
            format="json",
            temperature=self.temperature,
        )
        return llm.with_structured_output(DifficultyBatch)

    async def _evaluate_baseline(
        self, questions: List[dict], level: str
    ) -> List[QuestionDifficultyScore]:
        batches = [
            questions[i : i + self.BATCH_SIZE]
            for i in range(0, len(questions), self.BATCH_SIZE)
        ]
        tasks = [self._evaluate_batch_async(batch, level) for batch in batches]
        results = await asyncio.gather(*tasks)

        scores = []
        for batch, evals in zip(batches, results):
            for q, ev in zip(batch, evals):
                scores.append(
                    QuestionDifficultyScore(
                        question=q["question"],
                        cognitive_level=ev.cognitive_level_detected,
                        level_match=(ev.evaluated_level == level),
                        evaluated_level=ev.evaluated_level,
                        final_difficulty=ev.difficulty_score,
                        semantic_similarity=ev.distractor_similarity,
                        reason=ev.reasoning,
                    )
                )
        return scores

    async def _evaluate_batch_async(
        self, batch: List[dict], level: str
    ) -> List[DifficultyEval]:
        template = get_evaluation_prompt(self.language, "baseline")
        prompt = template.format(
            level=level,
            questions=json.dumps(batch, ensure_ascii=False, indent=2),
            batch_size=len(batch),
        )
        structured_llm = self._build_structured_llm()
        try:
            result: DifficultyBatch = await structured_llm.ainvoke(prompt)
            return result.evaluations
        except Exception:
            logger.exception("Batch evaluation failed.")
            return [
                DifficultyEval(
                    cognitive_level_detected="unknown",
                    evaluated_level="unknown",
                    difficulty_score=0.5,
                    distractor_similarity=0.0,
                    reasoning="Evaluation error.",
                )
                for _ in batch
            ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_questions(
        artist_name: str, level: str, methodology_type: str, prompt_type: str
    ) -> List[dict]:
        path = os.path.join(
            "data", "questions", prompt_type, methodology_type,
            f"{artist_name}-{level}.json",
        )
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error("Questions file not found: %s", path)
            return []
        except json.JSONDecodeError:
            logger.exception("JSON parse error in: %s", path)
            return []
