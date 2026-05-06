"""
Museum MCQ Generation & Evaluation – CLI entry point.

Usage::

    python main.py

The interactive menu lets you:

1. **Generate questions** for an artist across a chosen difficulty level,
   prompting strategy, and generation methodology.
2. **Evaluate questions** that have already been generated, using the
   configured LLM judge.

Environment variables (see ``.env.example``):
    OLLAMA_BASE_URL, LLAMA_MODEL_NAME, PINECONE_API_KEY, TAVILY_API_KEY
"""

import logging
import os
import re

from dotenv import load_dotenv

from services.llm_provider import get_llm
from services.info_retrieval import InfoRetrievalService
from services.vector_store_service import VectorStoreService
from services.question_generator import QuestionGenerator
from services.evaluation import QuestionEvaluator

load_dotenv(dotenv_path=".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global service references
# ---------------------------------------------------------------------------

llm_instance = None
question_generator = None
vector_store_service = None
info_retrieval = None
question_evaluator = None


def initialize_services(language: str = None) -> None:
    """Instantiate all services. Must be called before any pipeline function."""
    global llm_instance, question_generator, vector_store_service, info_retrieval, question_evaluator

    if language is None:
        language = os.getenv("DEFAULT_LANGUAGE", "es")

    try:
        llm_instance = get_llm()
        question_generator = QuestionGenerator(model="llama3.1")
        vector_store_service = VectorStoreService()
        info_retrieval = InfoRetrievalService(llm_instance=llm_instance, language=language)
        question_evaluator = QuestionEvaluator(model="phi4:14b", language=language)
        logger.info("All services initialised.")
    except Exception:
        logger.critical("Fatal error during service initialisation.", exc_info=True)
        raise


# ---------------------------------------------------------------------------
# Pipeline functions
# ---------------------------------------------------------------------------

def _ensure_artist_registered(artist_name: str) -> None:
    """Fetch and index artist information if not already cached."""
    artist_key = re.sub(r"[^\w\s]", "", artist_name).replace(" ", "").lower()
    if not os.path.exists(f"data/web_searches/{artist_key}.json"):
        artist_info = info_retrieval.get_artist_info(artist_name)
        vector_store_service.upsert_artist_info(artist_name, artist_info)


def generate_questions(
    artist_name: str,
    prompt_type: str,
    methodology_type: str,
    topics: list,
    level: str,
) -> list:
    """Generate MCQs and immediately evaluate them. Returns evaluation scores."""
    _ensure_artist_registered(artist_name)
    query = f"Key facts about {artist_name}"
    context = vector_store_service.query_artist_info(artist_name, query)

    questions = question_generator.generate(
        artist_name=artist_name,
        topics=topics,
        context=context,
        prompt_type=prompt_type,
        methodology_type=methodology_type,
        level=level,
        target_total=100,
        batch_size=10,
    )
    question_generator.save_to_cache(artist_name, prompt_type, methodology_type, level, questions)
    return evaluate_questions(artist_name, prompt_type, methodology_type, level)


def evaluate_questions(
    artist_name: str,
    prompt_type: str,
    methodology_type: str,
    level: str,
) -> list:
    """Run LLM-as-Judge evaluation on previously generated questions."""
    scores = question_evaluator.evaluate(
        artist_name=artist_name,
        level=level,
        methodology_type=methodology_type,
        prompt_type=prompt_type,
    )
    question_evaluator.save_results(artist_name, prompt_type, methodology_type, level, scores)
    return scores


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _choose(prompt: str, options: dict) -> str:
    print(f"\n{prompt}")
    for key, label in options.items():
        print(f"  {key}) {label}")
    return options.get(input("Select: ").strip())


def main() -> None:
    initialize_services()

    print("\n=== Museum MCQ Generator ===")
    action = _choose(
        "What would you like to do?",
        {"1": "Generate questions", "2": "Evaluate existing questions"},
    )

    artist_name = input("\nArtist name: ").strip()
    topics_input = input("Topics (comma-separated, or leave blank): ").strip()
    topics = [t.strip() for t in topics_input.split(",")] if topics_input else ["general"]

    level = _choose(
        "Difficulty level:",
        {"1": "easy", "2": "medium", "3": "hard"},
    )
    prompt_type = _choose(
        "Prompting strategy:",
        {"1": "role-based", "2": "few-shot", "3": "hybrid"},
    )
    methodology = _choose(
        "Generation methodology:",
        {"1": "bloom", "2": "semantic", "3": "mix"},
    )

    if not all([level, prompt_type, methodology]):
        print("Invalid selection – exiting.")
        return

    if action == "Generate questions":
        result = generate_questions(artist_name, prompt_type, methodology, topics, level)
    else:
        result = evaluate_questions(artist_name, prompt_type, methodology, level)

    if result:
        print(f"\nDone – {len(result)} items processed.")


if __name__ == "__main__":
    main()
