"""
Evaluation prompts for LLM-as-Judge difficulty scoring of MCQs.

Each question batch is sent to the judge LLM, which returns a structured
``DifficultyBatch`` containing per-question scores, predicted levels,
Bloom's taxonomy labels, distractor similarity estimates, and reasoning.
"""

PROMPTS = {
    "es": {
        "baseline": """
Eres un experto en pedagogía, taxonomía de Bloom y teoría de respuesta al ítem (IRT).
Tu tarea es evaluar la dificultad real de las siguientes preguntas de trivia sobre arte.

Nivel objetivo declarado: {level}
Preguntas a evaluar ({batch_size} en total):
{questions}

Para cada pregunta determina los siguientes campos:

- cognitive_level_detected: nivel de Bloom real que exige responderla.
  Valores válidos: remember | understand | apply | analyze | evaluate | create

- evaluated_level: nivel de dificultad que le asignarías tú.
  Valores válidos: easy | medium | hard

- difficulty_score: puntuación continua de 0.0 a 1.0.
  Guía orientativa:
    easy   → 0.1 – 0.4   (cualquier visitante casual podría acertarla)
    medium → 0.35 – 0.65  (requiere conocimiento general del artista)
    hard   → 0.6 – 0.9   (solo un espectador con formación artística)

- distractor_similarity: estimación de la similitud semántica media entre
  la respuesta correcta y los distractores, de 0.0 (sin relación) a 1.0
  (prácticamente sinónimos). Distractores muy similares hacen la pregunta
  más difícil.

- reasoning: una frase concisa explicando la puntuación asignada.

Sé estricto: preguntar el año de nacimiento es "remember" con dificultad ~0.2,
independientemente del nivel declarado.
""",
    }
}


def get_prompt(language: str, prompt_type: str) -> str:
    """
    Return the evaluation prompt template for the given language and type.

    Args:
        language: ISO language code (``"es"``).
        prompt_type: Currently only ``"baseline"`` is supported.

    Returns:
        Prompt template string with ``{level}``, ``{questions}``,
        and ``{batch_size}`` placeholders.

    Raises:
        ValueError: If ``prompt_type`` is not found.
    """
    if language not in PROMPTS:
        language = "es"
    template = PROMPTS[language].get(prompt_type, "")
    if not template:
        raise ValueError(
            f"Evaluation prompt not found: language='{language}', type='{prompt_type}'"
        )
    return template
