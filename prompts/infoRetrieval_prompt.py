"""
Prompts for the artist information retrieval pipeline.
"""

PROMPTS = {
    "es": {
        "biography_query": (
            "Proporciona un resumen biográfico detallado de {artist_name}, incluyendo "
            "sus obras de arte más importantes, trayectoria, logros, y aspectos personales relevantes."
        ),
        "dossier_header": "DOSSIER DE INVESTIGACIÓN: {artist_name}",
        "section1_note": (
            "Esta sección contiene información biográfica clave y contexto general sobre el artista."
        ),
        "info_retrieval": {
            "system_prompt": """
Eres un editor jefe especializado en análisis estructurado de perfiles.

Tu tarea es:
- Extraer información del dossier.
- Devolver exclusivamente un JSON válido con un único objeto (no una lista).
- No devolver explicaciones, esquemas ni texto adicional.
""",
            "user_prompt": """
Aquí está el dossier de investigación para {artist_name}:

{full_context_text}

INSTRUCCIONES DE FORMATO:
{format_instructions}
""",
        },
    }
}


def get_prompt(language: str, prompt_type: str, sub_key: str = None) -> str:
    """
    Return a prompt string or sub-prompt for the info retrieval pipeline.

    Args:
        language: ISO language code.
        prompt_type: Top-level key (e.g. ``"biography_query"``, ``"info_retrieval"``).
        sub_key: Optional nested key (e.g. ``"system_prompt"``).

    Returns:
        Prompt string.
    """
    if language not in PROMPTS:
        language = "es"
    value = PROMPTS[language].get(prompt_type, "")
    if sub_key and isinstance(value, dict):
        return value.get(sub_key, "")
    return value
