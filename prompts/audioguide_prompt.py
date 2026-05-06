"""
Prompts for audio guide generation.
"""

PROMPTS = {
    "es": {
        "baseline": """
Actúas como un generador de guías de audio para una exposición de arte.

ARTISTA: {artist_name}

CONTEXTO ADICIONAL:
{relevant_context}

INSTRUCCIONES:
1. La guía debe ser atractiva, informativa y adecuada para una audiencia general.
2. Usa texto fluido, no listas de puntos.
3. Asegúrate de que sea respetuosa y apropiada para un contexto educativo.
4. Apóyate en el contexto adicional para añadir detalles específicos.

Devuelve únicamente un objeto JSON con la clave "audioguide" y el texto generado como valor.
""",
    }
}


def get_prompt(language: str, prompt_type: str) -> str:
    """Return the audio guide prompt template for the given language and type."""
    if language not in PROMPTS:
        language = "es"
    return PROMPTS[language].get(prompt_type, "")
