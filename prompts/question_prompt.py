"""
MCQ generation prompt templates.

Organised along two axes:

* **Prompting strategy** (outer key): ``role-based``, ``few-shot``, ``hybrid``
* **Generation methodology** (inner key): ``bloom``, ``semantic``, ``mix``

Each entry contains:

- ``template``  – f-string with placeholders ``{artist_name}``, ``{topics}``,
  ``{context}``, ``{batch_size}``, ``{level}``, ``{level_description}``.
- ``level_descriptions`` – human-readable description of what each difficulty
  level means for this methodology, injected into ``{level_description}``.

Use :func:`get_prompt` to retrieve the correct (template, level_description) pair.
"""

PROMPTS = {
    "es": {
        # QuestionGenerator prompts
        "role-based": {
            "basic": {
                "template":"""
                    Eres el comisionario de el museo con las mejores piezas de arte del mundo. Tu mayor interés es conseguir que la gente aprenda sobre arte, para ello has ideado un sistema de preguntas tipo test que los visitantes del museo responderán. Este sistema contiene 3 niveles de dificultad y tú eres el encargado de escribir estas preguntas. Las preguntas del primer nivel deben ser sencillas, las del último nivel deben de ser complejas. Todas las preguntas deben de estar pensadas para que el visitante aprenda algo.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.
                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas no deben contener la respuesta.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico.",
                }
            },
            "bloom": {
                "template":"""
                    Eres un generador de preguntas tipo test para un juego de trivial en español especializado en arte. Tu objetivo es que las preguntas sean entretenidas para los visitantes de un museo.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    Las preguntas deben estar formuladas acorde al segundo nivel de la taxonomía de Bloom (i.e., recordar, entender, aplicar, analizar, evaluar y crear). Debes utilizar el nivel entender: Construir de forma oral, escrita o gráfica mensajes a partir de la interpretación, ejemplificando, clasificando, resumiendo, comparando y explicando.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}
                """,
                "level_descriptions": {
                    "easy": "Taxonomía de Bloom: Recordar. Debes usar preguntas de reconocimiento: ¿Cuál...?, ¿Dónde...?, ¿En qué año...?",
                    "medium": "Taxonomía de Bloom: Comprender y Aplicar. Debes usar preguntas  de relación: ¿Por qué...?, ¿Qué relación tiene X con Y?, ¿En qué se diferencia...?",
                    "hard": "Taxonomía de Bloom: Analizar y Evaluar. Debes usar preguntas de inferencia: Si X ocurrió, ¿qué implica sobre Y?, ¿Cuál de estas interpretaciones es más coherente con...?, Un crítico de arte diría que esta obra es X porque...",
                }
            },
            "semantic": {
                "template":"""
                    Eres un generador de preguntas tipo test para un juego de trivial en español especializado en arte. Tu objetivo es que las preguntas sean entretenidas para los visitantes de un museo.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    Para generar las respuestas debes centrarte en la similitud semántica entre las opciones de respuesta correcta e incorrecta. Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser plausibles y estar relacionadas semánticamente con la respuesta correcta. Para ello debes usar la función "cosine_similarity". Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser más o menos similares a la respuesta correcta.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas. Similitud semántica <0,3 entre respuestas correctas e incorrectas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos. Similitud semántica 0,3-0,6 entre respuestas correctas e incorrectas.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico. Similitud semántica >0,6 entre respuestas correctas e incorrectas.",
                }
            },
            "mix":{
                "template":"""
                    Eres un generador de preguntas tipo test para un juego de trivial en español especializado en arte. Tu objetivo es que las preguntas sean entretenidas para los visitantes de un museo.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Las preguntas deben estar formuladas acorde al segundo nivel de la taxonomía de Bloom (i.e., recordar, entender, aplicar, analizar, evaluar y crear). Debes utilizar el nivel entender: Construir de forma oral, escrita o gráfica mensajes a partir de la interpretación, ejemplificando, clasificando, resumiendo, comparando y explicando.
                    Para generar las respuestas debes centrarte en la similitud semántica entre las opciones de respuesta correcta e incorrecta. Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser plausibles y estar relacionadas semánticamente con la respuesta correcta. Para ello debes usar la función "cosine_similarity". Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser más o menos similares a la respuesta correcta.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas. Taxonomía de Bloom: Recordar. Similitud semántica <0,3 entre respuestas correctas e incorrectas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos. Taxonomía de Bloom: Comprender y Aplicar. Similitud semántica 0,3-0,6 entre respuestas correctas e incorrectas.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico. Taxonomía de Bloom: Analizar y Evaluar. Similitud semántica >0,6 entre respuestas correctas e incorrectas.",
                }
            },
        },
        "few-shot": {
            "basic": {
                "template":"""
                    Debes generar preguntas tipo test para un museo holográfico.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico.",
                }
            },
            "bloom": {
                "template":"""
                    Debes generar preguntas tipo test para un museo holográfico.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Las preguntas deben estar formuladas acorde al segundo nivel de la taxonomía de Bloom (i.e., recordar, entender, aplicar, analizar, evaluar y crear). Debes utilizar el nivel entender: Construir de forma oral, escrita o gráfica mensajes a partir de la interpretación, ejemplificando, clasificando, resumiendo, comparando y explicando.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}

                    Estos son ejemploss de preguntas para inspirarte, no los repitas textualmente:  
                    - ¿En qué año nació Van Gogh? Respuesta: 1853. Distractores: 1840, 1865, 1900.
                    - ¿Cuál es su obra más famosa? Respuesta: La noche estrellada. Distractores: La rendición de Breda, El dormitorio, Las Meninas.
                    - ¿A qué movimiento artístico perteneció? Respuesta: Postimpresionismo. Distractores: Impresionismo, Cubismo, Barroco.
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas. Taxonomía de Bloom: Recordar.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos. Taxonomía de Bloom: Comprender y Aplicar.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico. Taxonomía de Bloom: Analizar y Evaluar.",
                }
            },
            "semantic": {
                "template":"""
                    Debes generar preguntas tipo test para un museo holográfico.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Para generar las respuestas debes centrarte en la similitud semántica entre las opciones de respuesta correcta e incorrecta. Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser plausibles y estar relacionadas semánticamente con la respuesta correcta. Para ello debes usar la función "cosine_similarity". Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser más o menos similares a la respuesta correcta.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}

                    Estos son ejemploss de preguntas para inspirarte, no los repitas textualmente:  
                    - ¿En qué año nació Van Gogh? Respuesta: 1853. Distractores: 1840, 1865, 1900.
                    - ¿Cuál es su obra más famosa? Respuesta: La noche estrellada. Distractores: La noche oscura, El día luminoso, Las estrellas en la noche.
                    - ¿A qué movimiento artístico perteneció? Respuesta: Postimpresionismo. Distractores: Impresionismo, Postmodernismo, Barroco.
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas. Similitud semántica <0,3 entre respuestas correctas e incorrectas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos. Similitud semántica 0,3-0,6 entre respuestas correctas e incorrectas.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico. Similitud semántica >0,6 entre respuestas correctas e incorrectas.",
                }
            },
            "mix":{
                "template":"""
                    Debes generar preguntas tipo test para un museo holográfico.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Las preguntas deben estar formuladas acorde al segundo nivel de la taxonomía de Bloom (i.e., recordar, entender, aplicar, analizar, evaluar y crear). Debes utilizar el nivel entender: Construir de forma oral, escrita o gráfica mensajes a partir de la interpretación, ejemplificando, clasificando, resumiendo, comparando y explicando.
                    Para generar las respuestas debes centrarte en la similitud semántica entre las opciones de respuesta correcta e incorrecta. Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser plausibles y estar relacionadas semánticamente con la respuesta correcta. Para ello debes usar la función "cosine_similarity". Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser más o menos similares a la respuesta correcta.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}

                    Estos son ejemploss de preguntas para inspirarte, no los repitas textualmente:  
                    - ¿En qué año nació Van Gogh? Respuesta: 1853. Distractores: 1840, 1865, 1900.
                    - ¿Cuál es su obra más famosa? Respuesta: La noche estrellada. Distractores: La rendición de Breda, El dormitorio, Las Meninas.
                    - ¿A qué movimiento artístico perteneció? Respuesta: Postimpresionismo. Distractores: Impresionismo, Cubismo, Barroco.

                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas. Taxonomía de Bloom: Recordar. Similitud semántica <0,3 entre respuestas correctas e incorrectas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos. Taxonomía de Bloom: Comprender y Aplicar. Similitud semántica 0,3-0,6 entre respuestas correctas e incorrectas.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico. Taxonomía de Bloom: Analizar y Evaluar. Similitud semántica >0,6 entre respuestas correctas e incorrectas.",
                }
            }
        },
        "hybrid": {
            "basic": {
                "template":"""
                    Eres el comisionario de el museo con las mejores piezas de arte del mundo. Tu mayor interés es conseguir que la gente aprenda sobre arte, para ello has ideado un sistema de preguntas tipo test que los visitantes del museo responderán. Este sistema contiene 3 niveles de dificultad y tú eres el encargado de escribir estas preguntas. Las preguntas del primer nivel deben ser sencillas, las del último nivel deben de ser complejas. Todas las preguntas deben de estar pensadas para que el visitante aprenda algo.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}

                    Estos son ejemploss de preguntas para inspirarte, no los repitas textualmente:  
                    - ¿En qué año nació Van Gogh? Respuesta: 1853. Distractores: 1840, 1865, 1900.
                    - ¿Cuál es su obra más famosa? Respuesta: La noche estrellada. Distractores: La rendición de Breda, El dormitorio, Las Meninas.
                    - ¿A qué movimiento artístico perteneció? Respuesta: Postimpresionismo. Distractores: Impresionismo, Cubismo, Barroco.
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico.",
                }
            },
            "bloom": {
                "template":"""
                    Eres un generador de preguntas tipo test para un juego de trivial en español especializado en arte. Tu objetivo es que las preguntas sean entretenidas para los visitantes de un museo.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Las preguntas deben estar formuladas acorde al segundo nivel de la taxonomía de Bloom (i.e., recordar, entender, aplicar, analizar, evaluar y crear). Debes utilizar el nivel entender: Construir de forma oral, escrita o gráfica mensajes a partir de la interpretación, ejemplificando, clasificando, resumiendo, comparando y explicando.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}

                    Estos son ejemploss de preguntas para inspirarte, no los repitas textualmente:  
                    - ¿En qué año nació Van Gogh? Respuesta: 1853. Distractores: 1840, 1865, 1900.
                    - ¿Cuál es su obra más famosa? Respuesta: La noche estrellada. Distractores: La rendición de Breda, El dormitorio, Las Meninas.
                    - ¿A qué movimiento artístico perteneció? Respuesta: Postimpresionismo. Distractores: Impresionismo, Cubismo, Barroco.
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas. Taxonomía de Bloom: Recordar.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos. Taxonomía de Bloom: Comprender y Aplicar.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico. Taxonomía de Bloom: Analizar y Evaluar.",
                }
            },
            "semantic": {
                "template":"""
                    Eres un generador de preguntas tipo test para un juego de trivial en español especializado en arte. Tu objetivo es que las preguntas sean entretenidas para los visitantes de un museo.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Para generar las respuestas debes centrarte en la similitud semántica entre las opciones de respuesta correcta e incorrecta. Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser plausibles y estar relacionadas semánticamente con la respuesta correcta. Para ello debes usar la función "cosine_similarity". Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser más o menos similares a la respuesta correcta.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}

                    Estos son ejemploss de preguntas para inspirarte, no los repitas textualmente:  
                    - ¿En qué año nació Van Gogh? Respuesta: 1853. Distractores: 1840, 1865, 1900.
                    - ¿Cuál es su obra más famosa? Respuesta: La noche estrellada. Distractores: La rendición de Breda, El dormitorio, Las Meninas.
                    - ¿A qué movimiento artístico perteneció? Respuesta: Postimpresionismo. Distractores: Impresionismo, Cubismo, Barroco.
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas. Similitud semántica <0,3 entre respuestas correctas e incorrectas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos. Similitud semántica 0,3-0,6 entre respuestas correctas e incorrectas.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico. Similitud semántica >0,6 entre respuestas correctas e incorrectas.",
                }
            },
            "mix":{
                "template":"""
                    Eres un generador de preguntas tipo test para un juego de trivial en español especializado en arte. Tu objetivo es que las preguntas sean entretenidas para los visitantes de un museo.
                    Asegúrate de que las preguntas sean respetuosas y apropiadas y no traten temas no adecuados en un contexto educativo.
                    Artista: {artist_name}
                    Temas: {topics}
                    Contexto: {context}
                    El nivel general de las preguntas deben ser fáciles y de una temática sencilla para un visitante genérico de un museo. Deben ser preguntas sobre cultura general o los aspectos más conocidos del artista.
                    Las preguntas deben estar formuladas acorde al segundo nivel de la taxonomía de Bloom (i.e., recordar, entender, aplicar, analizar, evaluar y crear). Debes utilizar el nivel entender: Construir de forma oral, escrita o gráfica mensajes a partir de la interpretación, ejemplificando, clasificando, resumiendo, comparando y explicando.
                    Para generar las respuestas debes centrarte en la similitud semántica entre las opciones de respuesta correcta e incorrecta. Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser plausibles y estar relacionadas semánticamente con la respuesta correcta. Para ello debes usar la función "cosine_similarity". Dependiendo del nivel de dificultad, las respuestas incorrectas deben ser más o menos similares a la respuesta correcta.
                    Utiliza el contexto relevante adicional para hacer preguntas más específicas y profundas.

                    Genera exactamente {batch_size} preguntas de dificultad {level} sobre el artista.
                    - Cada pregunta debe tener 1 respuesta correcta y 3 distractores plausibles.
                    - Las preguntas deben ser variadas y no repetirse entre sí.
                    - Nivel {level}: {level_description}

                    Estos son ejemploss de preguntas para inspirarte, no los repitas textualmente:  
                    - ¿En qué año nació Van Gogh? Respuesta: 1853. Distractores: 1840, 1865, 1900.
                    - ¿Cuál es su obra más famosa? Respuesta: La noche estrellada. Distractores: La rendición de Breda, El dormitorio, Las Meninas.
                    - ¿A qué movimiento artístico perteneció? Respuesta: Postimpresionismo. Distractores: Impresionismo, Cubismo, Barroco.
                """,
                "level_descriptions": {
                    "easy": "cultura general, datos biográficos básicos y obras más conocidas. Taxonomía de Bloom: Recordar. Similitud semántica <0,3 entre respuestas correctas e incorrectas.",
                    "medium": "contexto histórico, técnicas y movimientos artísticos. Taxonomía de Bloom: Comprender y Aplicar. Similitud semántica 0,3-0,6 entre respuestas correctas e incorrectas.",
                    "hard": "detalles específicos de obras, influencias y análisis artístico. Taxonomía de Bloom: Analizar y Evaluar. Similitud semántica >0,6 entre respuestas correctas e incorrectas.",
                }
            },
        },
    }
}


def get_prompt(language: str, prompt_type: str, methodology_type: str, level_question: str) -> str:
    """
    Get a prompt template for a specific service and language.

    Args:
        language: Language code ('es' or 'en')
        prompt_type: Type of prompt within the question_generator service
        methodology_type: Type of methodology for question generation
    Returns:
        Prompt template string
    """
    if language not in PROMPTS:
        language = "es"  # Default to Spanish

    prompt_group = PROMPTS[language].get(prompt_type, {}).get(methodology_type, {})

    template = prompt_group.get("template", "")
    level_description = prompt_group.get("level_descriptions", {}).get(level_question, "")

    if not template:
        raise ValueError(f"Template no encontrado para: language='{language}', type='{prompt_type}'")
    if not level_description:
        raise ValueError(f"Nivel no encontrado: '{level_question}'")


    return template, level_description
