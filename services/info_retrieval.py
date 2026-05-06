import os
import json
import logging
import re
from datetime import datetime
from typing import Any, Dict

from langchain_tavily import TavilySearch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from prompts.infoRetrieval_prompt import get_prompt as get_info_prompt

logger = logging.getLogger(__name__)


class ArtistProfile(BaseModel):
    occupation: str = Field(description="The artist's main profession.")
    known_for: str = Field(description="Key achievements and milestones.")
    artworks: str = Field(description="Most important artworks.")
    interesting_facts: str = Field(description="Curious facts and anecdotes.")


class InfoRetrievalService:
    """
    Retrieves and structures biographical information about an artist.

    Process:
        1. Search the web using Tavily.
        2. Extract structured data with an LLM.
        3. Cache the result locally as JSON.
    """

    def __init__(self, llm_instance, language: str = "es"):
        self.language = language
        self.llm = llm_instance

        tavily_api_key = os.environ["TAVILY_API_KEY"]
        self.tavily_search = TavilySearch(
            max_results=3,
            search_depth="advanced",
            tavily_api_key=tavily_api_key,
        )

        self.cache_dir = os.getenv("CACHE_DIR", "data/cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        logger.info("InfoRetrievalService initialised.")

    def get_artist_info(self, artist_name: str) -> Dict[str, Any]:
        """
        Return structured artist information, served from cache when available.
        """
        cache_key = re.sub(r"[^\w\s]", "", artist_name).replace(" ", "_").lower()
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")

        if os.path.exists(cache_file):
            logger.info("Cache hit for '%s'.", artist_name)
            with open(cache_file, encoding="utf-8") as f:
                return json.load(f)

        logger.info("Fetching information for '%s' via Tavily.", artist_name)

        try:
            biography_query = get_info_prompt(self.language, "biography_query").format(
                artist_name=artist_name
            )
            biographical_context = self.tavily_search.run(biography_query)

            dossier_header = get_info_prompt(self.language, "dossier_header").format(
                artist_name=artist_name.upper()
            )
            section_note = get_info_prompt(self.language, "section1_note")
            full_context = (
                f"{dossier_header}\n\n{section_note}\n"
                f"{'-' * 50}\n{biographical_context}\n"
            )
        except Exception:
            logger.exception("Web search failed for '%s'.", artist_name)
            return {"error": "Web search failed", "name": artist_name}

        if not full_context.strip():
            return {"error": "No content found", "name": artist_name}

        parser = JsonOutputParser(pydantic_object=ArtistProfile)
        prompt = ChatPromptTemplate.from_messages([
            ("system", get_info_prompt(self.language, "info_retrieval", "system_prompt")),
            ("user", get_info_prompt(self.language, "info_retrieval", "user_prompt")),
        ])
        chain = prompt | self.llm | parser

        try:
            extracted = chain.invoke({
                "artist_name": artist_name,
                "full_context_text": full_context,
                "format_instructions": parser.get_format_instructions(),
            })
        except Exception:
            logger.exception("LLM extraction failed for '%s'.", artist_name)
            return {"error": "LLM extraction failed", "name": artist_name}

        if isinstance(extracted, list) and extracted:
            extracted = extracted[0]
        if hasattr(extracted, "dict"):
            extracted = extracted.dict()
        if not isinstance(extracted, dict):
            return {"error": "Invalid structured output", "name": artist_name}

        info = {
            "name": artist_name,
            "search_time": datetime.now().isoformat(),
            "basic_info": extracted,
            "interesting_facts": extracted.get("interesting_facts"),
            "raw_text": full_context,
        }

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

        logger.info("Artist info for '%s' cached at %s.", artist_name, cache_file)
        return info
