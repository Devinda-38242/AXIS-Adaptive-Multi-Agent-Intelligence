
import json
from typing import Any

from app.agentic.tools.research_tools import search_research_sources
from app.services.llm import get_llm_service


class ResearchAgent:
    """Search academic sources and synthesise evidence-based findings."""

    def __init__(self):
        self.llm = get_llm_service()

    async def research_topic(
        self,
        query: str,
        limit: int = 10,
        providers: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Search academic sources and generate an evidence-based synthesis.

        Retrieved source records are preserved even if Gemini synthesis fails.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Research query must be a non-empty string.")

        # Retrieve academic source metadata and available abstracts.
        search_result = await search_research_sources(
            query=query,
            limit=limit,
            providers=providers,
        )

        sources = search_result.get("results", [])
        provider_errors = search_result.get("provider_errors", [])
        search_status = search_result.get("search_status", "unavailable")

        result = {
            "query": query.strip(),
            "search_status": search_status,
            "source_count": len(sources),
            "sources": sources,
            "provider_errors": provider_errors,
            "research_summary": "",
            "synthesis_status": "not_attempted",
            "synthesis_error": None,
        }

        # Do not ask Gemini to synthesise when no evidence was retrieved.
        if not sources:
            result["synthesis_status"] = "unavailable"
            result["synthesis_error"] = (
                "No academic sources were retrieved. "
                "A research synthesis could not be generated."
            )
            return result

        # Limit the prompt size while retaining complete source records
        # in the returned result for downstream citation and reporting.
        prompt_sources = []

        for source in sources:
            prompt_sources.append({
                "title": source.get("title"),
                "authors": source.get("authors", []),
                "publication_year": source.get("publication_year"),
                "venue": source.get("venue"),
                "doi": source.get("doi"),
                "url": source.get("url"),
                "abstract": (
                    source.get("abstract")[:4000]
                    if isinstance(source.get("abstract"), str)
                    else None
                ),
                "cited_by_count": source.get("cited_by_count"),
                "provider": source.get("provider"),
            })

        prompt = f"""
You are the academic research synthesis component of AXIS,
an adaptive multi-agent intelligence platform.

Research topic:
{query.strip()}

Retrieved academic source records:
{json.dumps(prompt_sources, indent=2, ensure_ascii=False)}

Your task is to produce a clear, structured research synthesis.

STRICT EVIDENCE AND CITATION RULES:

1. Use only the information contained in the supplied source records.
2. Do not invent research papers, authors, publication dates, DOIs,
   URLs, statistics, findings, or citations.
3. Support source-based claims with the relevant source title and
   DOI or URL when available.
4. If a source has no abstract, do not infer its research findings
   from its title or metadata.
5. Distinguish evidence stated in abstracts from your own cautious
   interpretation.
6. Do not claim that you have read the full text of any paper.
   The supplied information consists of metadata and available
   abstracts only.
7. Do not treat citation counts as proof of research quality.
8. Identify limitations caused by missing abstracts, incomplete
   metadata, or a small number of retrieved sources.
9. If the available evidence does not support a conclusion,
   explicitly say so.
10. Do not introduce external references or unsupported facts.

Use this structure:

## 1. Research Overview
Briefly describe the topic and the scope of the retrieved evidence.

## 2. Key Findings
Summarise findings that are explicitly supported by the supplied
abstracts. Reference the relevant sources.

## 3. Common Themes
Identify recurring themes across the available sources, where
supported by the evidence.

## 4. Research Gaps and Limitations
Describe missing information, limitations, and areas that cannot
be evaluated from the available records.

## 5. Overall Synthesis
Provide a cautious conclusion based only on the retrieved evidence.

Keep the report academically clear, objective, and appropriately
qualified.
"""

        try:
            synthesis = await self.llm.generate_text(prompt)

            if not isinstance(synthesis, str) or not synthesis.strip():
                result["synthesis_status"] = "unavailable"
                result["synthesis_error"] = (
                    "Gemini returned an empty research synthesis."
                )
                return result

            result["research_summary"] = synthesis.strip()
            result["synthesis_status"] = "success"

        except (RuntimeError, ValueError) as exc:
            result["synthesis_status"] = "error"
            result["synthesis_error"] = str(exc)

        return result
