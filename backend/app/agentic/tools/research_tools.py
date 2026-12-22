
import asyncio
import re
from typing import Any

import httpx


OPENALEX_URL = "https://api.openalex.org/works"
CROSSREF_URL = "https://api.crossref.org/works"

REQUEST_TIMEOUT = 20.0
MAX_RESULTS = 25

DEFAULT_HEADERS = {
    "User-Agent": "AXIS-Academic-Research-Agent/1.0"
}


def _validate_search_input(query: str, limit: int) -> None:
    """Validate research search parameters."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Research query must be a non-empty string.")

    if not isinstance(limit, int) or isinstance(limit, bool):
        raise TypeError("Result limit must be an integer.")

    if not 1 <= limit <= MAX_RESULTS:
        raise ValueError(
            f"Result limit must be between 1 and {MAX_RESULTS}."
        )


def _reconstruct_abstract(
    inverted_index: dict[str, list[int]] | None,
) -> str | None:
    """Reconstruct an abstract from OpenAlex's inverted index."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None

    positioned_words = []

    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue

        for position in positions:
            if isinstance(position, int) and position >= 0:
                positioned_words.append((position, word))

    if not positioned_words:
        return None

    positioned_words.sort(key=lambda item: item[0])

    return " ".join(
        word for _, word in positioned_words
    )


def _normalise_doi(doi: str | None) -> str | None:
    """Normalise DOI values for comparison and deduplication."""
    if not isinstance(doi, str) or not doi.strip():
        return None

    doi = doi.strip()

    doi = re.sub(
        r"^https?://(dx\.)?doi\.org/",
        "",
        doi,
        flags=re.IGNORECASE,
    )

    return doi.lower()


def _extract_openalex_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAlex record into the AXIS research format."""
    primary_location = record.get("primary_location") or {}
    source = primary_location.get("source") or {}

    authors = []

    for authorship in record.get("authorships") or []:
        author = authorship.get("author") or {}
        name = author.get("display_name")

        if name:
            authors.append(name)

    return {
        "provider": "openalex",
        "source_id": record.get("id"),
        "title": record.get("title"),
        "authors": authors,
        "publication_year": record.get("publication_year"),
        "venue": source.get("display_name"),
        "doi": _normalise_doi(record.get("doi")),
        "url": primary_location.get("landing_page_url"),
        "abstract": _reconstruct_abstract(
            record.get("abstract_inverted_index")
        ),
        "cited_by_count": record.get("cited_by_count"),
    }


def _extract_crossref_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a Crossref record into the AXIS research format."""
    authors = []

    for author in record.get("author") or []:
        given = author.get("given", "")
        family = author.get("family", "")
        name = " ".join(
            part for part in [given, family] if part
        ).strip()

        if name:
            authors.append(name)

    published = record.get("published-print") or record.get(
        "published-online"
    ) or record.get("created") or {}

    date_parts = published.get("date-parts") or []
    publication_year = None

    if date_parts and date_parts[0]:
        publication_year = date_parts[0][0]

    title_values = record.get("title") or []
    title = title_values[0] if title_values else None

    container_titles = record.get("container-title") or []
    venue = container_titles[0] if container_titles else None

    doi = _normalise_doi(record.get("DOI"))

    return {
        "provider": "crossref",
        "source_id": record.get("DOI"),
        "title": title,
        "authors": authors,
        "publication_year": publication_year,
        "venue": venue,
        "doi": doi,
        "url": record.get("URL"),
        "abstract": record.get("abstract"),
        "cited_by_count": record.get("is-referenced-by-count"),
    }


async def _fetch_json(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Request and validate a JSON API response."""
    response = await client.get(url, params=params)
    response.raise_for_status()

    data = response.json()

    if not isinstance(data, dict):
        raise ValueError("Research provider returned an invalid response.")

    return data


async def _search_openalex(
    query: str,
    limit: int,
    client: httpx.AsyncClient,
) -> list[dict[str, Any]]:
    """Search scholarly works using OpenAlex."""
    data = await _fetch_json(
        client,
        OPENALEX_URL,
        {
            "search": query,
            "per-page": limit,
        },
    )

    records = data.get("results", [])

    if not isinstance(records, list):
        raise ValueError("OpenAlex returned an invalid results collection.")

    return [
        _extract_openalex_record(record)
        for record in records
        if isinstance(record, dict)
    ]


async def _search_crossref(
    query: str,
    limit: int,
    client: httpx.AsyncClient,
) -> list[dict[str, Any]]:
    """Search scholarly works using Crossref."""
    data = await _fetch_json(
        client,
        CROSSREF_URL,
        {
            "query": query,
            "rows": limit,
        },
    )

    message = data.get("message") or {}
    records = message.get("items", [])

    if not isinstance(records, list):
        raise ValueError("Crossref returned an invalid results collection.")

    return [
        _extract_crossref_record(record)
        for record in records
        if isinstance(record, dict)
    ]


def _deduplicate_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove duplicate publications using DOI or source identifiers."""
    unique_records = []
    seen = set()

    for record in records:
        doi = record.get("doi")

        if doi:
            identifier = ("doi", doi)
        else:
            source_id = record.get("source_id")

            if source_id:
                identifier = ("source", source_id.lower())
            else:
                title = (record.get("title") or "").strip().lower()
                year = record.get("publication_year")

                if not title:
                    continue

                identifier = ("title_year", title, year)

        if identifier in seen:
            continue

        seen.add(identifier)
        unique_records.append(record)

    return unique_records


async def search_research_sources(
    query: str,
    limit: int = 10,
    providers: list[str] | None = None,
) -> dict[str, Any]:
    """
    Search OpenAlex and Crossref for scholarly publications.

    Provider failures are reported separately so successful
    results from another provider can still be returned.
    """
    _validate_search_input(query, limit)

    if providers is None:
        providers = ["openalex", "crossref"]

    if not isinstance(providers, list) or not providers:
        raise ValueError("At least one research provider is required.")

    supported_providers = {"openalex", "crossref"}

    if any(
        not isinstance(provider, str)
        or provider not in supported_providers
        for provider in providers
    ):
        raise ValueError(
            "Supported research providers are: openalex and crossref."
        )

    if len(set(providers)) != len(providers):
        raise ValueError("Duplicate research providers are not allowed.")

    results = []
    errors = []

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT,
        headers=DEFAULT_HEADERS,
    ) as client:

        async def run_provider(provider: str):
            try:
                if provider == "openalex":
                    records = await _search_openalex(
                        query, limit, client
                    )
                else:
                    records = await _search_crossref(
                        query, limit, client
                    )

                return provider, records, None

            except (httpx.HTTPError, ValueError) as exc:
                return provider, [], str(exc)

        provider_results = await asyncio.gather(
            *[
                run_provider(provider)
                for provider in providers
            ]
        )

    for provider, records, error in provider_results:
        results.extend(records)

        if error is not None:
            errors.append({
                "provider": provider,
                "error": error,
            })

    unique_results = _deduplicate_records(results)

    return {
        "query": query.strip(),
        "providers_searched": providers,
        "result_count": len(unique_results),
        "results": unique_results,
        "provider_errors": errors,
        "search_status": (
            "success"
            if unique_results
            else "unavailable"
            if errors
            else "no_results"
        ),
    }
