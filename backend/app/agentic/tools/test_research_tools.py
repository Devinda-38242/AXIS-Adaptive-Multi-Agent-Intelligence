
import asyncio

import httpx
import pytest

from app.agentic.tools import research_tools


class FakeResponse:
    def __init__(self, data, status_error=None):
        self.data = data
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error:
            raise self.status_error

    def json(self):
        return self.data


class FakeAsyncClient:
    def __init__(self, responses):
        self.responses = responses
        self.requested_urls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False

    async def get(self, url, params=None):
        self.requested_urls.append(url)

        response = self.responses.get(url)

        if isinstance(response, Exception):
            raise response

        if response is None:
            raise AssertionError(f"Unexpected URL: {url}")

        return response


def create_openalex_record(
    doi="https://doi.org/10.1234/example",
    title="Artificial Intelligence in Education",
):
    return {
        "id": "https://openalex.org/W123456",
        "title": title,
        "publication_year": 2025,
        "doi": doi,
        "cited_by_count": 15,
        "authorships": [
            {
                "author": {
                    "display_name": "Jane Smith"
                }
            }
        ],
        "primary_location": {
            "landing_page_url": "https://example.org/paper",
            "source": {
                "display_name": "Journal of AI Research"
            },
        },
        "abstract_inverted_index": {
            "Artificial": [0],
            "intelligence": [1],
            "improves": [2],
            "learning": [3],
        },
    }


def create_crossref_record(
    doi="10.1234/example",
    title="Artificial Intelligence in Education",
):
    return {
        "DOI": doi,
        "title": [title],
        "author": [
            {
                "given": "Jane",
                "family": "Smith",
            }
        ],
        "published-print": {
            "date-parts": [[2025, 5, 10]]
        },
        "container-title": ["Journal of AI Research"],
        "URL": "https://doi.org/10.1234/example",
        "is-referenced-by-count": 15,
    }


def install_fake_client(monkeypatch, responses):
    fake_client = FakeAsyncClient(responses)

    monkeypatch.setattr(
        research_tools.httpx,
        "AsyncClient",
        lambda **kwargs: fake_client,
    )

    return fake_client


def test_search_both_providers(monkeypatch):
    print("\nTesting search across both providers...")

    responses = {
        research_tools.OPENALEX_URL: FakeResponse({
            "results": [create_openalex_record()]
        }),
        research_tools.CROSSREF_URL: FakeResponse({
            "message": {
                "items": [create_crossref_record()]
            }
        }),
    }

    install_fake_client(monkeypatch, responses)

    result = asyncio.run(
        research_tools.search_research_sources(
            "Artificial Intelligence in Education"
        )
    )

    assert result["search_status"] == "success"
    assert result["result_count"] == 1
    assert len(result["provider_errors"]) == 0

    print("Both providers searched successfully.")


def test_doi_deduplication(monkeypatch):
    print("\nTesting DOI-based deduplication...")

    responses = {
        research_tools.OPENALEX_URL: FakeResponse({
            "results": [create_openalex_record()]
        }),
        research_tools.CROSSREF_URL: FakeResponse({
            "message": {
                "items": [create_crossref_record()]
            }
        }),
    }

    install_fake_client(monkeypatch, responses)

    result = asyncio.run(
        research_tools.search_research_sources("AI education")
    )

    assert result["result_count"] == 1
    assert result["results"][0]["doi"] == "10.1234/example"

    print("Duplicate publications removed successfully.")


def test_abstract_reconstruction():
    print("\nTesting OpenAlex abstract reconstruction...")

    abstract = research_tools._reconstruct_abstract({
        "learning": [3],
        "Artificial": [0],
        "improves": [2],
        "intelligence": [1],
    })

    assert abstract == "Artificial intelligence improves learning"

    print("Abstract reconstructed correctly.")


def test_missing_abstract():
    print("\nTesting missing abstract handling...")

    assert research_tools._reconstruct_abstract(None) is None
    assert research_tools._reconstruct_abstract({}) is None

    print("Missing abstracts handled correctly.")


def test_normalise_doi():
    print("\nTesting DOI normalisation...")

    assert (
        research_tools._normalise_doi(
            "https://doi.org/10.1234/ABC"
        )
        == "10.1234/abc"
    )

    assert research_tools._normalise_doi(None) is None

    print("DOI normalisation passed.")


def test_single_provider_failure(monkeypatch):
    print("\nTesting partial provider failure...")

    responses = {
        research_tools.OPENALEX_URL: FakeResponse({
            "results": [create_openalex_record()]
        }),
        research_tools.CROSSREF_URL: httpx.TimeoutException(
            "Crossref request timed out."
        ),
    }

    install_fake_client(monkeypatch, responses)

    result = asyncio.run(
        research_tools.search_research_sources("AI education")
    )

    assert result["result_count"] == 1
    assert len(result["provider_errors"]) == 1
    assert result["provider_errors"][0]["provider"] == "crossref"
    assert result["search_status"] == "success"

    print("Successful provider results retained.")


def test_all_providers_fail(monkeypatch):
    print("\nTesting complete provider failure...")

    responses = {
        research_tools.OPENALEX_URL: httpx.TimeoutException(
            "OpenAlex timeout."
        ),
        research_tools.CROSSREF_URL: httpx.ConnectError(
            "Crossref connection failed."
        ),
    }

    install_fake_client(monkeypatch, responses)

    result = asyncio.run(
        research_tools.search_research_sources("AI education")
    )

    assert result["result_count"] == 0
    assert len(result["provider_errors"]) == 2
    assert result["search_status"] == "unavailable"

    print("Complete provider failure handled correctly.")


def test_no_results(monkeypatch):
    print("\nTesting empty search results...")

    responses = {
        research_tools.OPENALEX_URL: FakeResponse({
            "results": []
        }),
        research_tools.CROSSREF_URL: FakeResponse({
            "message": {
                "items": []
            }
        }),
    }

    install_fake_client(monkeypatch, responses)

    result = asyncio.run(
        research_tools.search_research_sources("unknown topic")
    )

    assert result["result_count"] == 0
    assert result["search_status"] == "no_results"
    assert result["provider_errors"] == []

    print("Empty search results handled correctly.")


def test_invalid_search_parameters():
    print("\nTesting invalid search parameters...")

    with pytest.raises(ValueError):
        asyncio.run(
            research_tools.search_research_sources("")
        )

    with pytest.raises(ValueError):
        asyncio.run(
            research_tools.search_research_sources(
                "AI education",
                limit=0,
            )
        )

    with pytest.raises(ValueError):
        asyncio.run(
            research_tools.search_research_sources(
                "AI education",
                limit=30,
            )
        )

    with pytest.raises(TypeError):
        asyncio.run(
            research_tools.search_research_sources(
                "AI education",
                limit="10",
            )
        )

    print("Invalid search parameters rejected.")


def test_invalid_providers():
    print("\nTesting invalid provider selection...")

    with pytest.raises(ValueError):
        asyncio.run(
            research_tools.search_research_sources(
                "AI education",
                providers=[],
            )
        )

    with pytest.raises(ValueError):
        asyncio.run(
            research_tools.search_research_sources(
                "AI education",
                providers=["unknown"],
            )
        )

    with pytest.raises(ValueError):
        asyncio.run(
            research_tools.search_research_sources(
                "AI education",
                providers=["openalex", "openalex"],
            )
        )

    print("Invalid provider selections rejected.")


def test_crossref_record_normalisation():
    print("\nTesting Crossref record normalisation...")

    result = research_tools._extract_crossref_record(
        create_crossref_record()
    )

    assert result["provider"] == "crossref"
    assert result["title"] == "Artificial Intelligence in Education"
    assert result["authors"] == ["Jane Smith"]
    assert result["publication_year"] == 2025
    assert result["doi"] == "10.1234/example"

    print("Crossref record normalised correctly.")


if __name__ == "__main__":
    print("=" * 60)
    print("AXIS RESEARCH TOOLS TEST")
    print("=" * 60)

    pytest.main([__file__, "-v", "-s"])
