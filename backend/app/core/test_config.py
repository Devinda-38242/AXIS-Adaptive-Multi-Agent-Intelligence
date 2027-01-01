from app.core.config import PROJECT_ROOT, Settings


def test_gemini_model_fallback_matches_example(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    settings = Settings(_env_file=None)
    example = (PROJECT_ROOT / "backend" / ".env.example").read_text(encoding="utf-8")
    documented_model = next(
        line.partition("=")[2].strip()
        for line in example.splitlines()
        if line.startswith("GEMINI_MODEL=")
    )

    assert settings.GEMINI_MODEL == "gemini-3.5-flash"
    assert settings.GEMINI_MODEL == documented_model
    assert settings.GEMINI_EMBEDDING_MODEL == "gemini-embedding-001"
    assert settings.MEMORY_EXTRACTION_MODEL == ""
