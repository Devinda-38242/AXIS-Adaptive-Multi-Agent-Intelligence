from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import Base
from app.db.models import User
from app.db.session import get_db
from app.main import app
from app.security.auth import get_current_user, require_csrf


@pytest.fixture
def dataset_api(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    with Session() as db:
        owner = User(id="owner-1", email="owner@example.com", full_name="Owner", password_hash="unused")
        other = User(id="owner-2", email="other@example.com", full_name="Other", password_hash="unused")
        db.add_all([owner, other])
        db.commit()

    current_user_id = {"value": "owner-1"}

    def override_db():
        with Session() as db:
            yield db

    def override_user():
        with Session() as db:
            return db.get(User, current_user_id["value"])

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user
    app.dependency_overrides[require_csrf] = lambda: None
    monkeypatch.setattr("app.services.datasets.dataset_service.settings.DATASET_STORAGE_DIR", str(tmp_path / "datasets"))
    client = TestClient(app)
    yield client, current_user_id, Session, tmp_path / "datasets"
    app.dependency_overrides.clear()
    engine.dispose()


def _csv_bytes() -> bytes:
    frame = pd.DataFrame({"region": ["West", "East", None], "sales": [10, 20, 30]})
    return frame.to_csv(index=False).encode("utf-8")


def test_csv_upload_catalogue_preview_profile_and_delete(dataset_api):
    client, _current_user, _session, storage = dataset_api
    uploaded = client.post("/api/v1/datasets", files={"file": ("../retail.csv", _csv_bytes(), "text/csv")})
    assert uploaded.status_code == 201
    dataset = uploaded.json()
    assert dataset["name"] == "retail.csv"
    assert dataset["file_format"] == "csv"
    assert dataset["row_count"] == 3
    assert dataset["column_count"] == 2
    stored_files = list(storage.glob("*.csv"))
    assert len(stored_files) == 1
    assert stored_files[0].name != "retail.csv"

    second_upload = client.post(
        "/api/v1/datasets",
        files={"file": ("inventory.csv", _csv_bytes(), "text/csv")},
    )
    assert second_upload.status_code == 201

    listing = client.get("/api/v1/datasets", params={"limit": 1, "search": "retail"})
    assert listing.status_code == 200
    assert listing.json()["total"] == 1
    assert listing.json()["items"][0]["id"] == dataset["id"]
    paged = client.get("/api/v1/datasets", params={"offset": 1, "limit": 1})
    assert paged.json()["total"] == 2
    assert len(paged.json()["items"]) == 1

    detail = client.get(f"/api/v1/datasets/{dataset['id']}")
    assert detail.status_code == 200
    assert {column["name"] for column in detail.json()["columns"]} == {"region", "sales"}
    preview = client.get(f"/api/v1/datasets/{dataset['id']}/preview", params={"offset": 1, "limit": 1})
    assert preview.status_code == 200
    assert preview.json()["rows"] == [{"region": "East", "sales": 20}]

    profile = client.get(f"/api/v1/datasets/{dataset['id']}/profile")
    assert profile.status_code == 200
    assert profile.json()["profile"]["dataset_overview"]["total_missing_values"] == 1

    deleted = client.delete(f"/api/v1/datasets/{dataset['id']}")
    assert deleted.status_code == 200
    assert not stored_files[0].exists()
    assert client.get(f"/api/v1/datasets/{dataset['id']}").status_code == 404


def test_xlsx_upload_and_invalid_formats(dataset_api):
    client, _current_user, _session, _storage = dataset_api
    content = BytesIO()
    pd.DataFrame({"amount": [1, 2]}).to_excel(content, index=False, engine="openpyxl")
    response = client.post("/api/v1/datasets", files={"file": ("sales.xlsx", content.getvalue(), "application/octet-stream")})
    assert response.status_code == 201
    assert response.json()["file_format"] == "xlsx"
    assert response.json()["row_count"] == 2

    unsupported = client.post("/api/v1/datasets", files={"file": ("sales.txt", b"a,b\n1,2", "text/plain")})
    assert unsupported.status_code == 415
    malformed = client.post("/api/v1/datasets", files={"file": ("bad.xlsx", b"not a workbook", "application/octet-stream")})
    assert malformed.status_code == 422


def test_upload_size_limit_and_empty_dataset(dataset_api, monkeypatch):
    client, _current_user, _session, _storage = dataset_api
    monkeypatch.setattr("app.api.routes.datasets.settings.DATASET_MAX_FILE_SIZE_BYTES", 1024 * 1024)
    oversized = client.post("/api/v1/datasets", files={"file": ("large.csv", b"x" * (1024 * 1024 + 1), "text/csv")})
    assert oversized.status_code == 413
    empty = client.post("/api/v1/datasets", files={"file": ("empty.csv", b"", "text/csv")})
    assert empty.status_code == 400


def test_dataset_ownership_pagination_and_missing_resource(dataset_api):
    client, current_user_id, _session, _storage = dataset_api
    created = client.post("/api/v1/datasets", files={"file": ("retail.csv", _csv_bytes(), "text/csv")}).json()
    current_user_id["value"] = "owner-2"
    assert client.get("/api/v1/datasets").json()["total"] == 0
    assert client.get(f"/api/v1/datasets/{created['id']}").status_code == 404
    assert client.get(f"/api/v1/datasets/{created['id']}/preview").status_code == 404
    assert client.get(f"/api/v1/datasets/{created['id']}/profile").status_code == 404
    assert client.delete(f"/api/v1/datasets/{created['id']}").status_code == 404
    assert client.delete("/api/v1/datasets/missing").status_code == 404


def test_dataset_endpoints_require_an_authenticated_user(dataset_api):
    client, _current_user, _session, _storage = dataset_api
    app.dependency_overrides.pop(get_current_user)
    assert client.get("/api/v1/datasets").status_code == 401


def test_upload_and_delete_require_csrf_protection(dataset_api):
    client, _current_user, _session, _storage = dataset_api
    app.dependency_overrides.pop(require_csrf)
    assert client.post(
        "/api/v1/datasets",
        files={"file": ("retail.csv", _csv_bytes(), "text/csv")},
    ).status_code == 403
