import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import AuthSession, User
from app.db.session import get_db
from app.main import app
from app.security.auth import hash_session_token, password_hasher


def test_authentication_lifecycle_and_password_storage():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)
    try:
        assert client.get("/api/v1/auth/me").status_code == 401
        csrf = client.get("/api/v1/auth/csrf").json()["csrf_token"]
        headers = {"X-CSRF-Token": csrf}
        payload = {
            "full_name": "Ada AXIS",
            "email": " ADA@example.com ",
            "password": "a sufficiently long password 42",
        }
        registered = client.post("/api/v1/auth/register", json=payload, headers=headers)
        assert registered.status_code == 201
        assert registered.json()["email"] == "ada@example.com"
        assert "password_hash" not in registered.json()
        cookie = client.cookies.get("axis_session")
        assert cookie and "httponly" in registered.headers.get("set-cookie", "").lower()

        with session_factory() as db:
            user = db.scalar(select(User).where(User.email == "ada@example.com"))
            assert user is not None
            assert user.password_hash != payload["password"]
            assert password_hasher.verify(user.password_hash, payload["password"])
            session = db.scalar(select(AuthSession).where(AuthSession.user_id == user.id))
            assert session is not None
            assert session.token_hash == hash_session_token(cookie)
            assert cookie not in session.token_hash

        restored = client.get("/api/v1/auth/me")
        assert restored.status_code == 200
        assert restored.json()["id"] == registered.json()["id"]

        duplicate = client.post(
            "/api/v1/auth/register",
            json={**payload, "email": "ada@example.com"},
            headers=headers,
        )
        assert duplicate.status_code == 409
        assert "password" not in duplicate.text.lower()
        invalid_password = client.post(
            "/api/v1/auth/register",
            json={"full_name": "Ada", "email": "ada@example.com", "password": "tiny-secret"},
            headers=headers,
        )
        assert invalid_password.status_code == 422
        assert "tiny-secret" not in invalid_password.text

        assert client.post(
            "/api/v1/auth/login",
            json={"email": "ada@example.com", "password": "incorrect password"},
            headers=headers,
        ).status_code == 401
        logged_in = client.post(
            "/api/v1/auth/login",
            json={"email": "ada@example.com", "password": payload["password"]},
            headers=headers,
        )
        assert logged_in.status_code == 200
        assert client.get("/api/v1/auth/me").status_code == 200
        login_cookie = client.cookies.get("axis_session")

        no_csrf = TestClient(app)
        assert no_csrf.post("/api/v1/auth/logout").status_code == 403
        assert client.post("/api/v1/auth/logout", headers=headers).status_code == 204
        assert client.get("/api/v1/auth/me").status_code == 401

        assert client.post(
            "/api/v1/auth/login",
            json={"email": "ada@example.com", "password": payload["password"]},
            headers=headers,
        ).status_code == 200
        login_cookie = client.cookies.get("axis_session")
        assert login_cookie
        expired_client = TestClient(app)
        expired_client.cookies.set("axis_session", login_cookie)
        with session_factory() as db:
            session = db.scalar(select(AuthSession).where(AuthSession.token_hash == hash_session_token(login_cookie)))
            assert session is not None
            session.expires_at = datetime.now(UTC) - timedelta(seconds=1)
            db.commit()
        assert expired_client.get("/api/v1/auth/me").status_code == 401
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_auth_migration_preserves_legacy_conversation_rows():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    migration_path = Path(__file__).parents[3] / "migrations" / "versions" / "c82d90aab431_add_email_auth_and_sessions.py"
    spec = importlib.util.spec_from_file_location("axis_auth_migration", migration_path)
    assert spec and spec.loader
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE conversations (id VARCHAR(36) PRIMARY KEY, session_id VARCHAR(255), user_id VARCHAR(255))"))
            connection.execute(text("INSERT INTO conversations (id, session_id, user_id) VALUES ('legacy-id', 'legacy-session', 'axis-local-development-user')"))
            with Operations.context(MigrationContext.configure(connection)):
                migration.upgrade()
            assert {"auth_users", "auth_sessions", "conversations"}.issubset(set(inspect(connection).get_table_names()))
            preserved = connection.execute(text("SELECT id, session_id, user_id FROM conversations")).one()
            assert preserved == ("legacy-id", "legacy-session", "axis-local-development-user")
    finally:
        engine.dispose()
