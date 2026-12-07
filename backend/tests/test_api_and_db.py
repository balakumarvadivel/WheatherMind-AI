"""Tests for FastAPI API endpoints, authentication/RBAC, and SQLAlchemy DB persistence."""
from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.security import hash_password
from app.database import Base, Location, UserAccount, get_db
from app.main import app


def test_api_health_locations_auth_and_rbac(tmp_path):
    db_path = tmp_path / "test_api.db"
    test_engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=test_engine, autocommit=False, autoflush=False)
    Base.metadata.create_all(bind=test_engine)

    # Seed location and admin
    s = TestingSession()
    s.add(Location(code="TN-CHN", name="Chennai", region="Tamil Nadu", country="India", scope="tamil_nadu", latitude=13.0827, longitude=80.2707, elevation_m=6.0))
    s.add(UserAccount(email="admin@test.ai", full_name="Admin", password_hash=hash_password("secret123"), role="admin"))
    s.commit()
    s.close()

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        locs = client.get("/api/locations")
        assert locs.status_code == 200
        assert locs.json()["count"] == 1

        # Unauthenticated admin route must reject with 401
        unauth = client.post("/api/models/train", json={"fast": True})
        assert unauth.status_code == 401

        # Viewer account registration + login must get 403 on admin/analyst route
        reg = client.post("/api/auth/register", json={"email": "viewer@test.ai", "full_name": "Viewer", "password": "password123"})
        assert reg.status_code == 200
        viewer_tok = reg.json()["access_token"]
        forb = client.post("/api/locations", json={"code": "TN-VLR", "name": "Vellore", "latitude": 12.91, "longitude": 79.13}, headers={"Authorization": f"Bearer {viewer_tok}"})
        assert forb.status_code == 403

        # Admin login succeeds & can create location
        adm = client.post("/api/auth/login", json={"email": "admin@test.ai", "password": "secret123"})
        assert adm.status_code == 200
        adm_tok = adm.json()["access_token"]
        created = client.post("/api/locations", json={"code": "TN-VLR", "name": "Vellore", "latitude": 12.91, "longitude": 79.13}, headers={"Authorization": f"Bearer {adm_tok}"})
        assert created.status_code == 201
    finally:
        app.dependency_overrides.clear()
