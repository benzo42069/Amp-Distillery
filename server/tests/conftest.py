import pytest
from fastapi.testclient import TestClient

from server.app import Services, create_app
from server.auth import Verifier
from server.config import Settings
from server.db import Db
from server.gpu import Recorder
from server.ops import LocalAuthAdmin

from . import harness as H


@pytest.fixture
def dburi():
    uri = H.fresh_database()
    try:
        yield uri
    finally:
        H.drop_database(uri)


@pytest.fixture
def keys():
    return H.Keys()


@pytest.fixture
def services(dburi, keys, tmp_path):
    settings = Settings(database_url=dburi, supabase_url=H.SUPABASE_URL, supabase_anon_key="anon-public",
                        storage="local", local_storage_dir=str(tmp_path / "storage"), link_secret="test-secret",
                        gpu="fake", background=False, public_url="http://testserver", step_choices=())
    db = Db(dburi, max_size=20)
    s = Services(settings, db, Verifier(H.SUPABASE_URL, jwks_client=keys.jwks_client()), gpu=Recorder(),
                 auth_admin=LocalAuthAdmin(db))
    yield s
    db.close()


@pytest.fixture
def client(services):
    with TestClient(create_app(services)) as c:
        yield c


@pytest.fixture
def make_user(dburi, keys):
    def make(email="user@example.com", confirmed=True, anonymous=False):
        uid = H.add_auth_user(dburi, email, confirmed, anonymous)
        return uid, {"Authorization": f"Bearer {keys.token(uid, email, is_anonymous=anonymous)}"}
    return make
