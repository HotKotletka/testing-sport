from http import HTTPStatus

import pytest

from sportflow_tests.config import get_config
from sportflow_tests.client import ApiClient


@pytest.mark.smoke
def test_login_success(api_client: ApiClient):
    cfg = get_config()
    assert cfg.auth_email and cfg.auth_password, "Нужно задать SPORTFLOW_TEST_USER_EMAIL/PASSWORD"

    resp = api_client.login(cfg.auth_email, cfg.auth_password)

    assert resp.status_code == HTTPStatus.OK
    data = resp.json()
    assert "access_token" in data
    assert data["user"]["email"] == cfg.auth_email


def test_login_invalid_password(api_client: ApiClient):
    cfg = get_config()
    assert cfg.auth_email, "Нужно задать SPORTFLOW_TEST_USER_EMAIL"

    resp = api_client.login(cfg.auth_email, "wrong-password")

    assert resp.status_code in {HTTPStatus.UNAUTHORIZED, HTTPStatus.BAD_REQUEST}

