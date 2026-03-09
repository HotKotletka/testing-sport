import os
from typing import Generator

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from sportflow_tests.client import ApiClient
from sportflow_tests.config import get_config


@pytest.fixture(scope="session")
def config():
    return get_config()


@pytest.fixture(scope="session")
def api_client() -> Generator[ApiClient, None, None]:
    client = ApiClient.from_config()
    cfg = get_config()
    if cfg.auth_email and cfg.auth_password:
        client.login(cfg.auth_email, cfg.auth_password)
    yield client


@pytest.fixture(scope="session")
def browser() -> Generator[Browser, None, None]:
    with sync_playwright() as p:
        browser_name = os.getenv("SPORTFLOW_BROWSER", "chromium")
        browser = getattr(p, browser_name).launch(headless=True)
        yield browser
        browser.close()


@pytest.fixture
def page(browser: Browser, config) -> Generator[Page, None, None]:
    context: BrowserContext = browser.new_context(base_url=config.base_url)
    page = context.new_page()
    yield page
    context.close()

