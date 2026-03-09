import pytest
from playwright.sync_api import Page


@pytest.mark.smoke
def test_login_success(page: Page, config):
    page.goto("/login")
    page.get_by_label("Email").fill("test@example.com")
    page.get_by_label("Пароль").fill("password123")
    page.get_by_role("button", name="Войти").click()

    page.wait_for_url("**/dashboard")
    assert page.get_by_text("Добро пожаловать").is_visible()

