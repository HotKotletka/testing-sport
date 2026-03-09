import pytest
from playwright.sync_api import Page


@pytest.mark.smoke
def test_register_for_tournament(page: Page):
    page.goto("/login")
    page.get_by_label("Email").fill("athlete@example.com")
    page.get_by_label("Пароль").fill("password123")
    page.get_by_role("button", name="Войти").click()
    page.wait_for_url("**/athlete")

    page.get_by_role("link", name="Турниры").click()
    page.get_by_placeholder("Поиск турниров").fill("Кубок города")
    page.get_by_role("button", name="Найти").click()

    page.get_by_role("link", name="Кубок города").click()
    page.get_by_role("button", name="Зарегистрироваться").click()

    assert page.get_by_text("Вы успешно зарегистрированы").is_visible()

