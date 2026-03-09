import pytest
from playwright.sync_api import Page


@pytest.mark.smoke
def test_create_workout_from_ui(page: Page):
    page.goto("/login")
    page.get_by_label("Email").fill("athlete@example.com")
    page.get_by_label("Пароль").fill("password123")
    page.get_by_role("button", name="Войти").click()
    page.wait_for_url("**/athlete")

    page.get_by_role("button", name="Добавить тренировку").click()
    page.get_by_label("Тип тренировки").select_option("cardio")
    page.get_by_label("Продолжительность (мин)").fill("60")
    page.get_by_role("button", name="Сохранить").click()

    assert page.get_by_text("Тренировка успешно создана").is_visible()

