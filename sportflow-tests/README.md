## SportFlow Tests

Этот проект демонстрирует навыки QA Engineer в части автоматизации тестирования
на Python для спортивной платформы **SportFlow**:
- API-тесты (авторизация, тренировки, интеграции с сервисом ЧСС и B2B‑системами);
- UI-тесты (smoke-сценарии ключевых пользовательских потоков);
- конфигурация запуска и структура автотестов;
- примеры работы с моками внешних интеграций.

### Стек

- Python 3.10+
- pytest
- requests
- playwright (для UI-тестов) или другой браузерный движок

### Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Запуск тестов

- Все API-тесты:

```bash
pytest tests_api
```

- Только smoke UI-тесты (потребуется запущенное веб‑приложение и установленный Playwright):

```bash
pytest tests_ui -m smoke
```

Базовый URL приложения и другие параметры конфигурации настраиваются
через переменные окружения, см. `sportflow_tests/config.py`.

