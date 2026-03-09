from http import HTTPStatus

import pytest

from sportflow_tests.client import ApiClient


@pytest.mark.smoke
def test_create_workout_success(api_client: ApiClient):
    payload = {
        "date": "2030-01-01",
        "time": "18:00",
        "type": "cardio",
        "duration_minutes": 60,
        "intensity": "medium",
    }

    resp = api_client.post("/workouts", json=payload)

    assert resp.status_code == HTTPStatus.CREATED
    data = resp.json()
    assert data["type"] == payload["type"]
    assert data["status"] in {"planned", "scheduled"}


def test_create_workout_in_past_is_rejected(api_client: ApiClient):
    payload = {
        "date": "2000-01-01",
        "time": "10:00",
        "type": "cardio",
        "duration_minutes": 30,
        "intensity": "low",
    }

    resp = api_client.post("/workouts", json=payload)

    assert resp.status_code in {HTTPStatus.BAD_REQUEST, HTTPStatus.UNPROCESSABLE_ENTITY}

