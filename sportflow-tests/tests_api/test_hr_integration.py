from http import HTTPStatus

import pytest

from sportflow_tests.client import ApiClient


@pytest.mark.smoke
def test_get_heart_rate_for_workout(api_client: ApiClient):
    workout_id = 1

    resp = api_client.get(f"/workouts/{workout_id}/heart-rate")

    assert resp.status_code in {HTTPStatus.OK, HTTPStatus.NO_CONTENT}

