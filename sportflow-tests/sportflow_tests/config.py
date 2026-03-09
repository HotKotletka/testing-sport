import os
from dataclasses import dataclass


@dataclass
class Config:
    base_url: str
    api_base_url: str
    auth_email: str | None = None
    auth_password: str | None = None


def get_config() -> Config:
    base_url = os.getenv("SPORTFLOW_BASE_URL", "http://localhost:3000")
    api_base_url = os.getenv("SPORTFLOW_API_BASE_URL", "http://localhost:8000/api/v1")
    auth_email = os.getenv("SPORTFLOW_TEST_USER_EMAIL")
    auth_password = os.getenv("SPORTFLOW_TEST_USER_PASSWORD")

    return Config(
        base_url=base_url,
        api_base_url=api_base_url,
        auth_email=auth_email,
        auth_password=auth_password,
    )

