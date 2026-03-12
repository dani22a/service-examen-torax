from pydantic_settings import BaseSettings
from typing import Literal


class Config(BaseSettings):
    PORT: int = 8000
    DEBUG: bool = False
    DOMAIN: str = "http://localhost:8000"
    ENV: Literal["development", "production"] = "development"

    class Config:
        env_file = ".env"
        extra = "ignore"
