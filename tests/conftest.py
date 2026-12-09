import pytest

from imagegen_agent.agent import ImageAgent
from imagegen_agent.config import Settings
from imagegen_agent.image_providers import FakeProvider
from imagegen_agent.llm import FakeJsonLLM
from imagegen_agent.store import LocalStore


@pytest.fixture
def settings(tmp_path):
    return Settings(llm_backend="fake", image_provider="fake", bucket="", local_dir=str(tmp_path), max_rounds=3)


@pytest.fixture
def agent(settings):
    return ImageAgent(llm=FakeJsonLLM(), images=FakeProvider(), store=LocalStore(settings.local_dir), settings=settings)
