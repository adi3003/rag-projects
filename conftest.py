"""Shared test setup. Fast tests use a simple stand-in for the embedding model, so nothing is downloaded."""
import os
import re
import zlib

import numpy as np
import pytest

STOP_WORDS = set("a an and are at be by can do does for from has how i in is it my of on or the there to what when which who with".split())


def simple_embed(texts, *_):
    """Count words into 2048 boxes. Texts that share words get a high score. Not a real model."""
    vectors = np.full((len(texts), 2048), 1e-6)
    for row, text in enumerate(texts):
        for word in re.findall(r"[^\s.,?!:;()।\"']+", text.lower()):
            if word not in STOP_WORDS:
                vectors[row, zlib.crc32(word[:5].encode()) % 2048] += 1
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def fake_embed():
    return simple_embed


def pytest_collection_modifyitems(items):
    """Tests marked `model` download a real model, so they run only when asked for."""
    if os.getenv("RUN_MODEL_TESTS") != "1":
        for item in items:
            if item.get_closest_marker("model"):
                item.add_marker(pytest.mark.skip(reason="set RUN_MODEL_TESTS=1 to run"))
