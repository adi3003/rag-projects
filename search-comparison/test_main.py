import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import main

SAMPLE = json.loads((Path(__file__).parent / "samples" / "appliance_help.json").read_text(encoding="utf-8"))
client = TestClient(main.app)


@pytest.fixture(autouse=True)
def light_setup(request, monkeypatch, fake_embed):
    main.DATA.clear()
    if not request.node.get_closest_marker("model"):
        monkeypatch.setattr(main, "embed", fake_embed)
        monkeypatch.setattr(main, "rerank_scores", lambda question, texts: list(fake_embed(texts) @ fake_embed([question])[0]))


def upload(data, name="data.json"):
    raw = data if isinstance(data, bytes) else json.dumps(data).encode()
    return client.post("/api/dataset", files={"file": (name, raw, "application/json")})


def test_home_and_health():
    assert "Search comparison" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"


def test_keyword_search_prefers_rare_words():
    index = main.build_keyword_index(["error E04 pump", "error E07 door", "error E21 water"])
    scores = main.keyword_scores(index, "error E07")
    assert scores.argmax() == 1 and scores[0] > 0
    assert main.keyword_scores(index, "banana").sum() == 0


def test_keyword_score_matches_a_hand_calculation():
    index = main.build_keyword_index(["red apple", "green pear"])
    # One of two documents has the word: weight = ln(1 + 1.5 / 1.5) = ln 2. Length is average, so tf part = 2.5 / 2.5 = 1.
    assert main.keyword_scores(index, "apple") == pytest.approx([np.log(2), 0])


def test_join_rankings_rewards_agreement():
    assert main.join_rankings([[1, 2, 3], [2, 4, 1]])[0] == 2          # places 2 and 1 beat places 1 and 3
    assert set(main.join_rankings([[1], [2]])) == {1, 2}
    assert main.join_rankings([[], []]) == []


def test_measures():
    assert main.recall_at_k([5, 6, 7], {6, 9}, k=3) == 0.5
    assert main.recall_at_k([5, 6, 7], {7}, k=2) == 0
    assert main.reciprocal_rank([5, 6, 7], {7}) == pytest.approx(1 / 3)
    assert main.reciprocal_rank([5, 6, 7], {1}) == 0


def test_search_returns_four_methods_and_marks_the_right_document():
    result = client.post("/api/search", json={"question": "What does E04 mean?"}).json()
    assert [method["method"] for method in result["methods"]] == main.METHODS and result["labelled"]
    for method in result["methods"]:
        assert method["results"][0]["id"] == "d01" and method["results"][0]["right"]


def test_evaluation_on_a_set_with_a_known_score():
    data = {"documents": [{"id": "a", "text": "cats like milk"}, {"id": "b", "text": "dogs like bones"}],
            "questions": [{"question": "cats", "relevant": ["a"]}, {"question": "dogs", "relevant": ["a"]}]}
    assert upload(data).json()["documents"] == 2
    keyword = client.post("/api/evaluate").json()["summary"][0]
    assert keyword["method"] == "keyword" and keyword["recall"] == 0.5 and keyword["mrr"] == 0.5


def test_sample_evaluation_covers_every_question():
    report = client.post("/api/evaluate").json()
    assert report["questions"] == len(SAMPLE["questions"]) and report["documents"] == len(SAMPLE["documents"])
    assert all(0 < row["recall"] <= 1 and 0 < row["mrr"] <= 1 for row in report["summary"])


@pytest.mark.parametrize("data", [
    b"", b"not json", b"[]", {"documents": []}, {"documents": [{"id": "a"}], "questions": [{}]},
    {"documents": [{"id": "a", "text": "x"}], "questions": [{"question": "q", "relevant": ["missing"]}]},
    {"documents": [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}], "questions": [{"question": "q", "relevant": ["a"]}]},
])
def test_bad_files_are_refused(data):
    reply = upload(data)
    assert reply.status_code == 400 and isinstance(reply.json()["detail"], str)


def test_too_large_file_is_refused(monkeypatch):
    monkeypatch.setattr(main, "MAX_BYTES", 10)
    assert upload(SAMPLE).status_code == 413


def test_bad_questions_are_refused():
    assert client.post("/api/search", json={"question": " "}).status_code == 400
    assert client.post("/api/search", json={"question": "x" * 501}).status_code == 400


@pytest.mark.model
def test_meaning_search_beats_keyword_search():
    """Checked over all sample questions, because the exact order for one question depends on the model."""
    report = {row["method"]: row for row in client.post("/api/evaluate").json()["summary"]}
    assert report["vector"]["recall"] > report["keyword"]["recall"]
    assert report["hybrid"]["recall"] >= report["keyword"]["recall"]
