"""Compare four ways to search the same documents: keyword, vector, hybrid, and hybrid with re-ranking."""
import argparse
import json
import math
import re
import threading
import time
import webbrowser
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).parent
MAX_BYTES = 15 * 1024 * 1024
MAX_DOCUMENTS = 2000
MAX_QUESTIONS = 300
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
METHODS = ["keyword", "vector", "hybrid", "reranked"]
SHOW = 5         # results shown for each method, and the k in recall@k
CANDIDATES = 20  # results taken from each search before joining or re-ranking

STOP_WORDS = set("""a an and are as at be by can did do does for from has have how i if in is it its my no not of on or
our so that the their them then there these they this to was we were what when where which who why will with you
your""".split())

DATA = {}   # the loaded documents, questions and search indexes
app = FastAPI(title="Search comparison")


# ---------- 1. Keyword search (BM25) ----------

def words(text: str) -> list[str]:
    return [word for word in re.findall(r"\w+", text.lower()) if word not in STOP_WORDS]


def build_keyword_index(texts: list[str]) -> dict:
    """Count the words once, so each search is only a few additions."""
    counts = [Counter(words(text)) for text in texts]
    lengths = [sum(count.values()) for count in counts]
    found_in = Counter(word for count in counts for word in count)   # in how many documents is each word?
    # A rare word tells us more than a common one, so it gets a higher weight.
    weight = {word: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for word, n in found_in.items()}
    return {"counts": counts, "lengths": lengths, "average": max(sum(lengths) / len(lengths), 1), "weight": weight}


def keyword_scores(index: dict, question: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """BM25: k1 limits the gain from repeating a word, b lowers the score of long documents."""
    scores = np.zeros(len(index["counts"]))
    for word in set(words(question)):
        weight = index["weight"].get(word)
        if weight is None:
            continue
        for i, count in enumerate(index["counts"]):
            times = count.get(word, 0)
            if times:
                length_part = 1 - b + b * index["lengths"][i] / index["average"]
                scores[i] += weight * times * (k1 + 1) / (times + k1 * length_part)
    return scores


# ---------- 2. Vector search ----------

@lru_cache(maxsize=1)
def embed_model():
    from fastembed import TextEmbedding   # imported late so the page opens fast
    try:
        return TextEmbedding(EMBED_MODEL)
    except Exception as error:
        print("Search model error:", repr(error))   # the real reason, for the person who runs the app
        raise HTTPException(503, "The search model could not be loaded. The first run needs internet to download it.")


def embed(texts: list[str]) -> np.ndarray:
    """Turn texts into vectors of length 1, so a dot product gives their similarity."""
    vectors = np.array(list(embed_model().embed(texts, batch_size=16)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# ---------- 3. Join two result lists, then re-rank ----------

def top(scores: np.ndarray, count: int = CANDIDATES) -> list[int]:
    """Positions of the best scores, best first. Documents with a score of 0 are left out."""
    order = np.argsort(-scores, kind="stable")[:count]
    return [int(i) for i in order if scores[i] > 0]


def join_rankings(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: each list gives 1 / (k + place) points.

    It uses places, not scores, because BM25 scores and vector scores are on different scales.
    """
    points = Counter()
    for ranking in rankings:
        for place, item in enumerate(ranking, start=1):
            points[item] += 1 / (k + place)
    return [item for item, _ in points.most_common()]


@lru_cache(maxsize=1)
def rerank_model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    try:
        return TextCrossEncoder(RERANK_MODEL)
    except Exception as error:
        print("Re-ranking model error:", repr(error))
        raise HTTPException(503, "The re-ranking model could not be loaded. The first run needs internet to download it.")


def rerank_scores(question: str, texts: list[str]) -> list[float]:
    """The re-ranker reads the question and one text together. Slower than vectors, but usually more exact."""
    return [float(score) for score in rerank_model().rerank(question, texts, batch_size=8)]


def search_all(question: str) -> dict:
    """Run the four methods. Returns the ranking and the time in milliseconds for each one."""
    clock = time.perf_counter
    t0 = clock()
    by_keyword = top(keyword_scores(DATA["keyword_index"], question))
    t1 = clock()
    by_vector = top(DATA["vectors"] @ embed([question])[0])
    t2 = clock()
    hybrid = join_rankings([by_keyword, by_vector])[:CANDIDATES]
    t3 = clock()
    scores = rerank_scores(question, [DATA["texts"][i] for i in hybrid]) if hybrid else []
    reranked = [hybrid[i] for i in np.argsort(-np.array(scores), kind="stable")]
    t4 = clock()
    # Hybrid needs both searches first, and re-ranking needs hybrid first, so their times add up.
    times = {"keyword": t1 - t0, "vector": t2 - t1, "hybrid": t3 - t0, "reranked": t4 - t0}
    rankings = {"keyword": by_keyword, "vector": by_vector, "hybrid": hybrid, "reranked": reranked}
    return {name: {"ranking": rankings[name], "ms": round(times[name] * 1000, 1)} for name in METHODS}


# ---------- 4. Measure ----------

def recall_at_k(ranking: list, relevant: set, k: int = SHOW) -> float:
    """Which share of the right documents is in the first k results?"""
    return len(set(ranking[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranking: list, relevant: set) -> float:
    """1 if the first right document is at place 1, 1/2 at place 2, and 0 if it is missing."""
    for place, item in enumerate(ranking, start=1):
        if item in relevant:
            return 1 / place
    return 0.0


def evaluate() -> dict:
    """Ask every labelled question with every method and average the results."""
    rows = []
    totals = {name: {"recall": 0.0, "mrr": 0.0, "ms": 0.0} for name in METHODS}
    search_all("warm up")   # loads the models, so loading time is not counted
    for item in DATA["questions"]:
        relevant = {DATA["position"][doc_id] for doc_id in item["relevant"]}
        places = {}
        for name, result in search_all(item["question"]).items():
            rank = reciprocal_rank(result["ranking"], relevant)
            totals[name]["recall"] += recall_at_k(result["ranking"], relevant)
            totals[name]["mrr"] += rank
            totals[name]["ms"] += result["ms"]
            places[name] = round(1 / rank) if rank else None
        rows.append({"question": item["question"], "places": places})
    count = len(rows)
    summary = [{"method": name, "recall": round(total["recall"] / count, 3), "mrr": round(total["mrr"] / count, 3),
                "ms": round(total["ms"] / count, 1)} for name, total in totals.items()]
    return {"questions": count, "documents": len(DATA["documents"]), "k": SHOW, "summary": summary, "rows": rows}


# ---------- 5. Load documents and questions ----------

def check_dataset(data) -> tuple[list[dict], list[dict]]:
    """Check an uploaded file and say clearly what is wrong with it."""
    documents = data.get("documents") if isinstance(data, dict) else None
    questions = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(documents, list) or not isinstance(questions, list) or not documents or not questions:
        raise HTTPException(400, 'The file needs two lists that are not empty: "documents" and "questions".')
    if len(documents) > MAX_DOCUMENTS or len(questions) > MAX_QUESTIONS:
        raise HTTPException(400, f"Limits: {MAX_DOCUMENTS} documents and {MAX_QUESTIONS} questions.")
    for doc in documents:
        if not isinstance(doc, dict) or not all(isinstance(doc.get(key), str) and doc[key] for key in ("id", "text")):
            raise HTTPException(400, 'Every document needs an "id" and a "text", both as text.')
    ids = {doc["id"] for doc in documents}
    if len(ids) < len(documents):
        raise HTTPException(400, "Two documents have the same id.")
    for item in questions:
        good = isinstance(item, dict) and isinstance(item.get("question"), str) and item["question"].strip()
        relevant = item.get("relevant") if good else None
        if not isinstance(relevant, list) or not relevant or not all(isinstance(i, str) and i in ids for i in relevant):
            raise HTTPException(400, 'Every question needs a "question" and a "relevant" list of document ids that exist.')
    return documents, questions


def load_dataset(data, name: str):
    documents, questions = check_dataset(data)
    texts = [f'{doc.get("title", "")}\n{doc["text"]}'.strip() for doc in documents]
    DATA.update(name=name, documents=documents, questions=questions, texts=texts,
                position={doc["id"]: i for i, doc in enumerate(documents)},
                keyword_index=build_keyword_index(texts), vectors=embed(texts))


def load_sample():
    sample = json.loads((HERE / "samples" / "appliance_help.json").read_text(encoding="utf-8"))
    load_dataset(sample, "Appliance help centre (sample)")


def describe() -> dict:
    return {"name": DATA["name"], "documents": len(DATA["documents"]),
            "questions": [item["question"] for item in DATA["questions"]]}


# ---------- 6. Web API ----------

class Question(BaseModel):
    question: str


def read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, refusing empty and very large ones."""
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data


@app.post("/api/search")
def search(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Please type a question.")
    if len(question) > 500:
        raise HTTPException(400, "Please keep the question under 500 characters.")
    if not DATA:
        load_sample()
    # If this is one of the labelled questions, we can mark the right documents.
    relevant = next((item["relevant"] for item in DATA["questions"] if item["question"] == question), [])
    methods = []
    for name, result in search_all(question).items():
        found = [DATA["documents"][i] for i in result["ranking"][:SHOW]]
        methods.append({"method": name, "ms": result["ms"], "results": [
            {"id": doc["id"], "title": doc.get("title", ""), "text": doc["text"][:300], "right": doc["id"] in relevant}
            for doc in found]})
    return {"question": question, "labelled": bool(relevant), "methods": methods}


@app.post("/api/evaluate")
def run_evaluation():
    if not DATA:
        load_sample()
    return evaluate()


@app.get("/api/dataset")
def current_dataset(sample: bool = False):
    """Describe the loaded documents. With ?sample=true, go back to the sample first."""
    if sample or not DATA:
        load_sample()
    return describe()


@app.post("/api/dataset")
def upload_dataset(file: UploadFile = File(...)):
    try:
        data = json.loads(read_upload(file).decode("utf-8-sig"))
    except (ValueError, RecursionError):
        raise HTTPException(400, "This is not a valid JSON file.")
    load_dataset(data, file.filename or "Uploaded file")
    return describe()


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8302)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
