# Corrective RAG

Plain RAG uses whatever the search returns, even when it is useless. This app checks the search results first. If they are poor, it rewrites the question and searches again, and the page shows every step.

![Screenshot](../docs/corrective-rag.png)

```
question -> search -> check the results -> good: answer
                ^                       -> poor: rewrite the question
                |                                    |
                +------------------------------------+   (at most 3 times, then "no answer")
```

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:8303. Try "My cousin is staying over, where can they leave the car?" with 2 rewrites and then with 0 rewrites (plain RAG).

## How it works

The flow is a small [LangGraph](https://github.com/langchain-ai/langgraph) graph in `build_graph`. Each box is one function that reads the shared `State` and returns what changed:

| Step | With a language model | Demo mode |
|---|---|---|
| `search_step` | The four closest pieces by vector similarity | Same |
| `grade_step` | The model lists the passages that contain the answer | A passage needs two key words from the question |
| `rewrite_step` | The model writes a better search text | Keeps the key words and adds words from a small list |
| `answer_step` | The model answers and names its passages | The closest sentence |

`after_grade` and `after_answer` choose the next step. The limit on rewrites stops the loop from running forever.

## API

- `POST /api/ask` with `{"question": "...", "max_rewrites": 2}` returns `answer`, `sources` and `steps`.
- `POST /api/document` with `file` (.txt or .md) replaces the sample.

## Results

Questions from SQuAD were made messy with typing mistakes and filler words, then asked with and without the correction loop.

| `qwen2.5:7b` | Plain RAG | With correction |
|---|---|---|
| 40 questions with an answer: correct | 55% | **65%** |
| Said "not found" by mistake | 25% | **5%** |
| 20 questions without an answer: refused | **35%** | 20% |
| Seconds for one question (median) | 1.5 | 1.6 |

The loop finds more answers, but it also refuses less: a rewritten question can lead to a text that only looks right. If a wrong answer is worse than no answer, use fewer rewrites. Orders to the AI hidden in three documents were not obeyed.

## Limits

- Checking costs time: every question needs at least two model calls, and each rewrite adds two more.
- The demo mode word list is made for the sample document. With your own file, connect a language model.
- One document is loaded at a time, for everyone who uses the page.

The sample handbook is invented.
