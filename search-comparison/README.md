# Search comparison

Good RAG needs good search. This app runs one question through four search methods, shows the results side by side, and measures all four on questions with known answers.

![Screenshot](../docs/search-comparison.png)

| Method | How it finds text | Good at |
|---|---|---|
| Keyword (BM25) | Counts matching words; rare words count more | Codes, names, exact terms |
| Vector | Compares meaning with `bge-small-en-v1.5` | Questions in other words |
| Hybrid | Joins both result lists by their places (reciprocal rank fusion) | A bit of both |
| Hybrid + re-rank | A second model (`ms-marco-MiniLM-L-6-v2`) reads the question with each of the best 20 results | Putting the best result first |

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:8302. Pick a question from the list to see where the right document lands, or press **Measure all four**.

## How it works

- BM25 is written out in `keyword_scores`, about 15 lines, so you can see what it does.
- `join_rankings` gives each result `1 / (60 + place)` points from each list. It uses places because the two kinds of scores cannot be compared.
- **Recall@5** is the share of right documents in the first five results.
- **MRR** is 1 when the right document is always first, 0.5 when it is always second, and so on.

## Use your own data

Upload a JSON file with up to 2,000 documents and 300 questions:

```json
{
  "documents": [{"id": "a", "title": "Fees", "text": "The fee is 50 rupees."}],
  "questions": [{"question": "What does it cost?", "relevant": ["a"]}]
}
```

## API

- `POST /api/search` with `{"question": "..."}`
- `POST /api/evaluate` measures all methods on the loaded questions
- `POST /api/dataset` with `file` loads your own JSON

## Results

"In the first five" says how often the right text was among the first five results. MRR is 1.0 if the right text is always in first place.

| Method | Sample, 24 questions: in the first five / MRR | SQuAD, 100 questions: in the first five / MRR | Milliseconds on SQuAD |
|---|---|---|---|
| Keyword (BM25) | 79.2% / 0.637 | 95% / 0.896 | 2.5 |
| Vector | 100% / 0.917 | 94% / 0.790 | 16 |
| Hybrid | 95.8% / 0.882 | 95% / 0.882 | 19 |
| Hybrid, re-ranked | 100% / 0.873 | 97% / 0.924 | 998 |

What this shows: keyword search is strong when the question uses the words of the text, as in SQuAD. The sample asks in other words, and there vector search wins. The re-ranker is the best on the large set, but it needs about a second on a processor. There is no winner for all data, so measure on your own.

## Limits

- The sample has 30 short documents and 24 questions. It shows the differences, but it is too small to pick a winner. Use the larger test or your own data for that.
- English only. The time shown for each method depends on your computer.

The sample help pages and the brand are invented.
