# RAG quality tester

Change one setting in a RAG system and some answers get better while others get worse. This tool asks a list of questions with known answers, scores every reply, and says pass or fail.

![Screenshot](../docs/rag-quality-tester.png)

| Check | Meaning |
|---|---|
| Retrieval hit rate | Did the search bring back a passage that holds the expected answer? |
| Correct answers | Does the reply hold every key word and number of the expected answer? |
| Unsupported sentences | Which share of the sentences is not backed by the passages? A number that is not in the passages always counts as unsupported. |
| Average seconds | Time for one question |

Hit rate and correct answers together show **where** a problem is. Low hit rate: fix the search. High hit rate but few correct answers: fix the prompt or the model.

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:8305. Press **Use the sample files**, then **Run the test**.

The questions file is a CSV. Leave `expected_answer` empty when the document has no answer and the right reply is "not found":

```
question,expected_answer
How long is the warranty?,24 months
Can I make tea with this machine?,
```

## Use it in CI

```
python main.py --check --docs my_document.txt --questions my_questions.csv --min-correct 0.8 --report report.json
```

The exit code is 0 for pass, 1 for fail and 2 when the test could not run, so a build stops by itself when quality drops. Other options: `--chunk-words`, `--top-k`, `--min-hit-rate`, `--max-unsupported`, `--max-seconds`.

## Test your own RAG system

The tested setup is in part 1 of `main.py`. Replace `write_answer` (and the search lines in `run_test`) with a call to your system, and the scores stay the same.

## Why simple rules and not a second AI as judge?

Rules give the same score every time, cost nothing and can be explained. The price: they are strict. "Two years" is marked wrong when the expected answer is "24 months". Write short expected answers with the words you need.

## Results

| Test on Kaggle with `qwen2.5:7b` | Result |
|---|---|
| 60 SQuAD questions: right text found | 95% |
| Answers correct | 80% |
| Sentences without support in the text | 4.3% |
| Seconds for one question | 0.6 on average, 2.0 at most |
| Ten questions with wrong expected answers on purpose | 0% correct, and the run fails as it should |
| Command line | exit code 0 when the limits are met, 1 when they are not |

## Limits

- "Supported" means the words and numbers are in the passages. A sentence that mixes true words into a false claim can still pass.
- English key words only. At most 100 questions in one run.

The sample coffee machine is invented.
