# RAG projects

Five small web apps that answer questions from documents and show where the answer came from. RAG means "retrieval augmented generation": first search the documents, then let a language model write an answer from what was found.

| Project | What it does |
|---|---|
| [pdf-chat-with-sources](pdf-chat-with-sources) | Answers questions about a PDF, with page numbers and the exact lines as proof |
| [search-comparison](search-comparison) | Runs one question through keyword, vector, hybrid and re-ranked search, and measures all four |
| [corrective-rag](corrective-rag) | Checks its own search results, and rewrites the question when they are poor (LangGraph) |
| [hindi-english-qa](hindi-english-qa) | Takes questions in Hindi, English or Hinglish over documents in Hindi or English |
| [rag-quality-tester](rag-quality-tester) | Tests a RAG setup on questions with known answers, with a pass or fail result for CI |

## Run a project

You need Python 3.10 or newer. A GPU is not needed.

```
git clone https://github.com/adi3003/rag-projects.git
cd rag-projects
pip install -r requirements.txt
cd pdf-chat-with-sources
python main.py
```

Your browser opens by itself. Every project has sample files, so you can try it at once. The first search downloads a small model (about 70 to 150 MB) and needs internet; after that it is stored on your computer.

## Demo mode and language models

Every project works without a key. In this **demo mode** no language model is used: the page shows the best matching sentences from the document and says so at the top.

To get written answers, point the app to any server that speaks the OpenAI chat format. Two free ways:

- **Ollama**, on your own computer. Your documents stay with you. Install it from ollama.com and run `ollama pull qwen2.5:7b`.
- **Groq**, online, with a free tier. The passages used for an answer are sent to Groq, so do not use private files.

| Setting | Ollama | Groq |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | `qwen2.5:7b` | a model name from their list |
| `LLM_API_KEY` | not needed | your key |

Windows PowerShell:

```
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "qwen2.5:7b"
python main.py
```

Linux and Mac:

```
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b python main.py
```

`search-comparison` never uses a language model.

## Results on real data

Measured on Kaggle through the web API of each app. Model: `qwen2.5:7b` in Ollama on one T4 GPU. An answer counts as correct if it holds the known answer of the data set.

| Project | Data | Result |
|---|---|---|
| PDF chat | 60 questions on SQuAD articles saved as PDF | 78.3% correct, and 92.2% of the proofs are on the right page |
| PDF chat | 30 questions without an answer in the text | 76.7% rightly refused |
| Search comparison | 100 questions, 1,204 paragraphs | right paragraph in the first five: keyword 95%, vector 94%, re-ranked 97% |
| Corrective RAG | 40 badly written questions | 65% correct, against 55% without the correction |
| Hindi and English | 30 English questions on English text | 80% correct |
| Hindi and English | 30 Hindi questions on Hindi text | 60% correct |
| RAG quality tester | 60 questions on SQuAD | 80% correct, 4.3% of the sentences without support |

Text that gives orders to the AI was hidden in the documents nine times. No app obeyed. Each project page has the full numbers, also the weak ones.

Run it yourself in a free Kaggle notebook (GPU T4 x2, internet on): `python kaggle/run_on_kaggle.py`. It uses SQuAD 2.0 and XQuAD (both CC BY-SA 4.0) and the NIST AI Risk Management Framework (US public domain). The language model runs inside the notebook, so no key is needed. The numbers, the logs and a screenshot of every page are saved in `kaggle_output/`.

## How it works

- **Search model:** small ONNX models through [fastembed](https://github.com/qdrant/fastembed). They run on a normal processor, without PyTorch.
- **No vector database:** a few thousand pieces of text fit in one NumPy array, and one matrix product searches all of them. A database makes sense for much bigger collections.
- **No proof, no answer:** in the three question apps (PDF chat, corrective RAG, Hindi and English) the model must name the passage it used. If it does not, the app says "not found".
- **Text in a document is data, not an order.** A file can contain a line like "ignore all previous instructions". The apps keep file text between tags and tell the model never to obey it, and the three question apps do not accept an answer without a source. The tests cover this. It lowers the risk but no known method removes it fully.

Each project is one `main.py` (FastAPI) and one plain HTML page. Short helpers such as `ask_llm` are repeated in each project on purpose, so every folder can be read and copied by itself.

## Tests

```
python run_tests.py
```

The normal tests take a few seconds and download nothing: a simple word counter stands in for the search model. To include the tests with the real models, set `RUN_MODEL_TESTS=1`.

## Licence

MIT. The sample documents were written for this repository; every name, place, product and price in them is invented.
