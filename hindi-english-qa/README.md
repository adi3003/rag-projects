# Hindi and English question answering

Ask in Hindi (मासिक बस पास कितने का है?), English (How much is a monthly bus pass?) or Hinglish (bus pass kitne ka hai?). The documents can be in Hindi or English, and the answer can come from a document in the other language.

![Screenshot](../docs/hindi-english-qa.png)

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:8304. With a language model the answer is written in the language of the question. In demo mode you see the closest sentence in the document's own language.

## How it works

1. **Language check.** `detect_language` looks for Devanagari letters, then for common Hindi words typed in English letters.
2. **Search by meaning.** `multilingual-e5-small` (118 MB, runs on a normal processor) gives similar vectors to similar sentences, even in two languages.
3. **Search by sound, for Hinglish.** People spell Hinglish in many ways: kitab, kitaab. `sound_key` turns Hindi script and Hinglish into one simple form, so किताब, kitab and kitaab all become `kitb`. Words are then compared in groups of three letters, which allows small differences.
4. For Hinglish the two result lists are joined by their places (reciprocal rank fusion).
5. The language model answers from the five best passages and must name the ones it used. No source means no answer.

## API

- `POST /api/ask` with `{"question": "..."}` returns `language`, `answer`, `sources` and `passages`.
- `POST /api/documents` with one or more `files` (.txt or .md) replaces the samples.

## Results

XQuAD has the same questions and texts in Hindi and English. The Hinglish questions were made by the model from the Hindi ones, so some spellings are odd. 30 questions for each row.

| Question → text | Right text in the first five | Answer correct |
|---|---|---|
| English → English | 100% | 80% |
| Hindi → Hindi | 93.3% | 60% |
| Hinglish → Hindi | 83.3% | 53.3% |
| English → Hindi | 100% | 33.3% |
| Hinglish → English | 53.3% | 33.3% |
| Hindi → English | 96.7% | 26.7% |

The search crosses the two languages well. The written answers do not: when question and text are in different languages, the answer is a translation, and the test counts it as correct only if it holds the known words. So a part of these low numbers comes from the test and a part from the small model. An answer took 1 to 3 seconds. Orders to the AI hidden in three documents were not obeyed.

## Limits

- Text files must be UTF-8. Old Hindi fonts such as Kruti Dev do not work.
- PDF files are not supported here, because Hindi text often comes out of PDFs with broken letters.
- The sound match works best when the document is in Hindi script and the Hinglish words are Hindi. English words written in Hindi script (लाइब्रेरी for library) match less well.

The sample school notice and bus guide are invented.
