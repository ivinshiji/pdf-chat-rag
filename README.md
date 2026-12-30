# PDF Chat Assistant — with RAG Evaluation

Your original PDF Chat Assistant (Streamlit + LangChain + FAISS + Gemini),
now with a second retrieval mode and a proper evaluation harness on top,
using [RAGAS](https://github.com/explodinggate/ragas) to score retrieval
and answer quality.

## Files

| File                   | What it is                                                              |
|------------------------|--------------------------------------------------------------------------|
| `rag_core.py`          | The actual RAG pipeline (chunking, embeddings, retrieval, answering). Shared by the app and the eval script so you're always evaluating exactly what the app runs. |
| `app.py`               | Your original Streamlit chat UI, now with a "retrieval mode" dropdown.  |
| `eval.py`              | Runs a test set through both retrieval modes and scores them with RAGAS.|
| `testset_template.csv` | Template for your hand-written question / correct-answer pairs.        |
| `requirements.txt`     | Original dependencies + eval dependencies.                             |

## What changed from your original app.py

- Retrieval logic moved into `rag_core.py` with two modes:
  - **`baseline`** — plain FAISS vector similarity search (what you had before)
  - **`reranked`** — FAISS pulls a wider pool of candidates, then a
    cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-scores each
    (question, chunk) pair and keeps the best `k`. This is usually more
    accurate because the cross-encoder reads the question and chunk
    *together*, instead of just comparing embedding vectors.
- `app.py` behaves identically to before, plus a dropdown to switch modes.

## Setup

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=your_key_here   # https://aistudio.google.com/app/apikey
```

## Step 1 — Build your test set

Open `testset_template.csv` and replace the example rows with real
questions about a PDF you care about, and **write the correct answer
yourself** (don't let the model write its own answer key — that defeats
the point). Aim for 15-30 questions covering different parts of the
document.

```csv
question,ground_truth
"What is the refund policy?","Refunds are given within 30 days of purchase with a receipt."
...
```

## Step 2 — Run the evaluation

```bash
python eval.py --pdf your_document.pdf --testset testset_template.csv
```

This runs every question through **both** retrieval modes, scores each
with RAGAS, and prints something like:

```
COMPARISON SUMMARY (mean scores across test set)
                    faithfulness  answer_relevancy  context_precision
mode
baseline                   0.812             0.795              0.701
reranked                   0.874             0.831              0.842
```

Two files are also saved:
- `eval_results.csv` — every question's individual scores, per mode
- `eval_summary.csv` — the averaged comparison table above

## Step 3 — Try the app itself

```bash
streamlit run app.py
```

Use the "Retrieval mode" dropdown to feel the difference between
baseline and reranked answers on the same PDF.

## Step 4 — Write it up

Once you have real numbers, this is what goes on your resume/GitHub:

> Built and evaluated a RAG pipeline (LangChain, FAISS, Gemini) using
> RAGAS; improved context precision from X% to Y% (+Z pts) by adding a
> cross-encoder reranking stage.

Fill in your actual X/Y/Z from `eval_summary.csv`. A number beats an
adjective every time in front of a recruiter.

## Notes

- RAGAS calls an LLM as a judge internally, so scoring costs a few extra
  API calls per question — fine on Gemini's free tier for a 20-30
  question test set.
- If `sentence-transformers` fails to download the reranker model, run
  `python eval.py --modes baseline` first to confirm the baseline path
  works, then add reranked once the model's cached.
