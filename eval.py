"""
eval.py
-------
Benchmarks the RAG pipeline (rag_core.py) against a hand-written test set,
comparing two retrieval modes: "baseline" (plain FAISS) vs "reranked"
(FAISS + cross-encoder reranker). Scores are computed with RAGAS.

Usage:
    export GOOGLE_API_KEY=your_key_here
    python eval.py --pdf path/to/document.pdf --testset testset_template.csv

Output:
    - Prints a comparison table (baseline vs reranked) to the terminal
    - Saves per-question scores to eval_results.csv
    - Saves the summary comparison to eval_summary.csv

What each metric means:
    faithfulness       - does the answer stick to what's actually in the
                          retrieved chunks (no hallucination)?
    answer_relevancy   - does the answer actually address the question asked?
    context_precision  - of the chunks retrieved, how many were actually
                          relevant / needed to answer the question?

Requires: pip install ragas datasets
(rag_core.py's reranked mode also needs: pip install sentence-transformers)
"""

import argparse
import os

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

from rag_core import build_vectorstore, answer_question, retrieve


def run_pipeline_for_mode(vectorstore, testset: pd.DataFrame, k: int, mode: str):
    """Run every question in the test set through one retrieval mode."""
    questions, answers, contexts, ground_truths = [], [], [], []

    for _, row in testset.iterrows():
        question = row["question"]
        ground_truth = row["ground_truth"]

        answer, docs = answer_question(vectorstore, question, k=k, mode=mode)

        questions.append(question)
        answers.append(answer)
        contexts.append([doc.page_content for doc in docs])
        ground_truths.append(ground_truth)

    return Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline with RAGAS.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF to index and test against.")
    parser.add_argument("--testset", default="testset_template.csv", help="CSV with question,ground_truth columns.")
    parser.add_argument("--k", type=int, default=4, help="Chunks retrieved per question.")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--modes", nargs="+", default=["baseline", "reranked"],
                         help="Retrieval modes to compare (default: both).")
    args = parser.parse_args()

    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("Set GOOGLE_API_KEY before running (export GOOGLE_API_KEY=...).")

    testset = pd.read_csv(args.testset)
    if testset.empty:
        raise SystemExit(f"{args.testset} has no rows — fill in real questions first.")

    print(f"Indexing {args.pdf} ...")
    vectorstore, num_chunks = build_vectorstore(args.pdf, args.chunk_size, args.chunk_overlap)
    print(f"Indexed into {num_chunks} chunks.\n")

    metrics = [faithfulness, answer_relevancy, context_precision]
    all_results = {}
    summary_rows = []

    for mode in args.modes:
        print(f"Running test set through retrieval mode: {mode} ...")
        dataset = run_pipeline_for_mode(vectorstore, testset, args.k, mode)

        print(f"Scoring {mode} with RAGAS ...")
        result = evaluate(dataset, metrics=metrics)
        df = result.to_pandas()
        df.insert(0, "mode", mode)
        all_results[mode] = df

        summary_rows.append({
            "mode": mode,
            "faithfulness": df["faithfulness"].mean(),
            "answer_relevancy": df["answer_relevancy"].mean(),
            "context_precision": df["context_precision"].mean(),
        })
        print()

    combined = pd.concat(all_results.values(), ignore_index=True)
    combined.to_csv("eval_results.csv", index=False)

    summary = pd.DataFrame(summary_rows).set_index("mode").round(3)
    summary.to_csv("eval_summary.csv")

    print("=" * 60)
    print("COMPARISON SUMMARY (mean scores across test set)")
    print("=" * 60)
    print(summary.to_string())
    print("\nSaved per-question scores -> eval_results.csv")
    print("Saved summary table       -> eval_summary.csv")


if __name__ == "__main__":
    main()
