"""Keyword checks + human review; experiments compare retrieval without generating answers."""
import re
from time import perf_counter
from rag.config import MAX_DISTANCE
from rag.database import create_vector_db
from rag.loader import split_documents
from rag.rag_chain import answer_question


def validate_cases(cases):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 30:
        raise ValueError("Use an array of 1..30 evaluation cases.")
    for case in cases:
        if not isinstance(case, dict) or not all(isinstance(case.get(key), str) and case[key].strip()
            for key in ("id", "question", "reference_answer")):
            raise ValueError("Every case needs id, question and reference_answer strings.")
        if type(case.get("answerable")) is not bool:
            raise ValueError("Every case needs answerable: true/false.")
        for key in ("expected_terms", "expected_sources"):
            if not isinstance(case.get(key), list) or not all(isinstance(term, str) and term.strip() for term in case[key]):
                raise ValueError(f"{key} must be an array of non-empty strings.")
        if case["answerable"] and not case["expected_terms"]:
            raise ValueError("Answerable cases need expected_terms.")
    if len({case['id'] for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique.")
    return cases


def evaluate(store, cases, k):
    results = []
    for case in cases:
        try:
            result = answer_question(store, case["question"], k)
            answer = result["answer"].casefold()
            matched = all(re.search(r"(?<!\w)" + re.escape(term.casefold()) + r"(?!\w)", answer)
                          for term in case["expected_terms"])
            passed = (not result["abstained"] and matched) if case["answerable"] else result["abstained"]
            results.append({"case": case, "result": result, "keyword_pass": None if result["error"] else bool(passed),
                            "request_error": None})
        except Exception as exc:
            results.append({"case": case, "request_error": str(exc), "keyword_pass": None})
    return results


def experiment(docs, cases, k, size, overlap):
    start = perf_counter()
    chunks = split_documents(docs, size, overlap)
    store = create_vector_db(chunks)
    build_s = perf_counter() - start
    hits, searches, rows = [], [], []
    for case in cases:
        expected = set(case["expected_sources"])
        if not expected:
            continue
        start = perf_counter()
        matches = store.similarity_search_with_score(case["question"], k=k)
        found = [doc for doc, distance in matches if distance <= MAX_DISTANCE]
        searches.append(perf_counter() - start)
        recall = len(expected & {doc.metadata['source'] for doc in found}) / len(expected)
        hits.append(recall)
        rows.append({"id": case["id"], "source_recall": recall})
    return {"size": size, "overlap": overlap, "k": k, "max_distance": MAX_DISTANCE, "chunks": len(chunks),
            "build_s": build_s, "source_recall": sum(hits) / len(hits) if hits else None,
            "mean_search_s": sum(searches) / len(searches) if searches else None,
            "cases_with_sources": len(hits), "cases": rows}
