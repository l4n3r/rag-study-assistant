import json
from pathlib import Path
import pytest
from rag.evaluation import evaluate, validate_cases


def test_real_evaluation_json_is_valid():
    eval_path = Path(__file__).resolve().parent.parent / "Documents" / "evaluation.json"
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    validated = validate_cases(cases)
    assert len(validated) >= 1


def test_validate_cases_rejects_duplicate_ids_or_missing_terms():
    bad_cases = [
        {
            "id": "q1",
            "question": "What is RAG?",
            "reference_answer": "Retrieval-Augmented Generation",
            "answerable": True,
            "expected_terms": [],
            "expected_sources": ["doc.pdf"],
        }
    ]
    with pytest.raises(ValueError, match="expected_terms"):
        validate_cases(bad_cases)


def test_evaluate_word_boundary_matching_and_abstention(monkeypatch):
    def fake_answer_question(store, question, k):
        if "RAG" in question:
            return {"answer": "RAG stands for Retrieval-Augmented Generation.", "abstained": False, "error": None}
        return {"answer": "I don't know based on the provided documents.", "abstained": True, "error": None}

    monkeypatch.setattr("rag.evaluation.answer_question", fake_answer_question)

    cases = [
        {
            "id": "c1",
            "question": "Define RAG",
            "reference_answer": "Retrieval-Augmented Generation",
            "answerable": True,
            "expected_terms": ["retrieval", "generation"],
            "expected_sources": [],
        },
        {
            "id": "c2",
            "question": "Capital of France?",
            "reference_answer": "Abstain",
            "answerable": False,
            "expected_terms": [],
            "expected_sources": [],
        },
    ]

    results = evaluate(store=None, cases=cases, k=3)
    assert results[0]["keyword_pass"] is True
    assert results[1]["keyword_pass"] is True