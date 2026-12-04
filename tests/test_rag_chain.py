import json
from types import SimpleNamespace
import pytest
from langchain_core.documents import Document
from rag.config import ABSTENTION, MAX_DISTANCE
from rag.rag_chain import answer_question, verify_claims


def test_verify_claims_accepts_valid_quote_with_normalized_whitespace():
    docs = [Document(page_content="ChromaDB uses   HNSW\nfor approximate search.", metadata={"source": "db.docx"})]
    payload = {
        "claims": [
            {
                "source_id": "S1",
                "quote": "ChromaDB uses HNSW for approximate search.",
                "text": "ChromaDB relies on HNSW indexing.",
            }
        ]
    }
    accepted, rejected = verify_claims(payload, docs)
    assert len(accepted) == 1
    assert len(rejected) == 0
    assert accepted[0]["metadata"]["source"] == "db.docx"


def test_verify_claims_rejects_unretrieved_source_and_mismatched_quote():
    docs = [Document(page_content="Embeddings represent semantic meaning.", metadata={"source": "emb.txt"})]
    payload = {
        "claims": [
            {"source_id": "S2", "quote": "Embeddings represent semantic meaning.", "text": "Fake source."},
            {"source_id": "S1", "quote": "Paris is the capital of France.", "text": "Hallucinated quote."},
        ]
    }
    accepted, rejected = verify_claims(payload, docs)
    assert len(accepted) == 0
    assert len(rejected) == 2
    assert rejected[0]["reason"] == "Source was not retrieved"
    assert rejected[1]["reason"] == "Quotation does not match the source"


def test_verify_claims_deduplicates_identical_claims():
    docs = [Document(page_content="Fact A is true.", metadata={"source": "a.txt"})]
    payload = {
        "claims": [
            {"source_id": "S1", "quote": "Fact A is true.", "text": "Fact A is true."},
            {"source_id": "S1", "quote": "Fact A is true.", "text": "  fact a is true.  "},
        ]
    }
    accepted, rejected = verify_claims(payload, docs)
    assert len(accepted) == 1
    assert len(rejected) == 0


class DummyStore:
    def __init__(self, matches):
        self._matches = matches

    def similarity_search_with_score(self, question, k):
        return self._matches[:k]


class DummyLLM:
    def __init__(self, payload):
        self._payload = payload

    def invoke(self, messages):
        return SimpleNamespace(content=json.dumps(self._payload))


def test_answer_question_abstains_when_all_chunks_exceed_max_distance():
    far_doc = Document(page_content="Irrelevant text", metadata={"source": "other.txt"})
    store = DummyStore([(far_doc, MAX_DISTANCE + 0.5)])
    llm = DummyLLM({"claims": [{"source_id": "S1", "quote": "Irrelevant text", "text": "Should not run."}]})

    res = answer_question(store, "What is the capital of France?", k=2, llm=llm)
    assert res["abstained"] is True
    assert res["answer"] == ABSTENTION
    assert res["sources"] == []


def test_answer_question_returns_verified_answer():
    doc = Document(page_content="Review code is REVIEW-42.", metadata={"source": "workshop.txt"})
    store = DummyStore([(doc, 0.25)])
    llm = DummyLLM(
        {
            "claims": [
                {
                    "source_id": "S1",
                    "quote": "Review code is REVIEW-42.",
                    "text": "The announced review code is REVIEW-42.",
                }
            ]
        }
    )

    res = answer_question(store, "What is the review code?", k=1, llm=llm)
    assert res["abstained"] is False
    assert res["error"] is None
    assert "REVIEW-42" in res["answer"]