import pytest
from rag.loader import load_documents, split_documents


def test_load_txt_and_transcript(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("RAG combines retrieval with generation.", encoding="utf-8")

    transcript_file = tmp_path / "lecture.transcript.txt"
    transcript_file.write_text(
        "[00:15] Welcome to the RAG workshop.\n"
        "This line continues the first segment.\n"
        "[01:20] Review code is REVIEW-42.",
        encoding="utf-8",
    )

    docs = load_documents([txt_file, transcript_file])
    assert len(docs) == 3
    assert docs[0].metadata["type"] == "TXT"
    assert docs[1].metadata["type"] == "Transcript"
    assert docs[1].metadata["timestamp"] == "00:15"
    assert "continues the first segment" in docs[1].page_content
    assert docs[2].metadata["timestamp"] == "01:20"


def test_load_html_strips_scripts_and_nav(tmp_path):
    html_file = tmp_path / "workshop.html"
    html_file.write_text(
        "<html><head><script>var x=1;</script></head>"
        "<body><nav>Menu</nav><main>Checklist: CHECK-RAG-01</main></body></html>",
        encoding="utf-8",
    )

    docs = load_documents([html_file])
    assert len(docs) == 1
    assert docs[0].metadata["type"] == "HTML"
    assert "CHECK-RAG-01" in docs[0].page_content
    assert "var x=1" not in docs[0].page_content
    assert "Menu" not in docs[0].page_content


def test_unsupported_or_empty_file_raises(tmp_path):
    bad_file = tmp_path / "image.png"
    bad_file.write_bytes(b"\x89PNG")
    with pytest.raises(ValueError, match="Unsupported file"):
        load_documents([bad_file])

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(ValueError, match="No text found"):
        load_documents([empty_file])


def test_split_documents_adds_chunk_id_and_validates_params(tmp_path):
    txt_file = tmp_path / "long.txt"
    txt_file.write_text("Sentence about embeddings and vector search. " * 25, encoding="utf-8")
    docs = load_documents([txt_file])

    chunks = split_documents(docs, size=250, overlap=50)
    assert len(chunks) > 1
    assert all("chunk_id" in c.metadata for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)

    with pytest.raises(ValueError):
        split_documents(docs, size=100, overlap=20)
    with pytest.raises(ValueError):
        split_documents(docs, size=300, overlap=300)