import json
import tempfile
from pathlib import Path
from time import perf_counter
import streamlit as st
from rag.config import DATA_DIR, LLM_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, GEMINI_MODEL, GEMINI_MODELS
from rag.loader import load_documents, split_documents
from rag.database import create_vector_db
from rag.rag_chain import answer_question, answer_base
from rag.evaluation import validate_cases, evaluate, experiment


def show_answer(result):
    if not result["claims"]:
        st.write(result["answer"])
    else:
        combined_text = " ".join(
            claim["text"].strip() for claim in result["claims"] if claim.get("text", "").strip()
        )
        st.write(combined_text or result["answer"])
        with st.expander(f"Citations & sources ({len(result['claims'])})"):
            for claim in result["claims"]:
                meta = claim["metadata"]
                location = f"page {meta['page']}" if "page" in meta else meta.get("timestamp", "text")
                st.markdown(f"**[{claim['source_id']}]** {claim['text']}")
                st.caption(f"{meta['source']} · {location}")
                st.text(claim["quote"])
    st.caption(f"Search {result['retrieval_s']:.2f}s · Generation {result['generation_s']:.2f}s · "
               f"Total {result['total_s']:.2f}s")
    if result["error"]:
        st.warning(f"Invalid model response: {result['error']}")
    with st.expander("Evidence and citation checks"):
        for source in result["sources"]:
            st.write(f"{source['source_id']} — {source['metadata']['source']}")
            st.text(source["text"])
        st.write("Rejected claims:", result["rejected"])


def main():
    st.set_page_config(page_title="RAG Study Assistant", page_icon="📚", layout="wide")
    st.title("RAG Study Assistant")
    st.caption(f"Local documents → retrieval → {LLM_MODEL} → answers with quotations")
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("run", 0)
    with st.sidebar:
        st.subheader("Settings")
        k = st.slider("Retrieved chunks (k)", 1, 4, TOP_K)
        size = st.select_slider("Chunk size (characters)", [200, 400, 600, 800], CHUNK_SIZE)
        overlap = st.slider("Overlap (characters)", 0, 150, CHUNK_OVERLAP, 25)
        st.caption("Size/overlap apply on Build. k applies on the next question.")
        if "settings" in st.session_state:
            st.write("Active index:", st.session_state.settings)
        st.caption("One short answer per question. Models are released after each request.")
    chat, kb, assessment = st.tabs(["Chat", "Knowledge Base", "Evaluation"])
    with kb:
        st.subheader("1. Choose documents and build the index")
        mode = st.radio("Documents", ["Project documents", "My files"], horizontal=True)
        uploads = st.file_uploader("PDF, DOCX, saved HTML, TXT or *.transcript.txt", type=["pdf", "docx", "html", "htm", "txt"],
                                   accept_multiple_files=True)
        st.caption("Transcripts use [00:15] spoken text. Scanned PDFs need OCR before upload.")
        if st.button("Build index", type="primary"):
            try:
                start = perf_counter()
                with st.spinner("Reading documents and creating embeddings…"):
                    if mode == "Project documents":
                        paths = [p for p in DATA_DIR.iterdir() if p.suffix.lower() in {".pdf", ".docx", ".html", ".htm", ".txt"}]
                        docs = load_documents(sorted(paths))
                    else:
                        if not uploads or len(uploads) > 15 or sum(f.size for f in uploads) > 20 * 1024**2:
                            raise ValueError("Choose 1..15 files, up to 20 MB in total.")
                        names = [Path(f.name.replace('\\', '/')).name for f in uploads]
                        if len(set(names)) != len(names) or any(n in {'', '.', '..'} for n in names):
                            raise ValueError("Use unique, valid filenames.")
                        with tempfile.TemporaryDirectory() as folder:
                            for name, file in zip(names, uploads):
                                (Path(folder) / name).write_bytes(file.getvalue())
                            docs = load_documents([Path(folder) / name for name in names])
                    chunks = split_documents(docs, size, overlap)
                    store = create_vector_db(chunks)
                st.session_state.update(store=store, docs=docs, history=[],
                                        settings={"size": size, "overlap": overlap, "chunks": len(chunks)})
                st.session_state.pop("evaluation", None)
                st.session_state.pop("experiments", None)
                st.session_state.pop("comparison", None)
                st.success(f"Ready: {len(chunks)} chunks, {perf_counter() - start:.2f}s.")
            except Exception as error:
                st.error(f"Build failed: {error}. Check Ollama and the two models.")
        if "docs" in st.session_state:
            sources = {d.metadata['source']: d.metadata['type'] for d in st.session_state.docs}
            st.table([{"File": name, "Type": kind} for name, kind in sources.items()])
    with chat:
        st.subheader("2. Ask a question")
        st.caption("Each citation checks a retrieved source and matching quotation. "
                   "Read the quote to check whether it really supports the claim.")
        if "store" not in st.session_state:
            st.info("First open Knowledge Base and click Build index.")
        for result in st.session_state.history:
            with st.chat_message("user"):
                st.write(result["question"])
            with st.chat_message("assistant"):
                show_answer(result)
        question = st.chat_input("Ask about the documents", disabled="store" not in st.session_state,
                                 max_chars=500)
        if question:
            try:
                with st.spinner("Searching and generating one short answer…"):
                    result = answer_question(st.session_state.store, question, k)
                st.session_state.history.append(result)
                st.session_state.pop("comparison", None)
                st.rerun()
            except Exception as error:
                st.error(f"Answer failed: {error}")
        st.caption("Questions are independent. History is shown, but is not sent to the model.")
        st.subheader("Gemini vs RAG")
        st.caption("Compare your RAG answer (with citations) against Gemini.")
        default_idx = GEMINI_MODELS.index(GEMINI_MODEL) if GEMINI_MODEL in GEMINI_MODELS else 0
        selected_gemini_model = st.selectbox("Gemini model", GEMINI_MODELS, index=default_idx)
        auto_fallback = st.checkbox("Auto-switch to next Gemini model on error", value=True)
        if st.button("Compare last question with Gemini", disabled=not st.session_state.history):
            st.session_state.pop("comparison", None)
            try:
                last = st.session_state.history[-1]
                with st.spinner("Asking Gemini…"):
                    base = answer_base(
                        last["question"],
                        model=selected_gemini_model,
                        auto_fallback=auto_fallback,
                    )
                st.session_state.comparison = {
                    "rag": last,
                    "base": base,
                    "index_settings": {**st.session_state.settings, "k": last["k"]},
                }
            except Exception as error:
                st.error(f"Comparison failed: {error}")
        if "comparison" in st.session_state:
            comparison = st.session_state.comparison
            st.write("Comparison question:", comparison["rag"]["question"])
            left, right = st.columns(2)
            with left:
                st.write("Gemini")
                st.text(comparison["base"]["answer"])
                st.caption(f"Total: {comparison['base']['total_s']:.2f}s · {comparison['base']['model']}")
            with right:
                st.write(f"RAG — with documents, k={comparison['rag']['k']}")
                show_answer(comparison["rag"])
            st.download_button("Download comparison JSON", json.dumps(comparison, indent=2, ensure_ascii=False),
                               "base-vs-rag.json", "application/json")
    with assessment:
        st.subheader("3. Evaluate answers and compare chunking")
        st.caption("Keyword checks are only a heuristic. Correctness and unsupported claims "
                   "are reviewed manually below; there is no second AI judge.")
        uploaded = st.file_uploader("Reference cases JSON (optional, for your own documents)", type="json")
        try:
            raw = uploaded.getvalue() if uploaded else (DATA_DIR / "evaluation.json").read_text()
            cases = validate_cases(json.loads(raw))
            choices = {case['id']: case for case in cases}
            selected = st.multiselect("Test questions", list(choices), default=[key for key in ("rag", "embeddings", "unknown-capital") if key in choices] or list(choices)[:3])
            chosen = [choices[key] for key in selected]
        except Exception as error:
            st.error(f"Invalid reference file: {error}")
            chosen = []
        disabled = "store" not in st.session_state or not chosen
        st.caption("Included references apply to the supplied RAG study documents. "
                   "Evaluation runs the selected questions one by one.")
        if st.button("Run selected questions", disabled=disabled):
            with st.spinner("Running selected questions…"):
                st.session_state.evaluation = evaluate(st.session_state.store, chosen, k)
            st.session_state.run += 1
            st.session_state.eval_settings = {**st.session_state.settings, "k": k, "model": LLM_MODEL}
        if "evaluation" in st.session_state:
            results = st.session_state.evaluation
            valid = [r for r in results if r['keyword_pass'] is not None]
            passed = sum(r['keyword_pass'] for r in valid)
            st.write(f"Keyword check: {passed}/{len(valid)} valid cases. Errors: {len(results) - len(valid)}.")
            answers, claims = [], []
            for row in results:
                if row['request_error']:
                    st.error(f"{row['case']['id']}: {row['request_error']}")
                    continue
                result = row['result']
                answers.append({"id": row['case']['id'], "question": row['case']['question'],
                                "reference": row['case']['reference_answer'], "answer": result['answer'],
                                "seconds": round(result['total_s'], 2), "correctness": "Not reviewed"})
                for i, claim in enumerate(result['claims'], 1):
                    claims.append({"id": f"{row['case']['id']}/{i}", "claim": claim['text'],
                                   "quote": claim['quote'], "source": claim['metadata']['source'],
                                   "support": "Not reviewed"})
                with st.expander(row['case']['question']):
                    st.write("Reference:", row['case']['reference_answer'])
                    show_answer(result)
            suffix = str(st.session_state.run)
            st.write("Manual correctness review")
            reviewed_answers = st.data_editor(answers, key="answers_" + suffix,
                disabled=["id", "question", "reference", "answer", "seconds"],
                column_config={"correctness": st.column_config.SelectboxColumn(options=["Not reviewed", "Correct", "Incorrect"])}) if answers else []
            reviewed_claims = []
            if claims:
                st.write("Manual claim support review: does the quote establish the whole claim?")
                reviewed_claims = st.data_editor(claims, key="claims_" + suffix,
                    disabled=["id", "claim", "quote", "source"],
                    column_config={"support": st.column_config.SelectboxColumn(options=["Not reviewed", "Supported", "Unsupported", "Unclear"])})
            marked = [r for r in reviewed_answers if r['correctness'] != 'Not reviewed']
            assessed = [r for r in reviewed_claims if r['support'] != 'Not reviewed']
            correct = sum(r['correctness'] == 'Correct' for r in marked)
            unsupported = sum(r['support'] == 'Unsupported' for r in assessed)
            unclear = sum(r['support'] == 'Unclear' for r in assessed)
            st.write(f"Human correctness: {correct}/{len(marked)} reviewed answers. "
                     f"Unsupported: {unsupported}/{len(assessed)} reviewed claims. Unclear: {unclear}.")
            st.caption("Unreviewed items have no manual score. Abstentions have no claim score.")
            report = {"settings": st.session_state.eval_settings, "results": results,
                      "answer_review": reviewed_answers, "claim_review": reviewed_claims}
            st.download_button("Download evaluation JSON", json.dumps(report, indent=2, ensure_ascii=False),
                               "evaluation.json", "application/json")
        st.divider()
        st.write("Chunking experiment: 400/50 versus 800/100")
        st.caption("Compares expected source retrieval and time. No answer generation: less load.")
        if st.button("Compare chunking", disabled=disabled):
            rows = []
            with st.spinner("Comparing two indexes…"):
                for size_value, overlap_value in [(400, 50), (800, 100)]:
                    try:
                        rows.append(experiment(st.session_state.docs, chosen, k, size_value, overlap_value))
                    except Exception as error:
                        rows.append({"size": size_value, "error": str(error)})
            st.session_state.experiments = rows
        if "experiments" in st.session_state:
            rows = st.session_state.experiments
            st.table([{key: value for key, value in row.items() if key != 'cases'} for row in rows])
            st.download_button("Download experiment JSON", json.dumps(rows, indent=2), "chunking.json", "application/json")


if __name__ == "__main__":
    main()