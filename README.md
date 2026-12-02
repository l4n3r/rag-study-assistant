# RAG Study Assistant — simple version

A small local RAG app using **Streamlit, LangChain, Chroma and Ollama**.
This version uses the same RAG study documents and reference questions as the merged project.

## Run on this Mac

Open Ollama, then double-click **Start RAG.command**, or run:

```bash
cd "path to project"
/opt/homebrew/bin/python3.12 -m streamlit run app.py --server.port 8501
```

Open http://localhost:8501. Stop with Ctrl+C. The merged project can run separately on port 8502.
Python 3.12, packages and both models are already installed on this Mac.
The launcher is optional: it only changes into this folder and runs Streamlit.

## Installation elsewhere

Install Python 3.12 and [Ollama](https://ollama.com/download), then open a terminal in this folder.

Mac / Homebrew Python:

```bash
python3.12 -m pip install --user --break-system-packages -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
python3.12 -m streamlit run app.py --server.port 8501
```

Windows PowerShell:

```powershell
py -3.12 -m pip install --user -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
py -3.12 -m streamlit run app.py --server.port 8501
```

Downloads need internet. Inference uses local Ollama; keep it running.
The `.command` launcher only supports a Mac with Homebrew at `/opt/homebrew`.

## Structure

```text
app.py              Three-tab Streamlit interface
rag/config.py       Model names, default parameters and paths
rag/loader.py       Read files, preserve source metadata, split into chunks
rag/database.py     Embed chunks and create/reuse Chroma indexes
rag/rag_chain.py    RAG answers, citation checks and Base LLM answers
rag/evaluation.py   Reference checks and retrieval experiments
rag/__init__.py     Marks rag as a Python package
Documents/          The same five source files and evaluation.json as the merged project
storage/chroma/     Generated vector database, created when you build the index
requirements.txt    One list of direct dependencies
Start RAG.command   Optional Mac launcher
```

## Documents and demo

The previous fictional attendance/library examples have been replaced with the RAG corpus:
PDF fundamentals, TXT embeddings/search, DOCX vector databases, a local HTML workshop article,
and a prepared transcript example. The HTML and transcript are teaching fixtures, not a downloaded
web article or an automatically transcribed video. Both projects have independent copies of the
same files so either project can be moved and launched independently.

1. **Knowledge Base → Project documents → Build index**.
2. In **Chat**, ask the questions below one at a time and expand the cited quotations.

| Question | Expected content |
|---|---|
| What is Retrieval-Augmented Generation? | Retrieval of external knowledge plus answer generation |
| What are embeddings? | Numerical vectors representing meaning |
| Which index structure is used by ChromaDB? | HNSW, DOCX source |
| Should documents and questions use the same embedding model? | Yes, the same model |
| What is the evaluation checklist called in the RAG Workshop HTML article? | CHECK-RAG-01 |
| What review code is announced in the RAG workshop transcript? | REVIEW-42 |
| What is the capital of France? | Abstain: not in the documents |
| Who won the 2018 FIFA World Cup? | Abstain: not in the documents |

These are expectations for testing, not guaranteed outputs. Inspect failures honestly.
The evaluation JSON is identical in both projects; Base-specific reference fields are unused here.

## Base LLM vs RAG comparison

After asking a question in Chat, click **Compare last question with Base LLM**. The saved RAG
answer is shown beside a new response from the same llama3.2:3b model without documents.
Both responses include timing; RAG also includes sources and quotation checks. Download
**comparison JSON** to save the question, answers, timings and RAG index settings.
Changing a slider or downloading a report does not call either model again. A new question
or a successful index build clears the old comparison. A failed Base call leaves the RAG answer
available and shows an error. Comparison is opt-in: it makes one extra generation call.

Try `What is the capital of France?`: the desired RAG response is abstention, while Base LLM
may answer Paris from general knowledge. Paris is factually correct but is not established by
these documents. Review factual correctness and document support separately. The Evaluation
tab still evaluates **RAG only**; the simple side-by-side comparison is in Chat.

Both modes use the same model, temperature 0, 2048 context tokens, 256 output tokens,
two CPU threads and keep_alive=0. RAG returns structured claims/quotes; Base returns short
plain text. Their prompts and output lengths differ, so timings are illustrative rather than
a controlled benchmark of retrieval overhead. The RAG response is reused from its original run.

## Pipeline and controls

Files → text → overlapping chunks → nomic embeddings → Chroma.
Question → embedding → k nearest chunks → evidence prompt → llama3.2:3b → checked quotations.

Defaults: size **600 characters**, overlap **100**, k **3**. k can be changed from 1 to 4.
Chunk settings apply when you click Build; k applies on the next question. Experiments compare
400/50 and 800/100 with the selected questions. Their metric is expected-source recall, not
answer quality. They run retrieval only and leave the active chat index unchanged.
Chat history is displayed but not sent to the model; ask self-contained questions.

## Evaluation and limitations

Evaluation runs selected questions sequentially, checks expected terms/abstention, and shows
references for human review. Keyword checks use case-insensitive word boundaries: they can
reject correct paraphrases/plurals or accept incorrect statements containing the expected words.
They are not factual accuracy. Mark answer correctness and claim support manually, then download
JSON with settings, results, timings and review labels. Unreviewed items have no manual score;
abstentions have no claim support score. Request/schema errors are reported separately and
excluded from keyword denominators. Source recall measures expected filenames, not passages.

Source IDs must belong to the retrieved evidence, and each non-empty quotation must occur in
its chunk with whitespace normalized. File/page/timestamp metadata comes from the loader.
Quote existence does not prove that the claim follows from it. Sources can be wrong; small
models can misread evidence or answer unrelated questions. Rejected citations are visible.
Invalid model JSON is shown as an error instead of an unverified generated answer.

Chroma uses its default **squared Euclidean (L2) distance** here: smaller means closer.
After top-k search, chunks with distance above **1.0** (`MAX_DISTANCE` in `rag/config.py`) are
discarded. If none remain, the app abstains without calling the generator. The cutoff was
checked on the supplied development questions; it is not a probability or a guarantee of
relevance. Other corpora/embedding models may require a different cutoff. Close but irrelevant
passages can still pass it. The merged project uses a cosine threshold and a two-mode Evaluation
tab; this project keeps Evaluation focused on RAG and comparison in Chat.

PDF and DOCX text, saved HTML, UTF-8 TXT and timestamped transcripts are supported. DOCX has
no reliable page numbers here. Transcript names end in `.transcript.txt`, with `[00:15]` cues.
Scanned PDFs need external OCR; raw audio/video transcription is not implemented.
Uploads: at most 15 files / 20 MB total. Long or token-dense input can exceed the small context.

## Storage and performance

`storage/chroma` holds generated Chroma data: chunks, embeddings, source metadata and search
indexes. It is not another set of source documents. You can clear it after stopping the app;
Build will regenerate it. Collections are separated by corpus/chunk fingerprints, so unchanged
vectors are reused and new source files do not mix with old document collections. Old collections
can accumulate. If embedding weights behind the same model tag change, clear and rebuild.

The same lightweight **llama3.2:3b** and **nomic-embed-text** models are used in both projects.
Context is 2048 tokens, output is limited to 256 tokens, CPU threads to two. `keep_alive=0`
releases models after calls. This reduces resident memory but adds model-loading latency.
Inference can still warm the laptop. Different k/chunk settings affect runtime; use identical
settings in both apps for a timing comparison. A smaller source file count is not a speed metric.

Search timing includes question embedding; generation includes the model call; total additionally
includes validation. Index building is separate. Repeat runs before claiming performance gains.

If an old interface appears, stop the old server with Ctrl+C and restart it. Do not use a generic
editor Run button: this app starts with `python -m streamlit run app.py`.

## Final local verification

Ten functional tests passed: common documents, five input formats, chunk settings, source/quote
checks, Base prompt isolation, matching runtime limits, Chroma reuse, all UI flows and failure
handling. Model outputs were mocked for those logic/UI tests; Chroma itself was exercised.
A separate real-model run completed eight RAG questions, two Base comparisons and both chunking
configurations without request/schema errors. The keyword/abstention check scored **7/8**; the
RAG-definition response did not contain the literal expected words and needs human assessment.
Both out-of-corpus questions abstained. This is one small development run, not a general accuracy
guarantee. Ollama reported no models resident after the run. Verification scripts remain outside
the student project to keep this final deliverable small.
