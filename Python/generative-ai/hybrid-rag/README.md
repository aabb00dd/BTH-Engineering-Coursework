# Generative AI Course Assistant with Hybrid RAG

BTH DV2658 · Project 2520 · Abdalrahman Mohammed and Casper Aborres

The assistant answers questions about six Generative AI lectures and cites the supporting
slide numbers. The coursework compares sparse, dense and hybrid retrieval, then evaluates
answer quality, citation accuracy and abstention separately.

[Implementation notebook](hybrid-rag.ipynb) · [Coursework report](coursework-report.pdf) ·
[Per-question results](results/question-metrics.csv)

## How it works

The notebook extracts and chunks slides with PyMuPDF, preserving lecture and slide
identifiers. The original 313 slides produced 301 chunks. BM25 and BGE embeddings indexed
with FAISS each rank candidate chunks. Reciprocal rank fusion combines those rankings and
passes up to five chunks to Phi-3-mini-4k-instruct. The pipeline checks whether cited slide
IDs were present in the prompt.

```mermaid
flowchart LR
    PDFs["Lecture PDFs"] --> Chunks["Slide chunks with source IDs"]
    Chunks --> BM25["BM25 keyword search"]
    Chunks --> FAISS["BGE embeddings and FAISS"]
    BM25 --> RRF["Reciprocal rank fusion"]
    FAISS --> RRF
    RRF --> Prompt["Up to five chunks"]
    Prompt --> Phi["Phi-3-mini"]
    Phi --> Answer["Answer and slide citations"]
```

## Results

The submitted benchmark used 40 questions, including 36 answerable and four unanswerable
questions. Fact-level Recall@5 measures how many annotated facts have evidence in the
top five chunks.

| Retrieval method | All answerable (36) | Cross-lecture (6) |
| --- | ---: | ---: |
| BM25 | 93.8% | 86.1% |
| Dense | 90.0% | 76.1% |
| Hybrid | **97.4%** | **94.4%** |

Hybrid retrieval found relevant evidence for all 36 answerable questions within five
chunks. Dense retrieval led on Hit@1 and MRR@5. Mean citation accuracy on answerable
questions was 77.8%. Two human raters accepted 15 of 18 sampled answers after consensus,
and the assistant correctly abstained on three of four unanswerable questions. The
evaluation also used Qwen2.5-14B-Instruct as an LLM judge. The coursework report details
where the generator missed facts even with supporting evidence in its prompt.

![Original BM25, dense and hybrid retrieval comparison by question group](results/retrieval-comparison.png)

## Run the notebook

Use Python 3.12 for a local run. From this directory, install the dependencies and start
Jupyter.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab
```

1. Copy your authorized set of six lecture PDFs into `course-data/` or set
   `BTH_RAG_PROJECT_DIR` to a directory that contains them. Keep the filenames listed
   in notebook section 2. The notebook verifies each PDF's checksum.
2. Run sections 1 through 8 to rebuild the indexes and inspect hybrid retrieval on CPU.
   The pinned tokenizer and embedding model are downloaded on first use.
3. For generation, use a CUDA-capable PyTorch installation and continue through the
   generator and evaluation sections. In Colab, select a GPU runtime and place the
   original project data in `MyDrive/GenAI_Course_Hybrid_RAG/`. The original run used
   an A100 with 80 GB of memory. The notebook enables the Qwen judge at 40 GB of GPU memory.
4. To replay the original evaluation, place your original `answers.json`,
   `ratings_*.json` and `llm_judge.json` in the project data directory's `outputs/`.
   A fresh run requires new human ratings, consensus and a review of the manual
   refusal labels against the new answers. Set `BTH_RAG_BERTSCORE=0` to skip the
   RoBERTa-based score during a retrieval or replay check.

The six PDFs, answer and judge caches, and rater files are course-run inputs. The published
report and CSV contain the archived results for review. See the repository's
[reuse and attribution notes](../../../docs/reuse-and-attribution.md).
