# Biomedical RAG System With Oncology Target Knowledge Base
 
## Overview
 
This project implements a retrieval-augmented generation (RAG) pipeline for oncology target knowledge retrieval from 
biomedical literature.
 
Given a natural language question about cancer biology or drug targets, the system retrieves the most semantically relevant abstracts from a local vector store and generates a grounded answer using a local instruction-tuned language model.
 
This work focuses on:
 
- understanding RAG architecture end to end
- making deliberate, reasoned design decisions at each layer
- honest evaluation of system behaviour across different query types
- identifying and documenting failure modes clearly
---
 
## Problem Statement
 
Large language models have two core limitations for biomedical research applications:
 
- **Knowledge cutoff** — model weights are frozen at training time and cannot reflect current literature
- **Hallucination** — models generate plausible-sounding text that may have no basis in retrieved evidence
In drug discovery and computational oncology, these limitations are critical. A hallucinated gene-disease association 
or a stale evidence summary can misdirect months of research investment.
 
RAG addresses both limitations by:
 
1. Retrieving current, verified information from local knowledge base
2. Injecting retrieved context into a structured prompt
3. Instructing the model to generate answers grounded in retrieved content rather than parametric memory
4. Evaluating the grounding of every output against retrieved sources
---
 
## System Architecture
 
```
User Query
    │
    ▼
[Embedding Model]      sentence-transformers/all-MiniLM-L6-v2
    │  embed query     same model used at ingestion as consistency is critical
    ▼
[Vector Store]         ChromaDB (cosine similarity search, persistent on disk)
    │  retrieve top-3  similarity scores displayed alongside every result
    ▼
[Context Assembly]     Retrieved abstracts formatted into structured prompt
    │                  explicit grounding instruction: answer only from context
    ▼
[LLM Generation]       google/flan-t5-base (local, CPU, no API key required)
    │
    ▼
[Grounding Check]      Keyword overlap score to check the fraction of answer traceable to retrieved context
    │
    ▼
Answer + Similarity Scores + Grounding Report
```
 
---
 
## Setup
 
```bash
# Clone the repository
git clone https://github.com/RaghavSarangan2003/biomedical-rag.git
cd biomedical-rag
 
# Create and activate a virtual environment
 
# Windows
python -m venv venv
venv\Scripts\activate
 
# Linux/macOS
python3 -m venv venv
source venv/bin/activate
 
# Install dependencies (Python 3.9+)
pip install -r requirements.txt
 
# First run automatically ingests the corpus and starts interactive mode
python main.py
```
 
---
 
## Usage
 
```bash
# Interactive mode
python main.py
 
# Single query
python main.py --query "How do PARP inhibitors work in BRCA-mutated cancers?"
 
# Single query with full retrieved context shown
python main.py --query "What genes are mutated in glioblastoma?" --verbose
 
# Re-ingest the corpus after modifying abstracts.json
python main.py --ingest
```
 
---
 
## Example Queries
 
```
What genes are mutated in glioblastoma?
How do PARP inhibitors exploit synthetic lethality?
What is the role of PD-L1 in tumour immune evasion?
Why has KRAS been considered undruggable?
How does AI assist with cancer target identification?
What mutations make EGFR druggable?
What is synthetic lethality and why does it matter for cancer therapy?
```
 
---
 
## Project Structure
 
```
biomedical-rag/
├── main.py              # CLI entrypoint: interactive and single-query modes
├── requirements.txt
├── data/
│   └── abstracts.json   # 20 curated oncology abstracts (Knowledge base)
├── src/
│   ├── ingest.py        # Embed abstracts and store in ChromaDB
│   ├── retrieve.py      # Semantic search (embed query, cosine similarity, top-k)
│   └── generate.py      # Prompt construction, LLM generation, grounding check
└── chroma_db/           # Generated on first run, the vector store persisted to disk
```
 
---
 
## Corpus
 
20 curated abstracts covering key oncology targets, generated with the assistance of Claude (Anthropic) and based on 
real published research in the field. Abstracts are grounded in actual published findings but are not verbatim 
reproductions of real papers.

Note: This corpus is intended for demonstration purposes only. A production system would ingest real abstracts 
via official APIs.
 
| Category | Targets covered |
|---|---|
| Receptor tyrosine kinases | EGFR, HER2, ALK, RET, FGFR |
| Tumour suppressors | TP53, BRCA1/2, PTEN |
| Oncogenes | KRAS, MYC |
| Signalling pathways | PI3K/AKT/mTOR, CDK4/6, BCL-2, VEGF |
| Immune checkpoints | PD-L1/PD-1, CTLA-4 |
| Metabolic targets | IDH1/2 |
| Cross-cutting concepts | Synthetic lethality, tumour mutational burden, GBM molecular landscape |
| AI in oncology | RAG and agentic AI for drug discovery target prioritisation (Nature Biotechnology, 2024) |
 
To extend the corpus, add entries to `data/abstracts.json` following the existing schema and run 
`python main.py --ingest`.
 
---
 
## Design Decisions
 
Every component choice was deliberate. These are the specific reasons behind each decision.

---
 
### Title and Abstract Embedded Together
 
Titles contain high-signal terminology that a query will match against. A document titled
*"EGFR as a therapeutic target in non-small cell lung cancer"* gives the embedding model a strong directional signal
that a raw abstract sometimes buries in dense clinical text. Embedding both together consistently improves retrieval
precision for targeted queries.

---
 
### Sentence-Transformers over TF-IDF or BM25
 
TF-IDF matches keywords. Sentence-transformers match meaning. The query *"What causes tumour immune escape?"*
retrieves the PD-L1/PD-1 abstract even though those exact words do not appear in the query. This semantic matching is
essential for biomedical queries where terminology is dense and varied.
 
In a production system, hybrid retrieval combining dense vectors with sparse BM25 would outperform either alone,
particularly for rare gene names or drug identifiers where exact term matching matters.

---
 
### Cosine Similarity over Euclidean Distance
 
Cosine similarity measures the angle between vectors regardless of their magnitude. This makes it robust to documents
of different lengths. A short 150-word abstract and a longer 300-word abstract on the same topic will still have
high cosine similarity even if their vector magnitudes differ. For a corpus of abstracts with variable length this
is the correct choice.

---
 
### Top-3 Retrieval
 
Too few (top-1) misses genuinely relevant context that may be distributed across multiple sources. Too many (top-10)
dilutes the signal as irrelevant documents injected into the prompt confuse the generation model.
Three is calibrated for this corpus size and the generation model's context handling capacity.
 
In a production system this would be tuned empirically on a gold standard query set rather than set by intuition.

---
 
### ChromaDB as Vector Store
 
Lightweight, runs entirely locally with no server required, persists to disk between sessions, and supports cosine
similarity with HNSW indexing out of the box, making it appropriate for a local demonstration corpus.
 
Production alternatives: Pinecone, Qdrant, Weaviate. The pipeline architecture is identical regardless of which
vector database is used.

---
 
### flan-t5-base for Generation
 
No API key required, runs on CPU, and instruction-tuned for question-answering tasks.
Answer quality is modest for complex synthesis questions, but the pipeline architecture is identical to what
could be built with GPT-4, Claude, or Llama-3.
 
The known limitation is output truncation on multi-part questions. This is documented in the Observed Behaviour
section below.

---
 
### No Chunking Strategy
 
Abstracts are 200–300 words which are well within the 512-token limit of all-MiniLM-L6-v2.
Chunking would fragment semantic units without any retrieval benefit. Chunking becomes necessary for full-text papers
where a single document may be 6,000–8,000 words.

---
 
### Grounding Check on Every Output
 
In biomedical and drug discovery contexts, a fluent but hallucinated answer can mislead real research decisions.
The grounding score measures what fraction of the generated answer's content words can be traced back to retrieved
context.
 
This approach was directly informed by prior work adapting MedGemma for chest X-ray report generation in a clinical
TB screening programme, where systematic hallucination categorization with radiologists revealed that aggregate
accuracy metrics are insufficient. We need to know specifically which outputs are hallucinated and why.

---
## Observed Behaviour
 
Running the system across four query types revealed a consistent and instructive behaviour pattern.

### Query 1 — Out-of-Domain Query: *"How are you?"*
 
```
Retrieved sources:
  [1] CTLA-4 blockade and combination immunotherapy strategies — Science, 2021 | similarity: 0.069
  [2] ALK rearrangements in NSCLC and targeted therapy outcomes — Journal of Thoracic Oncology, 2022 | similarity: 0.045
  [3] PD-L1 and PD-1: immune checkpoint targets in solid tumours — Immunity, 2022 | similarity: 0.026
 
Answer: not enough information to answer this question
Grounding score: 0.0% — FAIL
```
 
**Observation:** Near-zero similarity scores across all retrieved documents. The query has no semantic relationship
to the oncology corpus. The generation model correctly refused to answer per the prompt instruction.
This is correct and safe behaviour for a system informing real research decisions.
 
**Limitation:** The grounding check cannot distinguish between a correct refusal and a hallucinated answer,
both score 0% grounding. A production system would add a query classification layer that detects out-of-domain
queries before retrieval and routes them to an explicit refusal rather than processing them through the full pipeline.

---
 
### Query 2 — Complex Synthesis Query: *"How does AI help with cancer target identification?"*
 
```
Retrieved sources:
  [1] Artificial intelligence for cancer target identification and prioritisation — Nature Biotechnology, 2024 | similarity: 0.601
  [2] Synthetic lethality as a therapeutic strategy in cancer — Cell, 2022 | similarity: 0.412
  [3] PD-L1 and PD-1: immune checkpoint targets in solid tumours — Immunity, 2022 | similarity: 0.373
 
Answer: Knowledge graph-based methods integrate genomic, transcriptomic, and clinical data
Grounding score: 100% — PASS
```
 
**Observation:** Retrieval worked correctly. Similarity score of 0.601 directly relevant to Nature Biotechnology paper is strong.
The right document was found. However, flan-t5-base truncated after one sentence. The full answer should include
RAG architectures, agentic AI workflows, and LLM-based literature synthesis which, all of which are present in the
retrieved abstract. The model ran out of generation capacity.
 
**Limitation:** The grounding check passes at 100% because what was generated is accurately grounded, but the
answer is incomplete. The grounding check cannot detect incompleteness. It measures word presence, not answer
completeness. A production system would add NLI-based completeness evaluation or LLM-as-judge scoring on top
of the keyword grounding check.

---
 
### Query 3 — Specific Factual Query: *"What mutations make EGFR druggable?"*
 
```
Retrieved sources:
  [1] EGFR as a therapeutic target in non-small cell lung cancer — Journal of Clinical Oncology, 2022 | similarity: 0.668
  [2] FGFR alterations in bladder cancer and cholangiocarcinoma — Journal of Clinical Investigation, 2022  | similarity: 0.456
  [3] KRAS oncogene: from undruggable to targeted therapy — Cell, 2023 | similarity: 0.422
 
Answer: exon 19 deletions and the L858R point mutation in exon 21
Grounding score: 100% — PASS
```
 
**Observation:** The full pipeline worked correctly end to end. Strong retrieval at 0.668 to the directly relevant
EGFR paper. Precise extraction of the clinically accurate answer without truncation or hallucination.
The 100% grounding score is genuinely meaningful here making the answer is both complete and fully verifiable
in the retrieved context.
 
This is the query type where flan-t5-base performs well: specific factual question, single primary source,
direct extraction rather than multi-concept synthesis.

---
 
### Query 4 — Multi-Part Factual Query: *"What is synthetic lethality and why does it matter for cancer therapy?"*
 
```
Retrieved sources:
  [1] Synthetic lethality as a therapeutic strategy in cancer — Cell, 2022 | similarity: 0.669
  [2] BRCA1 and BRCA2 in DNA damage repair and cancer susceptibility — New England Journal of Medicine, 2021 | similarity: 0.440
  [3] MYC amplification as an oncology target: challenges and emerging strategies — Nature Reviews Drug Discovery, 2023 | similarity: 0.425
 
Answer: a genetic interaction where the simultaneous loss of two genes is lethal to a cell
Grounding score: 100% — PASS
```
 
**Observation:** The highest similarity score across all four queries (0.669) to the Cell 2022 synthetic lethality
paper. The second retrieved document (BRCA1/2, NEJM 2021) is the canonical clinical example of synthetic lethality,
making it directly relevant context. The third retrieved document (MYC, Nature Reviews Drug Discovery 2023) also
references synthetic lethality approaches for MYC-amplified tumours, further confirming retrieval quality.
However the model answered only the definition and stopped before addressing the therapeutic implications.
 
**Limitation:** Same truncation pattern as Query 2, the retrieval quality was sufficient for a complete answer
but the generation capacity was not. With a stronger generation model the same retrieval quality would produce
a clinically complete response covering the BRCA-PARP paradigm and computational synthetic lethality discovery.

---
 
## Behaviour Pattern Summary
 
| Query type | Similarity | Generation | Grounding verdict | Key insight |
|---|---|---|---|---|
| Out-of-domain | ~0.05 — noise | Correct refusal | 0% FAIL | System knows what it does not know |
| Complex synthesis | 0.6+ — strong | Truncated | 100% PASS (misleading) | Grounding check blind to completeness |
| Specific factual | 0.65+ — excellent | Precise extraction | 100% PASS (genuine) | Full pipeline works correctly |
| Multi-part factual | 0.65+ — excellent | Partial — definition only | 100% PASS (misleading) | Same generation bottleneck |
 
**Key observation:** Retrieval and generation are independent components that can succeed and fail independently.
The grounding check has two distinct blind spots: 
1. It cannot detect correct refusals versus hallucinations.
2. It cannot detect incomplete answers versus complete ones.
 
---
 
## Failure Mode Analysis
 
| Failure type | Root cause | Production fix                                           |
|---|---|----------------------------------------------------------|
| Grounding check cannot distinguish refusal from hallucination | Keyword overlap scores 0% for both | Query classification layer before retrieval              |
| Grounding check cannot detect incomplete answers | Measures word presence, not completeness | NLI entailment check or LLM-as-judge completeness scoring |
| Complex synthesis answers truncated | flan-t5-base too small for multi-concept synthesis | Replace with production level LLM                        |
| Keyword overlap is a proxy, not semantic grounding | Words can appear in context without supporting the claim | NLI model checking whether retrieved passage entails each claim |
| Sparse coverage on niche queries | 20-abstract corpus | Full-text papers with chunking; API for live ingestion   |
| General embedding model misses rare biomedical terms | all-MiniLM trained on general text | Evaluate biomedical embedding models on gold standard query set |

---
 
## Limitations
 
1. **Small corpus:** 20 abstracts is a very small corpus. Queries about topics not covered produce low similarity scores 
and correct refusals.
2. **Small generation model:** flan-t5-base truncates complex synthesis answers. The retrieval layer is not the bottleneck
but the generation layer is.
3. **Keyword grounding check:**  a metric with two documented blind spots. This is not suitable as a sole reliability 
measure in production.
4. **General embedding model:** all-MiniLM-L6-v2 is not domain-optimised for biomedical text. 
PubMedBERT or BioBERT would improve retrieval precision for rare gene names and drug identifiers.
5. **No chunking:** appropriate for abstracts but would need to be implemented for full-text paper ingestion.

These are deliberate trade-offs for a demonstration system whose purpose is to understand RAG mechanics deeply, not to deploy at production scale.

---
 
## Conclusion
 
The evaluation harness matters more than the model. A system that produces fluent outputs without a principled way to know
which ones to trust is not deployable in high-stakes environments, whether that is clinical radiology or computational 
oncology target prioritization.

---
 
## Future Improvements
 
- Replace flan-t5-base with a stronger generation model (GPT-4, Claude, or Llama-3)
- Add domain-specific embedding model related to biomedical data evaluated on a gold standard query set
- Implement hybrid retrieval combining dense vectors with sparse BM25
- Add NLI-based completeness evaluation on top of keyword grounding check
- Implement chunking strategy for full-text paper ingestion
- Add query classification layer for out-of-domain detection
- Integrate official APIs for live corpus updates
- Build gold standard query set with expert annotation for systematic retrieval evaluation
---
 
## Libraries Used
 
- `chromadb` — vector store
- `sentence-transformers` — embedding model
- `transformers` — flan-t5-base generation model
- `torch` — PyTorch inference backend
---
 
## Author
 
**Raghav Sarangan Ramanujam**

M.Sc. Computer Science, Philipps-Universität Marburg
