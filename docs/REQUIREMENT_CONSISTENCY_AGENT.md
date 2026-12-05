# Requirement Consistency Agent — Technical Design

**Project:** AI-Driven Framework for Requirement-Based Test Generation and Real-Time External Software Validation  
**Version:** 0.1 — Initial design, 4 December 2026  
**Status:** M2.2 completed; M2.3 implementation authorized. Later design details remain subject to evaluation and review.

## 1. Purpose and scope

The Requirement Consistency Agent evaluates a submitted natural-language software requirement against existing requirements in the active project's repository. Its purpose is to prevent unresolved duplicates and inconsistencies from entering the downstream test-generation workflow. Requirements, rather than source code, define expected behavior.

The agent is a supporting component of the larger framework, not its principal research objective. The design favors a lightweight, independently testable hybrid approach and avoids unnecessary infrastructure. Initial analysis is pairwise, in English, with local CPU inference as the baseline. Multi-requirement logical reasoning and general-purpose constraint solving are outside initial scope.

The initial implementation will not claim that the repository is globally consistent. Previously stored M2.2 requirements have not undergone semantic consistency analysis; a later migration/review policy must distinguish them from analyzed requirements.

## 2. Results and acceptance policy

| Result | Meaning | User-facing action |
|---|---|---|
| COMPATIBLE (green) | No blocking finding within the completed analysis scope | Automatically accept and persist |
| DUPLICATE (yellow/amber) | Same requirement or equivalent obligation | Show matching requirement(s); request resolution |
| CONFLICT (red) | Inconsistent obligations in the same applicable scope | Show conflicting requirement(s); request resolution |
| UNCERTAIN (gray) | Insufficient evidence, ambiguous scope, or inconsistent model judgments | Explain the uncertainty; request clarification or resolution |

COMPATIBLE is an operational assessment, not a proof of consistency. Technical failures (unavailable model, invalid input, database failure, cancellation) are separate operational states, not evidence of compatibility. Failed or incomplete required analysis must not silently accept a requirement.

For blocking findings the final workflow allows editing/discarding the new requirement and editing/removing relevant existing requirements. Existing requirements are never modified automatically. Editing must be reanalyzed against the remaining repository, excluding the edited record itself. After repository changes, rerun the pending submission analysis. Preserve stable IDs and version/provenance information; removal should not destroy evidence needed by future tests and reports. Destructive actions require confirmation. Define transactional replacement/removal semantics before implementing them, so cancellation or failure does not cause accidental partial changes. No silent override is planned.

## 3. Architecture

```mermaid
flowchart TD
    A[Submitted requirement] --> B[Conservative normalization]
    B --> C{Exact duplicate?}
    C -->|Yes| D[Duplicate finding]
    C -->|No| E[Encode new requirement once]
    R[(Project repository and cached embeddings)] --> F[Matrix-vector similarity]
    E --> F
    F --> G[Candidate selection]
    G --> H[Bidirectional NLI batch inference]
    H --> I[Decision engine and targeted checks]
    I --> J{Aggregate result}
    D --> K[User resolution]
    J -->|Compatible| L[Persist requirement and embedding]
    J -->|Duplicate / Conflict / Uncertain| K
    K -->|Edit or modify repository| A
    K -->|Discard submission| M[Stop]
    L --> R
```

The exact-match shortcut may stop admission immediately because the duplicate is already blocking. It does not claim to have enumerated every possible conflict. For small repositories the semantic stage can analyze all existing requirements rather than filter them. Empty repositories need no pairwise comparisons; basic input validity and any required readiness checks still apply.

The GUI initiates analysis, but normalization, retrieval, relationship analysis and decision-making belong to independent application/domain modules. Storage remains separate. The application layer coordinates analysis and persistence. Model selection, thresholds and exact interfaces below are proposals until measured and approved.

## 4. Stage 1 — Deterministic preprocessing and exact duplicate detection

### 4.1 Normalization

Maintain the original requirement text (subject to the already agreed input-boundary trimming). Construct a separate comparison key using conservative normalization. Initially normalize line endings (CRLF and CR to LF) and trim outer whitespace. Do not blindly lowercase text, strip punctuation, remove stop words, change numeric values or collapse interior whitespace in quoted literals, identifiers, code or other meaningful expressions. More aggressive whitespace normalization is optional only where its safety is demonstrated.

Examples:

| Requirement pair | Exact-check result |
|---|---|
| `The system shall save data.` / same text with trailing whitespace | Duplicate |
| `The system shall save data.` / `The system must save data.` | No exact match; semantic analysis required |
| `The system shall not save data.` / `The system shall save data.` | No exact match; potential semantic conflict |
| `Write to FileA.` / `Write to filea.` | No exact match; preserve case |
| `Display "a  b".` / `Display "a b".` | No exact match; preserve literal whitespace |

### 4.2 Algorithm

Compute the normalized key for the submitted text and compare it against normalized keys from existing requirements in the current project. Return all exact matches with their stable IDs and original text. A simple linear scan is sufficient initially; no new index or database schema is required. For N existing requirements of average length L, a scan with normalization is approximately O(NL). A cached hash index is an optional future optimization; equality must be verified if using hashes.

No model, API, GPU or network connection is necessary. This stage is the foundation for testing the real asynchronous GUI workflow.

## 5. Stage 2 — Embedding-based candidate retrieval

### 5.1 Why two different models?

A sentence embedding model (bi-encoder) encodes requirements independently. A natural-language inference (NLI) cross-encoder jointly analyzes a pair, allowing richer relationship classification but requiring new inference for each pair. Embedding similarity is not a verdict: a negation or changed numerical limit may have an embedding close to the original statement despite a contradiction. Use the bi-encoder only to select likely relevant pairs, then use NLI to classify them. This adapts the established retrieve-and-rerank pattern to requirement consistency [1–3].

### 5.2 Representation

Let N be the number of existing requirements and d the embedding dimension. The candidate embedding model `sentence-transformers/all-MiniLM-L6-v2` produces d = 384 values per text [1]. The model choice is not finalized.

For an encoder f and requirement r_i, define its L2-normalized vector:

$$
\mathbf{e}_i=\frac{f(r_i)}{\|f(r_i)\|_2}.
$$

Reject invalid, non-finite or zero-norm vectors rather than divide by zero. Use the same encoder version and preprocessing for all vectors. Stack the existing vectors as rows:

$$
M=\begin{bmatrix}\mathbf{e}_1^T\\\mathbf{e}_2^T\\\vdots\\\mathbf{e}_N^T\end{bmatrix}\in\mathbb{R}^{N\times d}.
$$

For new requirement r, compute one normalized column vector q of shape d × 1. The cosine similarity of a stored vector and the new vector is

$$
\cos(\mathbf{e}_i,\mathbf{q})=\frac{\mathbf{e}_i^T\mathbf{q}}{\|\mathbf{e}_i\|_2\|\mathbf{q}\|_2}=\mathbf{e}_i^T\mathbf{q}.
$$

Thus all scores are computed by one matrix-vector product:

$$
\mathbf{s}=M\mathbf{q}\in\mathbb{R}^{N\times1},\qquad s_i=\sum_{j=1}^{d}M_{ij}q_j.
$$

Cosine scores lie in [-1, 1] (up to numerical rounding); they are not probabilities of compatibility or conflict. Larger scores indicate greater similarity in the embedding space.

### 5.3 Worked numerical example

Use three dimensions only for illustration; real embeddings would have 384 dimensions for the candidate model. The rows and query below are unit vectors:

$$
M=\begin{bmatrix}0.8&0.6&0\\0.6&0&0.8\\0&1&0\end{bmatrix},\qquad \mathbf{q}=\begin{bmatrix}1\\0\\0\end{bmatrix}.
$$

$$
M\mathbf{q}=\begin{bmatrix}0.8\cdot1+0.6\cdot0+0\cdot0\\0.6\cdot1+0\cdot0+0.8\cdot0\\0\cdot1+1\cdot0+0\cdot0\end{bmatrix}=\begin{bmatrix}0.8\\0.6\\0\end{bmatrix}.
$$

If k = 2, the first two rows are selected. Their relationship with the new requirement is still unknown until deeper analysis. The numbers are constructed, not measured model outputs.

Illustrative NumPy operation (assuming normalized arrays and a stable row-to-ID mapping):

```python
scores = requirement_matrix @ new_embedding
ranked_indices = scores.argsort()[::-1]
candidates = ranked_indices[:k]
```

In Python a one-dimensional query array has shape (d,), and the result has shape (N,). Production code must handle empty repositories and validate dimensions. Full sorting is adequate initially; partial top-k selection can reduce ranking costs when needed. No vector database is required for the expected initial scale.

### 5.4 Candidate selection and safety

For small N, compare all pairs. For larger N, select top-k semantic neighbors, optionally unioned with threshold-based and lexical/technical matches to improve coverage. Treat the choice of k, switching point and thresholds as experimental parameters, not settled values. A low similarity score is not proof that a requirement is unrelated. For example, a general encryption obligation may conflict with a specific plain-text diagnostic transmission requirement despite different wording.

Evaluate retrieval recall for labeled duplicate and conflict pairs separately. Prefer exhaustive comparison when retrieval coverage is insufficient. If the required analysis cannot complete within resource limits, report incomplete/uncertain analysis rather than silently claiming full coverage. A filtered COMPATIBLE decision must disclose its analysis scope and residual risk.

### 5.5 Storage and lifecycle

Persist embeddings per project in the existing SQLite repository, with a requirement ID, text version or content hash, model ID/revision and embedding dimension. Consider a separate embedding table rather than changing the core requirement contract unnecessarily. Load vectors into a NumPy matrix with stable row-to-ID mapping when the project opens. Compute a new vector once, reuse it while text/model stay unchanged, and update/invalidate it when a requirement changes. Remove inactive vectors from retrieval and invalidate/rebuild caches when the encoder changes. Never mix embeddings from different incompatible versions. Design schema migration and legacy requirement handling at the embedding milestone; no schema changes are authorized for M2.3.

## 6. Stage 3 — Semantic relationship classification

Natural Language Inference (NLI) estimates whether a hypothesis is entailed by, contradicted by, or neutral with respect to a premise. Candidate cross-encoders include `cross-encoder/nli-deberta-v3-small` and `cross-encoder/nli-deberta-v3-base`. These are pretrained candidates, not validated software-requirement classifiers. The small model card documents its three output labels [3]. Read the model's label mapping/configuration rather than assuming a universal index order.

For each selected pair (existing E, submitted Q), perform inference in both directions:

$$
\mathbf{p}_{E\rightarrow Q}=\operatorname{NLI}(E,Q),\qquad \mathbf{p}_{Q\rightarrow E}=\operatorname{NLI}(Q,E).
$$

Batch these 2k inputs and keep the model loaded while the application runs, subject to resource constraints. Scores after softmax sum to one but are not automatically calibrated confidence estimates. Long inputs must not be silently truncated into apparently valid conclusions. Check input limits; mark unsupported analysis as uncertain or operationally incomplete.

| Bidirectional pattern | Proposed interpretation |
|---|---|
| High entailment in both directions | Semantic duplicate candidate |
| Strong contradiction in both directions | Conflict candidate |
| Entailment in one direction, no contradiction | Possible refinement or redundant weaker obligation |
| Strong neutral predictions | Possible compatibility, not proof |
| Mixed/weak predictions or unclear scope | Uncertain |

These are rules to evaluate, not final thresholds. NLI neutral does not mean the statements are satisfiable together, and models may miss numerical or conditional contradictions. A targeted deterministic check can strengthen decisions where extraction of entity, scope, units and operators is reliable. For example, T < 100 ms and T > 200 ms cannot both hold for the same measured quantity under identical conditions; T < 100 ms and T < 200 ms can. General constraint extraction, arbitrary logical reasoning and fine-tuning are deferred unless evaluation justifies the effort.

## 7. Stage 4 — Decision engine

The engine combines exact matches, semantic findings, supported deterministic checks and analysis coverage. It returns a structured result with overall status, per-requirement findings, related IDs, concise reason/evidence, analysis method and coverage. Include model identity and raw scores in diagnostic data when available. Do not invent explanations or translate raw scores directly into calibrated confidence.

A proposed overall priority is CONFLICT > UNCERTAIN > DUPLICATE > COMPATIBLE. Preserve all blocking findings that were actually evaluated; priority changes the headline, not the evidence. Exact-match early exit is a deliberately incomplete fast path that blocks acceptance; rerun after resolution. A technical failure is reported separately and blocks persistence. Final rules and thresholds are selected using development examples and verified on held-out data.

Illustrative result contract (not a finalized schema):

```json
{
  "status": "DUPLICATE",
  "analysis_scope": "exact_match_only",
  "findings": [
    {
      "requirement_id": "REQ-0001",
      "relationship": "DUPLICATE",
      "method": "normalized_equality",
      "explanation": "The submitted text matches the existing requirement."
    }
  ]
}
```

During M2.3, a no-match result is **NO EXACT DUPLICATE**, not a full semantic COMPATIBLE verdict. Existing behavior may continue by storing a no-match submission, but the interface must state that semantic consistency has not yet been checked. Do not pretend conflict and uncertainty inference already exists.

## 8. Performance and scalability calculations

### 8.1 Computational cost

Let t_e be the time to encode a new requirement and t_n the per-direction NLI inference time (illustrative sequential cost). Without filtering, N existing requirements require 2N NLI predictions. With k candidates, the cost is approximately

$$
T_{\mathrm{exhaustive}}\approx2Nt_n,\qquad T_{\mathrm{filtered}}\approx t_e+t_{\mathrm{retrieval}}+2kt_n.
$$

The matrix-vector product requires O(Nd) arithmetic; full sorting requires O(N log N). For N = 500 and d = 384, there are 192,000 scalar multiplications and approximately 191,500 additions for the dot products. Vectorized numerical libraries can perform this much more cheaply than repeated transformer inference. Actual wall-clock timing depends on hardware, data length, batching, model startup, memory and runtime implementation.

Assume t_n = 100 ms per direction and k = 20. The following table excludes encoding, loading, retrieval and batching effects. It describes hypothetical sequential NLI time, not measured speedup.

| N | Exhaustive predictions | Exhaustive time | Filtered predictions | Filtered time | Prediction reduction |
|---:|---:|---:|---:|---:|---:|
| 100 | 200 | 20 s | 40 | 4 s | 5× |
| 500 | 1,000 | 100 s | 40 | 4 s | 25× |
| 1,000 | 2,000 | 200 s | 40 | 4 s | 50× |
| 5,000 | 10,000 | 1,000 s | 40 | 4 s | 250× |

The reduction is N/k in model predictions, not necessarily N/k in end-to-end latency. Batch inference changes per-pair timing and must be benchmarked rather than assumed. Caching means existing embeddings do not require recomputation on each submission; the initial build of N embeddings is a separate cost.

### 8.2 Storage calculation

For float32 vectors, each scalar requires 4 bytes. The raw vector memory is

$$
B=4Nd\text{ bytes}.
$$

For d = 384:

| N | Raw bytes | Raw size (MiB, 1 MiB = 1,048,576 bytes) |
|---:|---:|---:|
| 100 | 153,600 | 0.146 |
| 500 | 768,000 | 0.732 |
| 1,000 | 1,536,000 | 1.465 |
| 10,000 | 15,360,000 | 14.648 |
| 100,000 | 153,600,000 | 146.484 |

This excludes SQLite metadata, temporary arrays, model weights and model activations. A text/JSON vector encoding would have different storage costs; the table assumes binary float32 storage.

## 9. Offline operation and portability

Design this agent to perform inference without an internet connection after dependencies and model assets have been installed. Setup can download models or use pre-provisioned files, subject to redistribution licenses. Use pinned local model revisions, local-file-only loading and offline mode; verify offline operation explicitly [4]. Never silently fall back to a remote API. Missing or invalid local assets should produce an actionable error. Do not claim the entire future framework is offline-only; other components' deployment policy remains separate.

Windows and macOS are intended targets. Start with CPU inference; GPU acceleration may be an optional optimization, not a requirement. Measure actual support and performance on both platforms before claiming verification. Keep downloaded weights and generated caches outside version control. Do not introduce ML dependencies during M2.3.

## 10. GUI and application workflow

1. User enters a requirement and clicks Add Requirement.
2. The application captures an immutable text/project snapshot and runs analysis outside the GUI thread. Display a circular indeterminate activity indicator while real work is in progress; do not introduce a fake delay.
3. Prevent overlapping submissions and project switches during an active analysis, or safely cancel/ignore stale results. Restore controls on success, failure or cancellation. Never update Qt widgets from a worker thread.
4. On the final complete COMPATIBLE result, persist and refresh the list, then show green feedback. For M2.3 only, show the narrower no-exact-duplicate status and a semantic-check disclaimer.
5. For blocking findings show colored status text and the original submission, matching existing requirement IDs/text, concise evidence and available resolution actions.
6. Edit preserves the draft and reruns analysis on submission. Discard clears only the draft and saves nothing. Existing edit/remove actions are added with the later resolution milestone, not as nonfunctional placeholders.
7. Distinguish failed persistence from a successful save followed by a failed display refresh, as already required by M2.2. Never use an old result after the project or requirement text changes.

Reuse the existing MainWindow, RequirementsPage, Sidebar and shared styles. The GUI should demonstrate real operations; keep analysis independent from widgets and SQLite implementation details. Use Qt worker/signals as appropriate, without introducing an unnecessary async framework.

## 11. Evaluation plan

Software regression tests and research evaluation have different purposes. Unit tests cover normalization, candidate ranking, decision rules and cache consistency; integration tests cover persistence, GUI states and failure handling. Research examples evaluate detection accuracy and speed on realistic software requirements.

Start with a small exploratory set of roughly 50 labeled pairs covering exact duplicates, paraphrases, direct contradictions, numerical/conditional conflicts, compatible refinements, unrelated requirements and ambiguous examples. Compare candidate NLI models on CPU in a separate experimental environment. Expand to independent held-out examples for final evaluation. Group related requirement families/projects when splitting data; avoid leakage between training, threshold selection and held-out tests. Record label rationales and disagreement resolution.

Evaluate deterministic-only, exhaustive NLI/hybrid and filtered hybrid approaches; a general LLM baseline is optional if feasible. Report per-class precision/recall/F1, confusion matrix, missed conflict rate, uncertain rate and error rate. For retrieval, report recall@k separately for true conflicts and duplicates (fraction of relevant labeled matches retrieved). For timing, measure cold model startup, embedding build, warm single-query latency, matrix/ranking time, NLI batch time and end-to-end p50/p95. Record N, k, text lengths, hardware, model revisions and batch sizes. No performance or accuracy claim is made until experiments are run.

Fine-tuning is conditional on baseline results, data availability and advisor expectations. The academically relevant engineering contribution is the combination of independent normalization, retrieval/ranking, decision/uncertainty handling, measured trade-offs and integration with the complete testing pipeline; the mere use of existing models or matrix multiplication is not claimed as novel research.

## 12. Implementation plan and decision log

| Milestone | Proposed deliverable | Status |
|---|---|---|
| M2.3 | Conservative exact duplicate check; real asynchronous GUI analysis and result/resolution flow for new submissions | Authorized |
| M2.4 | Separate model experiments; local embedding cache, candidate selection, NLI and initial decision engine, integrated incrementally | Planned; not authorized |
| M2.5 | Complete four-result UX; edit/remove existing requirements, version/provenance and consistent reanalysis | Planned; not authorized |
| M2.6 | Evaluation, targeted fixes and conditional fine-tuning investigation | Planned; not authorized |

M2.4 may be subdivided after model experiments without expanding the overall research scope. Implement and review each functional step before committing. M2.3 must not introduce embeddings, ML packages, schema migration, existing requirement editing/deletion or fake semantic results.

| Decision | Rationale | Status |
|---|---|---|
| Pairwise analysis | Bounded complexity; enough for the initial framework | Agreed |
| Four final result types | Clear actionable outcomes and explicit uncertainty | Agreed |
| Only compatible requirements automatically pass full analysis | Avoid silently accepting unresolved issues | Agreed |
| User may resolve either submitted or existing requirements | Support real requirement evolution | Agreed; implementation deferred |
| Circular loading feedback and color-coded results | Responsive, understandable GUI | Agreed |
| Embeddings + matrix retrieval before NLI | Reduce costly pair inference while measuring retrieval coverage | Agreed design direction |
| Local CPU inference and offline-ready agent | Portability, privacy and no mandatory remote service | Agreed design direction |
| SQLite + NumPy, no vector database initially | Appropriate initial complexity | Proposed implementation |
| MiniLM and DeBERTa candidates | Small pretrained model families suitable for exploration | Candidate; benchmark pending |
| Exact normalization rules, staged status and edit/remove sequencing | Preserve meaning and avoid misleading partial results | Initial implementation proposal |
| Thresholds, k, batch size, final model selection | Require measured trade-offs | Open |
| Fine-tuning and general constraint reasoning | Avoid disproportionate effort before evidence | Deferred |

## References

Technical documentation consulted 4 December 2026. These references establish model capabilities and implementation patterns; they do not establish accuracy on software requirements.

1. Sentence Transformers, [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
2. Sentence Transformers, [Retrieve & Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html) and [CrossEncoder API](https://www.sbert.net/docs/package_reference/cross_encoder/model.html).
3. Cross-Encoder, [NLI DeBERTa-v3-small model card](https://huggingface.co/cross-encoder/nli-deberta-v3-small) and [model configuration](https://huggingface.co/cross-encoder/nli-deberta-v3-small/blob/main/config.json).
4. Hugging Face Transformers, [Installation and offline mode](https://huggingface.co/docs/transformers/installation).

---

**Maintenance rule:** Update this document as decisions are approved and experiments are completed. Clearly separate agreed design, candidate ideas, implemented behavior and measured results. Keep the overarching architecture, decisions and roadmap consistent without duplicating every technical derivation across multiple files.
