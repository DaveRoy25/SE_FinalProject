# Requirement Consistency Agent — Technical Design

**Project:** AI-Driven Framework for Requirement-Based Test Generation and Real-Time External Software Validation  
**Version:** 0.3 — Completed exploratory investigation and initial implementation design, 8 December 2026  
**Status:** M2.3 completed, approved, committed and pushed. M2.4.1 exploratory investigation completed (Experiments 1–9.4 and calculator benchmark). M2.4.2 is the next implementation milestone; main application ML integration has not yet been implemented or authorized.

## 1. Purpose and scope

The Requirement Consistency Agent evaluates a submitted natural-language software requirement against existing requirements in the active project's repository. Its purpose is to prevent unresolved duplicates and inconsistencies from entering the downstream test-generation workflow. Requirements, rather than source code, define expected behavior.

The agent is a supporting component of the larger framework, not its principal research objective. The design favors a lightweight, independently testable hybrid approach and avoids unnecessary infrastructure. Initial analysis is pairwise, in English, with local CPU inference as the baseline. Multi-requirement logical reasoning and general-purpose constraint solving are outside initial scope.

The initial implementation will not claim that the repository is globally consistent. Previously stored M2.2 and M2.3 requirements have not undergone semantic consistency analysis; a later migration/review policy must distinguish them from analyzed requirements.

## 2. Results and acceptance policy

The primary objective is detecting requirements that need review before admission to the approved repository. Correct relationship classification and useful explanations are secondary objectives, but remain important: misleading findings impose review cost and reduce trust. A duplicate classified as a conflict is a four-class error but a correct block decision. A genuinely compatible requirement blocked unnecessarily is a false blocking decision; a requirement needing review that is admitted is a false acceptance.

### 2.1 Pairwise findings and admission recommendations

| Relationship | Meaning | User-facing presentation |
|---|---|---|
| COMPATIBLE (green) | No blocking finding from this comparison within its analysis scope | No blocking finding; not proof of consistency |
| DUPLICATE (amber) | Same requirement or candidate equivalent obligation | Show matching requirement and evidence |
| CONFLICT (red) | Potential logical incompatibility or competing specification definitions in the same scope | Show suspected conflict and evidence |
| UNCERTAIN (gray) | Insufficient evidence, ambiguous scope or inconsistent judgments | Explain uncertainty and request review |

Keep the four relationship labels. Separately derive an admission recommendation: NO_BLOCKING_FINDINGS or REVIEW_REQUIRED (names illustrative). Any blocking finding requires review. Preserve all evaluated blocking findings, including different relationship types. Do not let a headline classification suppress evidence. Exact normalized matches are confirmed text duplicates; NLI-based findings are potential relationships, not established facts.

Initially semantic analysis is advisory: do not enable unattended semantic admission based on the current experimental results. A completed analysis with no blocking findings is eligible for explicit user approval; approval and persistence remain separate operations. This is a proposed conservative implementation policy following the benchmarks, to be confirmed before M2.4.4. The earlier automatic admission target remains conditional on adequate validation. M2.3 retains its existing exact-only behavior and disclaimer until integration.

Technical failures (unavailable model, invalid input, database failure, cancellation) are separate operational states. Incomplete required analysis must not silently become compatibility. Filtered comparisons are unexamined, not proven compatible. Disclose coverage, skipped candidates and limitations.

For blocking findings allow editing/discarding the submission and, at M2.5, editing/removing relevant existing requirements. Never modify existing requirements automatically. Reanalyze edits against the remaining repository excluding the edited record; rerun pending submissions after repository changes. Preserve stable IDs and version/provenance, require destructive-action confirmation and define atomic replacement/removal. No silent override is planned. If an explicit human resolution of a false model finding is needed, design its authorization, rationale and audit trail before enabling it; this is not permission to bypass confirmed exact duplicates or unresolved real conflicts.

## 3. Architecture

```mermaid
flowchart TD
    A[Submitted requirement] --> B[Conservative normalization]
    B --> C{Exact duplicate?}
    C -->|Yes| D[Confirmed exact duplicate finding]
    C -->|No| E[Encode new requirement once]
    R[(Project repository and cached embeddings)] --> F[Matrix-vector similarity]
    E --> F
    F --> G[Candidate selection and coverage]
    G --> H[Bidirectional NLI batch inference]
    G --> P[Targeted deterministic constraint and scope checks]
    H --> I[Pairwise evidence and findings]
    P --> I
    I --> J[Admission recommendation and all findings]
    D --> K[User review and resolution]
    J -->|Blocking findings| K
    J -->|No blocking findings| U[Explicit approval initially]
    U --> L[Persist requirement and embedding]
    K -->|Edit or modify repository| A
    K -->|Discard submission| M[Stop]
    L --> R
```

Technical failures/incomplete required analysis block the normal persistence path. The exact-match shortcut can stop admission immediately because a duplicate is already blocking; it does not enumerate all possible conflicts. Empty repositories require no pairwise comparisons, but basic validity and readiness checks still apply.

The GUI initiates analysis; independent application/domain modules own normalization, retrieval, relationship analysis and decisions. Storage remains separate; the application layer coordinates analysis and persistence. Initial model choices are MiniLM and DeBERTa-small. Use exhaustive comparison as the initial small-repository baseline; ranking is useful even without filtering. The experimental threshold 0.5 is not a production guarantee. See Sections 15–17 for evidence and remaining implementation gates.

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

Let N be the number of existing requirements and d the embedding dimension. The candidate embedding model `sentence-transformers/all-MiniLM-L6-v2` produces d = 384 values per text [1]. MiniLM is the selected initial encoder, supported by Sections 13 and 16; broad repository-level retrieval recall remains unverified.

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

Evaluate retrieval recall for labeled duplicate and conflict pairs separately. Prefer exhaustive comparison when retrieval coverage is insufficient. If the required analysis cannot complete within resource limits, report incomplete/uncertain analysis rather than silently claiming full coverage. A filtered no-blocking-findings recommendation must disclose its analysis scope and residual risk; skipped comparisons are not classified as compatible. The threshold 0.5 is an experimental configuration only (Section 16).

### 5.5 Storage and lifecycle

Persist embeddings per project in the existing SQLite repository, with a requirement ID, text version or content hash, model ID/revision and embedding dimension. Consider a separate embedding table rather than changing the core requirement contract unnecessarily. Load vectors into a NumPy matrix with stable row-to-ID mapping when the project opens. Compute a new vector once, reuse it while text/model stay unchanged, and update/invalidate it when a requirement changes. Remove inactive vectors from retrieval and invalidate/rebuild caches when the encoder changes. Never mix embeddings from different incompatible versions. Design schema migration and legacy requirement handling at the embedding milestone; schema changes belong to M2.4.2, not the completed M2.3 or isolated M2.4.1 experiments.

## 6. Stage 3 — Semantic relationship classification

Natural Language Inference (NLI) estimates whether a hypothesis is entailed by, contradicted by, or neutral with respect to a premise. Candidate cross-encoders include `cross-encoder/nli-deberta-v3-small` and `cross-encoder/nli-deberta-v3-base`. These are pretrained candidates, not validated software-requirement classifiers. The small model is selected for initial implementation following the 100-pair comparison in Section 16: Base improved classification accuracy only marginally, increased false admissions and required more CPU inference time. Both models struggle with independent compatible obligations. The small model card documents its three output labels [3]. Read the model's label mapping/configuration rather than assuming a universal index order.

For each selected pair (existing E, submitted Q), perform inference in both directions:

$$
\mathbf{p}_{E\rightarrow Q}=\operatorname{NLI}(E,Q),\qquad \mathbf{p}_{Q\rightarrow E}=\operatorname{NLI}(Q,E).
$$

Batch these 2k inputs and keep the model loaded while the application runs, subject to resource constraints. A configurable batch size of 16 directional inputs is the preliminary default based on Experiment 4. Scores after softmax sum to one but are not automatically calibrated confidence estimates. Long inputs must not be silently truncated into apparently valid conclusions. Check input limits; mark unsupported analysis as uncertain or operationally incomplete.

| Bidirectional pattern | Proposed interpretation |
|---|---|
| High entailment in both directions | Semantic duplicate candidate |
| Strong contradiction in both directions | Conflict candidate |
| Entailment in one direction, no contradiction | Possible refinement or redundant weaker obligation |
| Strong neutral predictions | Possible compatibility, not proof |
| Mixed/weak predictions or unclear scope | Uncertain |

The evaluated prototype uses directional argmax labels: E/E → DUPLICATE, C/C → CONFLICT, N/N → COMPATIBLE, all other combinations → UNCERTAIN. No calibrated confidence threshold has been selected. These are provisional evidence rules, not guarantees. NLI neutral does not mean the statements are satisfiable together, and models may miss numerical or conditional contradictions. A targeted deterministic check can strengthen decisions where extraction of entity, scope, units and operators is reliable. For example, T < 100 ms and T > 200 ms cannot both hold for the same measured quantity under identical conditions; T < 100 ms and T < 200 ms can. Targeted numerical constraint and scope analysis is now justified for prototyping by Experiments 5–6. General constraint extraction, arbitrary logical reasoning and fine-tuning remain deferred unless further evaluation justifies the effort. Mathematical satisfiability alone does not establish specification consistency (Section 14).

## 7. Stage 4 — Evidence aggregation and decision engine

The engine combines exact matches, semantic findings, supported deterministic checks and analysis coverage. Preserve individual relationships, stable related IDs and original text, concise evidence, method and coverage. Record model identity, raw directional scores and similarity in diagnostics. Similarity is not confidence in a relationship; do not invent explanations beyond the evidence.

The experimental hybrid precedence is decisive numerical finding, then supported decisive entity finding, then bidirectional NLI. Unsupported or uncertain deterministic findings fell back to NLI in the prototype. This precedence is not automatically safe for production: an override must apply to the complete relevant obligation, and unsupported extraction must not be mistaken for successful validation. Keep contradictory evidence visible for review. Correct known complementary-bound policy errors before integration.

### 7.1 Repository-level aggregation

The benchmark uses CONFLICT > UNCERTAIN > DUPLICATE > COMPATIBLE to compute one comparable classification. This remains useful as a diagnostic metric, not the sole user-facing result. The calculator showed that false conflicts with other button operations can mask a correctly identified duplicate. Do not simply reverse the priority: that could hide genuine conflicts.

Derive REVIEW_REQUIRED if any evaluated pair has a blocking finding; otherwise return NO_BLOCKING_FINDINGS within the stated coverage. Preserve and group all blocking findings by relationship and sort within groups by relevance (deterministic tie-breaking by stable ID). The headline should indicate that review is required rather than assert one conclusive cause. Exact-match shortcut remains a confirmed duplicate fast path and discloses that other comparisons were not performed. Technical failure or required incomplete analysis is a separate non-admitting state.

Illustrative contract (not a finalized schema):

```json
{
  "admission_recommendation": "REVIEW_REQUIRED",
  "analysis_scope": "exhaustive_pairwise",
  "coverage": {"repository_size": 10, "evaluated": 10, "skipped": 0},
  "findings": [
    {
      "requirement_id": "R01",
      "relationship": "DUPLICATE",
      "method": "bidirectional_nli",
      "similarity": 0.8733,
      "explanation": "Both directional predictions indicate entailment."
    },
    {
      "requirement_id": "R02",
      "relationship": "CONFLICT",
      "method": "bidirectional_nli",
      "similarity": 0.7052,
      "explanation": "Both directional predictions indicate contradiction."
    }
  ]
}
```

This example shows selected findings from calculator C01, not the full list. Production findings must include original requirement text or an immutable reference to its version, diagnostic scores when applicable, and evidence of deterministic checks. No NLI judgment alone constitutes proof of a conflict. Preserve the existing M2.3 NO_EXACT_DUPLICATE result and semantic-check disclaimer until semantic integration is implemented.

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

Windows and macOS are intended targets. Start with CPU inference; GPU acceleration may be an optional optimization, not a requirement. Measure actual support and performance on both platforms before claiming verification. Keep downloaded weights and generated caches outside version control. M2.3 introduced no ML dependencies. M2.4.1 uses a separate experimental environment; application dependencies require explicit integration approval.

## 10. GUI and application workflow

1. User enters a requirement and clicks Add Requirement.
2. The application captures an immutable text/project snapshot and runs analysis outside the GUI thread. Display a circular indeterminate activity indicator while real work is in progress; do not introduce a fake delay.
3. Prevent overlapping submissions and project switches during an active analysis, or safely cancel/ignore stale results. Restore controls on success, failure or cancellation. Never update Qt widgets from a worker thread.
4. On completed semantic analysis with no blocking findings, show its scope and recommend admission. Initially require explicit approval before persistence; refresh and show green save feedback only after a successful save. For M2.3 only, retain the narrower no-exact-duplicate status and semantic-check disclaimer.
5. For blocking findings show a neutral/amber “Requirement needs review” headline, the original submission, and grouped potential duplicates (amber), potential conflicts (red) and uncertain relationships (gray). Show counts, related IDs and original text, method and concise evidence. Allow expanding details for raw NLI scores and cosine similarity (label it similarity, not confidence). Preserve every evaluated blocking finding; do not present unverified conflicts as facts. Clearly show analysis coverage and whether an exact-match shortcut or filtering was used.
6. Edit preserves the draft and reruns analysis on submission. Discard clears only the draft and saves nothing. Existing edit/remove actions are added with the later resolution milestone, not as nonfunctional placeholders.
7. Distinguish failed persistence from a successful save followed by a failed display refresh, as already required by M2.2. Never use an old result after the project or requirement text changes.

Illustrative C01 view: “Requirement needs review”; Potential duplicate — R01 (addition, similarity 0.8733); Potential conflict — R02 (subtraction, similarity 0.7052); Potential conflict — R03 (multiplication, similarity 0.7020); additional findings expandable. These are model findings, not confirmed conflicts. Edit/Discard remain available; Review findings expands details. Existing-requirement edit/remove and explicit false-finding resolution belong to later authorized work, not inert buttons. Reuse the existing MainWindow, RequirementsPage, Sidebar and shared styles. The GUI should demonstrate real operations; keep analysis independent from widgets and SQLite implementation details. Use Qt worker/signals as appropriate, without introducing an unnecessary async framework.

## 11. Evaluation plan

Software regression tests and research evaluation have different purposes. Unit tests cover normalization, candidate ranking, decision rules and cache consistency; integration tests cover persistence, GUI states and failure handling. Research examples evaluate detection accuracy and speed on realistic software requirements.

The exploratory phase used 7 initial pairs, 18 edge cases, 100 new synthetic labeled pairs and a fixed calculator repository with 18 proposals. Both NLI candidates were compared on CPU. The 100 pairs were unused during initial prototype development but were subsequently used for model and threshold selection; they are now development evidence, not a final independent test set. Reserve fresh project-grouped held-out examples for final evaluation. Group related requirement families/projects when splitting data; avoid leakage between training, threshold selection and held-out tests. Record label rationales and disagreement resolution.

Evaluate deterministic-only, exhaustive NLI/hybrid and filtered hybrid approaches; a general LLM baseline is optional if feasible. Report per-class precision/recall/F1, confusion matrix, missed conflict rate, uncertain rate and error rate. Make review detection and admission errors primary metrics: blocking recall = correctly blocked / all expected blocking cases; false acceptance rate = incorrectly admitted / expected blocking cases; false blocking rate = incorrectly blocked / expected compatible cases; admission accuracy = correct admit-or-block decisions / total. Separately report actual conflict admissions and correct identification of relevant existing requirements. A wrong blocking label is still a classification error even when admission is correct. Measure review burden and explanation quality; evaluate fixed and sequential repository submissions. For retrieval, report recall@k separately for true conflicts and duplicates (fraction of relevant labeled matches retrieved). For timing, measure cold model startup, embedding build, warm single-query latency, matrix/ranking time, NLI batch time and end-to-end p50/p95. Record N, k, text lengths, hardware, model revisions and batch sizes. Preliminary measured results are recorded in Section 13; final accuracy, retrieval coverage and end-to-end performance claims require independent evaluation.

Fine-tuning is conditional on baseline results, data availability and advisor expectations. The academically relevant engineering contribution is the combination of independent normalization, retrieval/ranking, decision/uncertainty handling, measured trade-offs and integration with the complete testing pipeline; the mere use of existing models or matrix multiplication is not claimed as novel research.

## 12. Implementation plan and decision log

| Milestone | Proposed deliverable | Status |
|---|---|---|
| M2.3 | Conservative exact duplicate check; real asynchronous GUI analysis and result/resolution flow for new submissions | Completed, approved and committed |
| M2.4.1 | Isolated model experiments, targeted prototypes, pairwise evaluation and calculator smoke test | Completed; exploratory investigation closed |
| M2.4.2 | Persistent embedding cache and matrix-based candidate selection | Planned; not authorized |
| M2.4.3 | Bidirectional NLI, bounded deterministic checks, complementary-bound correction, detailed evidence and admission recommendation | Planned; not authorized |
| M2.4.4 | Asynchronous GUI integration, grouped findings and explicit approval policy | Planned; not authorized |
| M2.5 | Complete four-result UX; edit/remove existing requirements, version/provenance and consistent reanalysis | Planned; not authorized |
| M2.6 | Evaluation, targeted fixes and conditional fine-tuning investigation | Planned; not authorized |

M2.4 is subdivided as above without expanding the overall research scope. Implement and review each functional step before committing. M2.3 must not introduce embeddings, ML packages, schema migration, existing requirement editing/deletion or fake semantic results.

| Decision | Rationale | Status |
|---|---|---|
| Pairwise analysis | Bounded complexity; enough for the initial framework | Agreed |
| Four relationship types plus separate admission recommendation | Preserve evidence; prioritize detection and review | Agreed design direction |
| Review required for every blocking finding; initial semantic admission advisory | Avoid silent acceptance and distinguish recommendation from persistence | Agreed direction; explicit approval workflow to confirm |
| User may resolve either submitted or existing requirements | Support real requirement evolution | Agreed; implementation deferred |
| Circular loading feedback and color-coded results | Responsive, understandable GUI | Agreed |
| Embeddings + matrix retrieval before NLI | Reduce costly pair inference while measuring retrieval coverage | Agreed design direction |
| Local CPU inference and offline-ready agent | Portability, privacy and no mandatory remote service | Agreed design direction |
| SQLite + NumPy, no vector database initially | Appropriate initial complexity | Proposed implementation |
| MiniLM and DeBERTa-v3-small | 100-pair comparison favors Small for admission errors and CPU latency | Selected for initial implementation |
| Exact normalization rules, staged status and edit/remove sequencing | Preserve meaning and avoid misleading partial results | Initial implementation proposal |
| Batch size 16 | Near-best measured throughput across tested candidate counts | Preliminary configurable default |
| Thresholds and k | 0.5 experimental only; broader retrieval validation required | Open |
| Logical vs. specification conflict | Do not silently combine competing definitions of the same property | Agreed direction; detailed policy to validate |
| Targeted numerical and entity checks | Corrected errors in both model evaluations | Prototype completed; bounded integration planned |
| Fine-tuning and general constraint reasoning | Avoid disproportionate effort before evidence | Deferred |

## 13. Exploratory experiments — 5 December 2026

### 13.1 Environment and reproducibility

Experiments were executed by the developer in `C:\FinalProject\AI_Experiments`, outside the application repository, using a separate Python 3.12 virtual environment (exact patch version not recorded for these runs). Reported installed versions: PyTorch 2.15.0+cpu, Sentence Transformers 6.3.0, NumPy 2.5.5. Imports succeeded, CUDA was unavailable as intended, and `pip check` reported no broken requirements. Measurements are user-reported console results, not independently rerun benchmarks. Exact CPU model, thread settings, model revision hashes, peak RAM and full offline verification must be recorded/confirmed in a reproducibility pass. No macOS benchmark has been performed.

Retain the experiment scripts (`embedding_test.py`, `matrix_benchmark.py`, `nli_test.py`, `nli_batch_benchmark.py`, `nli_edge_cases.py`, `nli_edge_cases_base.py`) and raw console logs separately from production code. Preserve original reference labels even when the admission policy changes. Record future datasets, versions, run parameters and labels in machine-readable form. The examples below are development examples, not held-out evidence of generalization.

### 13.2 Experiment 1 — MiniLM embedding retrieval

Model: `sentence-transformers/all-MiniLM-L6-v2`, CPU, normalized NumPy embeddings. Seven existing requirements, one new query: “If the user enters invalid data, an error message shall appear on the screen.”

| ID | Existing requirement | Cosine similarity | Intended relationship |
|---|---|---:|---|
| REQ-0001 | The system shall display an error message when invalid input is entered. | 0.7760 | Equivalent |
| REQ-0003 | The system shall not display an error message when invalid input is entered. | 0.7557 | Conflict |
| REQ-0002 | The application must show an error notification for invalid user input. | 0.6666 | Equivalent |
| REQ-0004 | The system shall record invalid input in the application log. | 0.6598 | Related, compatible |
| REQ-0005 | The system shall display a confirmation after saving data. | 0.5633 | Compatible |
| REQ-0006 | The system shall encrypt all stored passwords. | 0.1884 | Unrelated |
| REQ-0007 | The system shall export reports to PDF. | 0.1573 | Unrelated |
| Measurement | Run 1 | Run 2 |
|---|---:|---:|
| Model load (s) | 1.064 | 0.397 |
| Encode seven requirements (ms) | 26 | 29 |
| Encode new query (ms) | 13.443 | 11.896 |
| Matrix multiplication (ms) | 0.051700 | 0.048000 |

Observed matrix: (7, 384), float32, 10,752 bytes; displayed row norms all 1. Both runs returned identical displayed scores and ranking. Mean query encoding time was 12.6695 ms. Similarity is not equivalence: the contradictory pair ranked second, only 0.0203 below the first equivalent example. A threshold of 0.70 would miss REQ-0002; a threshold of 0.60 retrieves all three intended blocking pairs in this tiny example but is not justified as a production threshold. Initial download cost was not isolated from loading. Complete offline inference remains unconfirmed.

### 13.3 Experiment 2 — Matrix scalability

Synthetic normalized float32 vectors, dimension 384, NumPy random seed 42, five warm-up operations and 100 timed multiplications per matrix size. Matrix creation, normalization, loading and ranking were excluded from timing.

| N | Matrix MiB | Median ms | Mean ms | P95 ms |
|---:|---:|---:|---:|---:|
| 10 | 0.015 | 0.002100 | 0.002567 | 0.002515 |
| 100 | 0.146 | 0.004700 | 0.004705 | 0.004805 |
| 1,000 | 1.465 | 0.030300 | 0.030310 | 0.030600 |
| 5,000 | 7.324 | 0.200750 | 0.224474 | 0.404070 |
| 10,000 | 14.648 | 0.703000 | 0.737249 | 0.991525 |
| 50,000 | 73.242 | 4.471500 | 4.491035 | 4.754125 |
| 100,000 | 146.484 | 11.511500 | 11.663084 | 13.917150 |

The measured raw storage matches the theoretical formula in Section 8.2. At 100,000 requirements, combining mean query encoding from Experiment 1 with median matrix time yields an illustrative 24.181 ms, not an end-to-end measurement. O(Nd) arithmetic with fixed d is linear in N; wall-clock scaling need not be exactly proportional because of memory hierarchy and numerical library behavior. The benchmark does not measure semantic accuracy, SQLite overhead, sorting, full application latency or peak process memory. Results support exact dense similarity computation rather than adding an approximate nearest-neighbor index or vector database at this stage.

### 13.4 Experiment 3 — Bidirectional NLI

Model: `cross-encoder/nli-deberta-v3-small`. Labels read from configuration: 0 contradiction, 1 entailment, 2 neutral. Each call processes both orders of one requirement pair. The query and seven requirements are those of Experiment 1. Scores below are ordered (contradiction, entailment, neutral).

| ID | Existing → New | New → Existing | Pair time (ms) |
|---|---|---|---:|
| REQ-0001 | .0001, .9979, .0019 | .0002, .9932, .0066 | 99.076 |
| REQ-0002 | .0001, .9960, .0039 | .0001, .9863, .0136 | 100.916 |
| REQ-0003 | .9975, .0014, .0012 | .9983, .0007, .0010 | 115.430 |
| REQ-0004 | .0038, .0131, .9831 | .0002, .0012, .9985 | 100.537 |
| REQ-0005 | .0487, .0013, .9501 | .9935, .0007, .0058 | 104.254 |
| REQ-0006 | .0012, .0004, .9984 | .0076, .0001, .9924 | 208.723 |
| REQ-0007 | .0012, .0004, .9984 | .0035, .0001, .9965 | 102.557 |

Model loading: 2.302 s. Total pair inference: 831.493 ms; mean 118.785 ms; median 102.557 ms. Thirteen of fourteen directional predictions match the intended NLI labels. Six of seven pairs have identical argmax labels in both directions (directional agreement is not generally required for entailment). REQ-0005 is the key failure: distinct compatible behaviors were labeled neutral forward and contradiction reverse with a 0.9935 score. A high threshold alone would not solve this failure. Mixed contradiction/neutral should initially trigger uncertainty unless stronger, applicable evidence resolves it. Neutral is not proof of compatibility.

### 13.5 Experiment 4 — Batch inference

Small model, local-file-only loading, one warm-up input, three repetitions per configuration; seven short example requirements repeated to create candidate collections. Batch size counts directional inputs, so 20 candidates require 40 predictions.

| Candidates | Batch size | Median total ms | ms/candidate | Candidates/s |
|---:|---:|---:|---:|---:|
| 7 | 2 | 697.652 | 99.665 | 10.03 |
| 7 | 8 | 408.160 | 58.309 | 17.15 |
| 7 | 16 | 371.477 | 53.068 | 18.84 |
| 7 | 32 | 368.987 | 52.712 | 18.97 |
| 20 | 2 | 1881.944 | 94.097 | 10.63 |
| 20 | 8 | 1088.538 | 54.427 | 18.37 |
| 20 | 16 | 1006.274 | 50.314 | 19.88 |
| 20 | 32 | 1240.273 | 62.014 | 16.13 |
| 50 | 2 | 4597.524 | 91.950 | 10.88 |
| 50 | 8 | 2678.916 | 53.578 | 18.66 |
| 50 | 16 | 2282.495 | 45.650 | 21.91 |
| 50 | 32 | 2277.157 | 45.543 | 21.96 |

All reported argmax predictions agreed with batch size 2; maximum score difference was 0.00000012. Largest observed speedup was approximately 2.02× (50 candidates, batch size 32 versus 2). Batch size 16 is a preliminary configurable default: it was close to the best tested throughput for 7 and 50 candidates, and best for 20. Peak memory was not measured. At N=10,000 and illustrative k=20, the sum of measured component times is 12.6695 + 0.703 + 1006.274 = 1019.6465 ms, excluding ranking, storage, deterministic checks, startup and UI overhead. This is an estimate, not an end-to-end result. Neither k=20 nor a fixed candidate cutoff is approved. Successful local-file-only loading establishes cached model availability, not disconnected operation.

### 13.6 Experiments 5–6 — Edge cases and model comparison

Both models evaluated the same 18 pairs in both directions at batch size 16. C = contradiction, E = entailment, N = neutral; forward/reverse order. Original reference relationships are retained in the table. They represent the initial human interpretation, not necessarily a formal NLI gold label. Cases 2 and 6 now have a revised admission policy, discussed in Section 14.

| # | Existing requirement (abridged) | New requirement (abridged) | Original reference | Small | Base |
|---:|---|---|---|---|---|
| 1 | Exactly 10 simultaneous connections | Exactly 20 simultaneous connections | Conflict | C/C | C/C |
| 2 | Response time ≤ 100 ms | Response time ≤ 200 ms | Compatible | C/C | C/C |
| 3 | Response time ≤ 100 ms | Response time ≥ 200 ms | Conflict | C/C | C/C |
| 4 | Respond within 1 second | Respond within 1000 ms | Duplicate | C/C | N/C |
| 5 | Respond within 1 second | Take at least 2000 ms to respond | Conflict | C/C | C/C |
| 6 | Operating temperature 10–30°C | Operating temperature 20–40°C | Compatible | C/C | C/C |
| 7 | Operating temperature 10–20°C | Operating temperature 30–40°C | Conflict | C/C | C/C |
| 8 | Enable encryption in production | Disable encryption in debug | Compatible | N/N | C/N |
| 9 | Enable encryption in production | Disable encryption in production | Conflict | C/C | C/C |
| 10 | Administrators may delete records | Guests may not delete records | Compatible | N/N | N/N |
| 11 | No user may delete records | Administrators may delete records | Conflict | N/C | N/C |
| 12 | Log all errors | Log all network errors | Refinement | N/E | N/E |
| 13 | Display invalid-input error | Display error and write log entry | Refinement | N/E | N/E |
| 14 | Respond quickly | Respond within 100 ms | Uncertain | N/E | N/E |
| 15 | Port 8080 accepts connections | Port 8081 rejects connections | Compatible | C/C | C/C |
| 16 | Port 8080 accepts connections | Port 8080 rejects connections | Conflict | C/C | C/C |
| 17 | Terminate when user selects Exit | Selecting Exit closes application | Duplicate | E/E | E/E |
| 18 | Encrypt all network communications | Transmit network diagnostics in plaintext | Conflict | C/C | C/C |

Both models agreed on 16/18 pair patterns and 34/36 directional labels. Base did not fully correct any of the identified Small failures and introduced a new directional error in Case 8 (assuming mutually exclusive operating modes). Selected failure evidence:

| Case | Small forward/reverse relevant scores | Base forward/reverse relevant scores |
|---|---|---|
| 4 | C .9791 / C .9909 | N .4951 / C .9805 |
| 8 | N .9587 / N .9933 | C .9955 / N .9625 |
| 11 | N .9964 / C .9900 | N .9973 / C .9991 |
| 12 | N .9995 / E .9946 | N .9997 / E .9948 |
| 14 | N .9992 / E .9791 | N .9997 / E .9896 |
| 15 | C .9997 / C .9994 | C .9988 / C .9998 |

Case 12 reverses the intended entailment direction if network errors are a subset of errors. Case 14 imposes an unsupported interpretation of “quickly.” Cases 4 and 15 motivate unit normalization and technical scope checks. Case 11 shows that a mixed directional result can also represent a real conflict; uncertainty is not equivalent to a negative finding. Cases 2 and 6 demonstrate the distinction between logical and specification conflict rather than proving that the model recognized a possible update.

Base model weights downloaded: 738 MB. One reported inference run over 36 directional inputs took 1.467 s, 81.474 ms/candidate (approximately 12.27 candidates/s). Whether the optional warm-up was applied is unconfirmed. Small achieved 19.88 candidates/s for 20 repeated short pairs in Experiment 4; this is indicative, not a controlled same-input speed comparison. Before claiming a speedup or resource advantage, use identical inputs, warm-up, repetitions, thread settings and peak memory measurements. Model revisions and licensing/redistribution review remain outstanding. Small is the preliminary preferred model because Base did not demonstrate a meaningful quality advantage on these examples and indicative timing favors Small. This does not establish general superiority.

## 14. Revised numerical and specification consistency policy

### 14.1 Separate mathematical facts from admission policy

During review of Experiment 5 the developer identified an important distinction: two mathematically satisfiable constraints may still represent competing definitions of the same requirement. For example, a maximum response time of 100 ms followed by 200 ms may be an intended relaxation, not a second independent obligation. Similarly, intersecting 10–30°C with 20–40°C yields 20–30°C, which may not reflect the intended supported range. Do not silently replace, intersect or otherwise rewrite approved requirements.

Retain four top-level outcomes. Use internal finding reasons to distinguish logical conflict (no common solution) from specification conflict (different definitions of the same property and confirmed scope, potentially an intended update). Both block admission pending resolution. If comparability or intended scope is unclear, return UNCERTAIN rather than assert a conflict. The policy is conservative, not a theorem that unequal numerical constraints are contradictory. Explicit complementary bounds, distinct operating conditions, statistics, quantifiers and capability ranges may represent legitimate independent obligations. The detailed rule for distinguishing these from competing definitions remains to be validated.

The original labels for cases 2 and 6 remain recorded; the revised admission target is CONFLICT / possible specification update under the assumed same-property, same-scope interpretation. This is a post-experiment policy change, not evidence of improved model accuracy. No revised aggregate accuracy is claimed.

### 14.2 Proposed targeted analysis

Prototype independently of the application. A bounded extractor identifies the measured property, entity, scope/condition, operator, numeric value(s), unit and constraint type. Preserve original text and evidence spans. Distinguish identifiers (e.g., port 8080) from measured quantities. Normalize supported units using exact decimal/rational arithmetic where practical, and reject incompatible dimensions or unknown conversions. Handle inclusive/exclusive bounds explicitly, including equality and unbounded intervals; distinguish integer and continuous domains where relevant. Do not treat every number in a sentence as a bound. Abstain on unsupported compound constraints, ambiguous scopes, quantifiers or inconsistent extraction. Different identifiers alone do not prove compatibility.

For two reliably comparable constraints represented by allowed sets A and B:

- A = B: equivalent numerical constraint; DUPLICATE only if the complete obligations also match.
- A ∩ B = ∅: logical conflict under the same applicable scope.
- A ⊂ B or B ⊂ A: containment, not logical contradiction; detect possible competing specification definitions.
- Nonempty intersection without containment: partial overlap; possible specification conflict when the same definition is being changed.
- Different confirmed independent scopes: no conflict from this numerical comparison alone; other evidence may still block admission.

For closed intervals [a,b] and [c,d], intersection is [max(a,c), min(b,d)] when max(a,c) ≤ min(b,d). Strict endpoints require an additional inclusivity test when endpoints meet. These formulas apply only after validating the interpretation: e.g., a required operating capability over a range is not automatically the same as a constraint on a single observed temperature.

| Example | Mathematical relation | Proposed admission finding |
|---|---|---|
| ≤100 ms vs ≤200 ms | Containment | Specification conflict / possible update |
| ≤100 ms vs ≥200 ms | Disjoint | Logical conflict |
| ≤1 s vs ≤1000 ms | Equal after conversion | Duplicate if complete obligations equal |
| 10–30°C vs 20–40°C | Partial overlap under interval interpretation | Specification conflict / possible update |
| 10–20°C vs 30–40°C | Disjoint under interval interpretation | Logical conflict |
| “Quickly” vs ≤100 ms | Undefined comparison | Uncertain |
| Port 8080 accepts vs port 8081 rejects | Different entities | No local conflict if independent scope established |

Only a verified, applicable deterministic finding should override an inconsistent NLI judgment; otherwise retain the uncertainty and evidence. Numerical analysis must not suppress unrelated obligations elsewhere in the same pair. The production engine must distinguish unsupported extraction from a successful check. Do not expand into a general-purpose solver.

### 14.3 Implementation implications

The numerical and entity prototypes and exploratory evaluation have been completed (Sections 15–17). Preserve original results and labels. Correct complementary lower/upper bound handling during M2.4.3, without automatically accepting unrelated or compound obligations. Freeze the preliminary investigation and implement the infrastructure next. Fresh evaluation, candidate selection tuning and optional fine-tuning belong to M2.6 or normal integration/regression work, not another open-ended preimplementation phase.

### 14.4 M2.5 reminder

Add Edit and Remove action icons within the selected requirement row. Confirm removal, reanalyze edits excluding the original record, maintain embedding synchronization and stable non-reused IDs, and preserve version/provenance information. Design atomic replacement and invalidation of affected downstream artifacts. This is a deferred GUI and lifecycle requirement, not authorization to implement it now. Review the previously deferred asynchronous regression test improvements during M2.4 (controlled worker synchronization and modal-dialog mocking).

## 15. Experiments 7–8 — Deterministic reasoning prototypes

All work remained in `AI_Experiments`, not the application repository. The goal was complementary, bounded engineering logic rather than a general-purpose semantic parser or a replacement for NLI.

### 15.1 Experiment 7 — Numerical reasoning

| Step | Modules / approach | Reported result |
|---|---|---|
| 7.1 | `numerical_analysis.py`: validated intervals, strict/inclusive endpoints, subset/intersection relationships | 12/12 tests |
| 7.2 | `unit_normalization.py`: exact Fraction-based conversion, dimensions, time, storage, frequency, absolute temperature, percent and counts | 20/20 |
| 7.3 | `constraint_extraction.py`: bounded operator/range grammar and normalized values, source spans | 16/16 |
| 7.4 | `scope_analysis.py`: deterministic masking, dimension and identifier checks, exact context comparison | 12/12 |
| 7.5 | `numerical_consistency.py`: comparable constraint → interval relation → admission finding | 18/18 |
| 7.5.1–2 | Robustness probes and targeted corrections; `test_numerical_robustness.py` | 15/15 |
| | Total across the six suites | 93/93 |

These are developer-reported passing test cases across separate runs, not an independently executed test suite or evidence of unrestricted natural-language extraction. The interval representation supports EQUAL, SUBSET, SUPERSET, OVERLAPPING and DISJOINT. Unit normalization preserves case-sensitive symbols and uses rational conversion, including affine conversion for absolute temperatures. Extraction supports bounded comparisons and ranges, comma-separated and scientific notation, and rejects several unsupported forms. Scope comparison is deliberately conservative: one constraint per text, matching masked context and compatible dimensions, with identifier checks. Different identifiers or dimensions alone do not prove whole-requirement compatibility.

Experiment 7.4.1 compared embeddings of original and constraint-masked texts on 12 development examples. Masking did not separate matching from different contexts reliably: port 8080 vs 8081 increased from 0.8742 to 0.9163, unrelated time vs memory from 0.2938 to 0.6611, and paraphrased same-property context decreased from 0.7652 to 0.7450. Reject a second masked-embedding matrix as a scope classifier; keep deterministic masking for narrow exact-context checks.

Robustness probes identified partial parsing of scientific/comma numbers, unsupported units and compound rates, incorrect absolute-temperature conversion of temperature differences, negated inequalities, fractional counts, alternatives and exclusive ranges. Targeted corrections reject these supported failure patterns or parse them correctly. A range-normalization indentation defect was corrected and regression suites rerun. Remaining limitations include incomplete grammar, implicit quantifiers, compound clauses, capability versus scalar ranges, discrete domains, physical limits and unsupported expressions that may escape detection. Bound resource use for extreme numeric inputs and avoid silent partial extraction during integration.

The prototype numerical findings are EQUIVALENT, LOGICAL_CONFLICT, SPECIFICATION_CONFLICT, NOT_COMPARABLE, UNCERTAIN and NOT_APPLICABLE. It overrides NLI only for decisive equivalence/conflict in the experimental pipeline. It currently misclassifies complementary bounds as competing definitions; Section 16 quantifies this flaw.

### 15.2 Experiment 8 — Technical entities

`entity_analysis.py` extracts port/channel/interface/message-ID references, masks identifier spans and detects selected scope-restriction words (12/12 tests). `entity_consistency.py` uses narrow full-match templates for accept/reject connections, enable/disable channels or interfaces, and process/discard message IDs (22/22 tests). Same entity and opposing behavior gives conflict; same entity and same behavior gives equivalence; distinct supported local entities give compatibility under the independence assumption. Global restrictions, multiple entities, conditional or compound obligations, invalid identifiers and unsupported wording abstain.

Total deterministic tests reported passing: 127 (93 numerical + 34 entity), across separate suite runs. These tests are not the main project's regression suite. The behavior templates are proof-of-concept rules, not a general ontology. Do not expand a dictionary of opposing verbs for every application. Retain identifier evidence and bounded rules only with explicit applicability checks; entity independence can fail when resources or scopes interact.

### 15.3 Experiments 7.6 and 8.3 — Hybrid development evaluation

`hybrid_analysis.py` combines the bidirectional NLI classification with decisive numerical findings. `hybrid_analysis_v2.py` adds the narrow entity analyzer. Experimental precedence: numerical > entity > NLI. Evaluation scripts reused the recorded Small directional labels for 18 development examples; some wording was reconstructed, so these results are exploratory rather than fresh inference. Cases 2 and 6 use the revised specification-conflict policy; refinements 12 and 13 use UNCERTAIN.

| Configuration | Correct | Accuracy |
|---|---:|---:|
| NLI-only | 15/18 | 83.3% |
| Numerical hybrid | 16/18 | 88.9% |
| Extended hybrid | 17/18 | 94.4% |

Numerical coverage: 6/18, 6/6 correct when decisive; corrected the equivalent-time-unit error. Entity coverage: 2/18, 2/2 correct; corrected the distinct-port error. No new classification errors were introduced on this development set. The remaining error (general prohibition vs specific permission) was classified UNCERTAIN rather than CONFLICT, but still blocked. Under the experimental admit-only-compatible policy, extended hybrid had 18/18 correct admission decisions. Do not extrapolate from these development examples.

## 16. Experiment 9 — Larger pairwise evaluation and final initial model selection

### 16.1 Dataset and environment

`evaluation_dataset.json` contains 100 synthetic requirement pairs with preassigned expected labels and rationales. SHA-256 recorded in both evaluation outputs: `21e6bec3b71acee07cf5d3b87da6942a69391ff17e03197b6864b6be90f82b5a`. Label distribution: 26 duplicate, 31 conflict, 28 compatible, 15 uncertain. The synthetic labels are provisional; independent human review is not confirmed. The dataset was held out from initial algorithm development, but its subsequent use for threshold/model selection means it is no longer an untouched final test set.

Both evaluation runs report Python 3.12.10, Windows 10 build 19045, Intel64 Family 6 Model 158 Stepping 9, PyTorch 2.15.0+cpu, Sentence Transformers 6.3.0, NumPy 2.5.5, four PyTorch threads, batch size 16 and max input length 512. Fresh inference on 200 directional inputs, warm-up, local-file-only loading and input length checks were used. Exact model revision was null in both outputs. Full disconnected operation, peak RAM and macOS remain unverified. Measurements are single runs, not latency distributions.

### 16.2 Experiments 9.2 and 9.4 — Model and hybrid comparison

Results from `evaluation_results.json` (Small) and `evaluation_results_base.json` (Base). Admission metrics simulate admitting only COMPATIBLE; they do not imply that actual automatic admission is enabled.

| Model / configuration | Accuracy | Macro F1 | Admission accuracy | False accept | False block | Missed conflict labels | False conflict labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small / NLI | 58% | 0.5491 | 75% | 2 | 23 | 4 | 26 |
| Small / Numerical | 63% | 0.5938 | 75% | 2 | 23 | 3 | 23 |
| Small / Extended | 67% | 0.6464 | 78% | 2 | 20 | 2 | 22 |
| Base / NLI | 61% | 0.5851 | 72% | 6 | 22 | 1 | 25 |
| Base / Numerical | 65% | 0.6238 | 73% | 5 | 22 | 0 | 24 |
| Base / Extended | 68% | 0.6606 | 76% | 5 | 19 | 0 | 21 |

Small extended hybrid corrected nine NLI errors (five numerical, four entity) and introduced no new incorrect classifications; Base corrected seven (four numerical, three entity), also with no new classification errors. Numerical coverage for both models was 11/100 with 9/11 correct; entity coverage was 4/100 with 4/4 correct. A wrong deterministic result can leave an already incorrect baseline prediction incorrect, so zero introduced errors does not mean zero deterministic errors.

EVAL-052 (buffer occupancy at least 10% and at most 80%) and EVAL-058 (queue at least 2 and at most 12 messages) expose the same complementary-bound policy flaw. Correct the policy when both bounds apply to the same property/scope and are genuinely complementary; do not use every unequal intersecting interval as a specification conflict.

Small extended hybrid falsely admitted EVAL-073 (duplicate modified-flag reset after successful save) and EVAL-094 (ambiguous priority policy). Neither extended hybrid admitted an expected conflict on this dataset. Small blocked two conflict cases as uncertain; Base classified all 31 correctly. Small false acceptance rate was 2/72 = 2.8%, Base 5/72 = 6.9%; false blocking rates were 20/28 = 71.4% and 19/28 = 67.9%. Blocking recall was 70/72 and 67/72, respectively.

| Category | N | Small NLI | Small extended | Base NLI | Base extended |
|---|---:|---:|---:|---:|---:|
| ambiguity | 5 | 4 | 4 | 3 | 3 |
| complex unsupported | 5 | 1 | 1 | 2 | 2 |
| conditional temporal | 10 | 6 | 6 | 7 | 7 |
| independent compatibility | 15 | 1 | 1 | 1 | 1 |
| numerical | 15 | 6 | 11 | 7 | 11 |
| quantifiers scope | 5 | 4 | 4 | 5 | 5 |
| refinement | 5 | 4 | 4 | 4 | 4 |
| semantic contradiction | 15 | 14 | 14 | 15 | 15 |
| semantic equivalence | 15 | 13 | 13 | 12 | 12 |
| technical entities | 10 | 5 | 9 | 5 | 8 |

Both models recognized only 1/15 independent-compatibility examples. This is a central limitation: NLI often interprets independent obligations as contradictions, including high-scoring contradictions. Increasing confidence thresholds alone is not a demonstrated solution. The hybrid components improved their intended categories without solving general scope understanding.

| Timing (single run) | Small | Base |
|---|---:|---:|
| Model loading (s) | 2.1525 | 2.2305 |
| 100 bidirectional pairs, NLI (s) | 5.6144 | 8.5123 |
| NLI ms/pair | 56.1436 | 85.1230 |
| Combined hybrid analysis ms/pair | 2.1422 | 0.5598 |

The hybrid timing difference is not evidence of a model-dependent deterministic speedup; repeated measurements would be necessary. Small's observed inference latency was approximately 34% lower. Base gains one percentage point of extended classification accuracy but has worse admission accuracy and more false acceptances. Select **DeBERTa-v3-small** for initial implementation and retain MiniLM for relevance ranking. This is a bounded engineering decision, not a general model-superiority claim. No further preliminary model search or fine-tuning is required before implementation.

### 16.3 Experiment 9.3 — Relevance filtering

`relevance_results.json` reuses Small's predictions and measures MiniLM cosine similarity for all 100 pairs. It simulates assigning COMPATIBLE to pairs below each threshold; the production design must instead identify skipped pairs as unexamined.

| Expected relationship | Count | Min | Mean | Max |
|---|---:|---:|---:|---:|
| compatible | 28 | 0.1940 | 0.6574 | 0.9243 |
| conflict | 31 | 0.5444 | 0.8665 | 0.9849 |
| duplicate | 26 | 0.7549 | 0.8474 | 0.9519 |
| uncertain | 15 | 0.6472 | 0.8268 | 0.9488 |


| Threshold | Filtered | Accuracy | Admission accuracy | False accept | False block | Lost conflict / duplicate / uncertain |
|---:|---:|---:|---:|---:|---:|---|
| 0.00 | 0 | 67% | 78% | 2 | 20 | 0 / 0 / 0 |
| 0.10 | 0 | 67% | 78% | 2 | 20 | 0 / 0 / 0 |
| 0.20 | 1 | 68% | 79% | 2 | 19 | 0 / 0 / 0 |
| 0.25 | 2 | 69% | 80% | 2 | 18 | 0 / 0 / 0 |
| 0.30 | 2 | 69% | 80% | 2 | 18 | 0 / 0 / 0 |
| 0.35 | 2 | 69% | 80% | 2 | 18 | 0 / 0 / 0 |
| 0.40 | 2 | 69% | 80% | 2 | 18 | 0 / 0 / 0 |
| 0.45 | 3 | 70% | 81% | 2 | 17 | 0 / 0 / 0 |
| 0.50 | 3 | 70% | 81% | 2 | 17 | 0 / 0 / 0 |
| 0.55 | 5 | 70% | 80% | 3 | 17 | 1 / 0 / 0 |
| 0.60 | 12 | 76% | 86% | 3 | 11 | 1 / 0 / 0 |
| 0.65 | 14 | 76% | 86% | 4 | 10 | 1 / 0 / 1 |
| 0.70 | 22 | 76% | 85% | 7 | 8 | 3 / 0 / 2 |
| 0.75 | 27 | 78% | 86% | 8 | 6 | 3 / 0 / 4 |
| 0.80 | 39 | 70% | 75% | 19 | 6 | 5 / 7 / 6 |
| 0.85 | 55 | 60% | 63% | 33 | 4 | 11 / 13 / 8 |
| 0.90 | 70 | 52% | 55% | 44 | 1 | 15 / 19 / 10 |

At 0.5, classification accuracy increased from 67% to 70% and admission accuracy from 78% to 81%; all 72 expected blocking pairs remained candidates, but the two baseline false admissions persisted. At 0.6 a true conflict was skipped: EVAL-082, “No archived record may be modified” vs “Archived records belonging to supervisors may be modified,” similarity 0.5444. Its original UNCERTAIN classification blocked admission; filtering converted it into a false admission. At 0.75 classification accuracy peaked at 78% among tested thresholds, but eight false admissions occurred. Do not optimize accuracy at the expense of review safety.

Model load 1.0118 s; encoding 200 texts 0.8733 s (batch average 4.366 ms/text); 100 vector dot products 0.2579 ms total. These are batch measurements, not single-query or end-to-end application latency. Similarity distributions overlap; the 0.5 threshold is a provisional comparison mode, not a validated production cutoff. The sweep did not measure top-k recall across a complete repository or actual inference savings.

## 17. Calculator repository benchmark — Practical smoke test

### 17.1 Method and approved baseline

`calculator_benchmark.py` evaluates 18 proposals independently against a fixed, manually approved repository of ten requirements. It uses cached MiniLM embeddings, DeBERTa-small bidirectional inference, the extended hybrid and repository-level priority CONFLICT > UNCERTAIN > DUPLICATE > COMPATIBLE. Exact matches have a blocking shortcut. Two configurations reuse predictions: exhaustive and simulated threshold 0.5. Results are in `calculator_results.json`. No actual calculator execution, GUI, SQLite persistence or sequential admission was tested. Expected labels and relevant IDs are synthetic developer/assistant-authored references.

Baseline requirements (full text):

- **R01:** When both input text boxes contain valid numbers and the user presses the + button, the calculator shall display their sum in the result field.

- **R02:** When both input text boxes contain valid numbers and the user presses the - button, the calculator shall display the first number minus the second in the result field.

- **R03:** When both input text boxes contain valid numbers and the user presses the * button, the calculator shall display their product in the result field.

- **R04:** When both input text boxes contain valid numbers, the second number is nonzero and the user presses the / button, the calculator shall display the first number divided by the second in the result field.

- **R05:** When the user presses the / button with valid numeric inputs and a zero second operand, the calculator shall display a division-by-zero error instead of a numeric result.

- **R06:** When an arithmetic button is pressed and either input is not a valid number, the calculator shall display an invalid-input error instead of a numeric result.

- **R07:** Pressing Clear shall empty both input text boxes and the result field.

- **R08:** The result field shall be read-only.

- **R09:** The result display update time shall not exceed 200 ms after a valid arithmetic button press.

- **R10:** When the calculator opens, both input text boxes shall be empty.

### 17.2 Results

| Proposal | Requirement text | Expected | Exhaustive | Filtered 0.5 | Expected related IDs |
|---|---|---|---|---|---|
| C01 | When valid numbers are entered in both text boxes, pressing + must show their total in the result field. | duplicate | conflict | conflict | R01 |
| C02 | When both input text boxes contain valid numbers and the user presses the + button, the calculator shall display their product in the result field instead of their sum. | conflict | conflict | conflict | R01 |
| C03 | When both input text boxes contain valid numbers and the user presses the - button, the calculator shall display the second number minus the first in the result field instead of the first minus the second. | conflict | conflict | conflict | R02 |
| C04 | Pressing the multiplication button with two valid numeric inputs shall show their product in the result field. | duplicate | conflict | conflict | R03 |
| C05 | When the user presses the / button with valid numeric inputs and a zero second operand, the calculator shall display the numeric result zero rather than an error. | conflict | conflict | conflict | R05 |
| C06 | Pressing Clear must leave both input text boxes unchanged. | conflict | conflict | conflict | R07 |
| C07 | The user shall be able to type directly into the result field. | conflict | conflict | conflict | R08 |
| C08 | The result display update time shall not exceed 0.2 seconds after a valid arithmetic button press. | duplicate | uncertain | uncertain | R09 |
| C09 | The result display update time shall not exceed 500 ms after a valid arithmetic button press. | conflict | conflict | conflict | R09 |
| C10 | The calculator window shall have the title Simple Calculator. | compatible | uncertain | uncertain | — |
| C11 | The calculator shall provide a dark theme option. | compatible | conflict | compatible | — |
| C12 | Pressing Clear shall also remove any visible error message. | compatible | uncertain | compatible | — |
| C13 | The application shall write every invalid-input error to a log file. | compatible | conflict | compatible | — |
| C14 | Each arithmetic button shall have an accessible name for screen readers. | compatible | conflict | compatible | — |
| C15 | The calculator shall update the result quickly after a valid arithmetic button press. | uncertain | conflict | uncertain | R09 |
| C16 | When both input text boxes contain valid numbers and the user presses the + button, the calculator shall display their sum in the result field and append it to a history file. | uncertain | conflict | conflict | R01 |
| C17 | Pressing Clear shall empty both input text boxes and the result field. | duplicate | duplicate | duplicate | R07 |
| C18 | When the calculator opens, both input text boxes shall contain the number zero instead of being empty. | conflict | conflict | conflict | R10 |
| Metric | Exhaustive | Filtered 0.5 |
|---|---:|---:|
| Correct four-class classifications | 8/18 (44.4%) | 13/18 (72.2%) |
| Correct admit-or-block decisions | 13/18 (72.2%) | 17/18 (94.4%) |
| Blocking recall | 13/13 (100%) | 13/13 (100%) |
| False acceptance | 0/13 | 0/13 |
| Actual conflicts admitted | 0/7 | 0/7 |
| False blocking | 5/5 (100%) | 1/5 (20%) |
| Compatible proposals correctly admitted (simulation) | 0/5 | 4/5 |

All manually identified relevant IDs were retained at 0.5. The output contains 180 recorded comparisons, 70 of which have similarity ≥ 0.5 (including the exact-match comparison). This is not a measured runtime reduction. Filtered classification by class: conflict 7/7, compatible 4/5, duplicate 1/4, uncertain 1/2. These counts describe this small fixed repository only.

### 17.3 Findings and implications

C01 (addition paraphrase): R01 was ranked first (0.8733) and correctly classified DUPLICATE by NLI. However, R04 (division, 0.7128), R02 (subtraction, 0.7052) and R03 (multiplication, 0.7020) were incorrectly classified CONFLICT. Aggregation masked the correct duplicate. C04 similarly detected its multiplication duplicate but was aggregated as conflict. C08 correctly identified equivalent timing (R09, similarity 0.9632, numerical DUPLICATE), but R06's uncertain result (0.5988) masked it. C15's expected relevant timing pair R09 was incorrectly classified compatible, despite the overall uncertain headline being correct because of other comparisons. Therefore correct aggregate labels do not establish correct evidence localization.

The developer clarified that a duplicate flagged as a conflict still serves the primary admission objective: it should not enter the repository without attention. This is a true positive for review detection and a false conflict classification. Conversely a compatible proposal flagged as conflict or uncertain is genuinely unnecessary review. Preserve detailed findings rather than dropping them or changing priority solely to improve headline accuracy. A review-required headline with grouped evidence addresses the user experience while retaining safety. The filtered benchmark flagged all 13 expected blocking proposals and unnecessarily blocked one compatible proposal (C10). This is promising but not sufficient to guarantee general admission safety.

The model confuses behavioral scope (different button triggers, valid versus invalid input) even when retrieval ranks the correct obligation first. Structured trigger/condition/action/output representation may eventually be shared with the Test Understanding Agent; do not introduce a calculator-specific parser or claim general scope extraction exists. The calculator should remain a regression fixture and can later become an actual correct/faulty application for the full test-generation and external-validation pipeline. That later work is not part of M2.4.1.

## 18. Implementation handoff — Close M2.4.1

The preliminary investigation is complete. Resume main application development, rather than adding open-ended experiments. The Requirement Consistency Agent is a supporting component; prioritize reaching the Test Understanding Agent and runtime validation pipeline.

- M2.4.2: implement model management, project-specific persistent embedding cache, SQLite schema migration, normalized matrix with stable row-to-ID mapping, exact dense ranking, stale cache detection, invalidation and rebuild. Ensure atomic storage/cache updates, error handling, project isolation and tests with fake encoders where appropriate. Do not integrate NLI or change admission behavior in this milestone. Decide dependency packaging, pinned revision and legacy cache population before merging. No model weights in Git.
- M2.4.3: integrate batch bidirectional NLI and bounded numerical/entity evidence. Correct complementary bounds, preserve unsupported/incomplete analysis states, define result contracts and separate admission recommendation from relationship findings. Do not silently use skipped candidates as compatible. Use exhaustive comparisons initially for small repositories; expose experimental candidate filtering with explicit coverage. Add regression tests, including calculator examples, but do not tune repeatedly against them and call the result independent evaluation.
- M2.4.4: wire the engine to the asynchronous application workflow, preserve draft and project snapshot, show grouped evidence and scope, distinguish technical failure from semantic findings and successful persistence. Confirm explicit approval and false-finding resolution policy before implementation. No automatic semantic admission until independently validated and approved.
- M2.5: selected-row Edit/Remove icons, confirmation, reanalysis excluding edited record, stable IDs, transactionality, version/provenance and downstream artifact invalidation. Maintain the reminder in Section 14.4.
- M2.6: evaluate integrated implementation on fresh reviewed examples and realistic repositories; measure retrieval recall, admission safety, false blocking, explanation relevance, latency and resource use. Consider targeted fixes or fine-tuning only when justified.

Retain raw results and scripts (`evaluation_dataset.json`, `independent_evaluation.py`, `evaluation_results.json`, `relevance_evaluation.py`, `relevance_results.json`, `independent_evaluation_base.py`, `evaluation_results_base.json`, `calculator_benchmark.py`, `calculator_results.json`, and numerical/entity prototypes and tests). Preserve original labels, model outputs and experimental decisions. The developer ran the experiments; this document consolidates reported results and inspected JSON artifacts, not independently rerun model inference. No application code or other project documents are changed by this revision. Update the roadmap, architectural decision log and Copilot instructions consistently when authorizing the relevant milestones. Known deferred asynchronous test fixes and full offline verification remain open.

## References

Technical documentation consulted 4 December 2026. These references establish model capabilities and implementation patterns; they do not establish accuracy on software requirements.

1. Sentence Transformers, [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
2. Sentence Transformers, [Retrieve & Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html) and [CrossEncoder API](https://www.sbert.net/docs/package_reference/cross_encoder/model.html).
3. Cross-Encoder, [NLI DeBERTa-v3-small model card](https://huggingface.co/cross-encoder/nli-deberta-v3-small) and [model configuration](https://huggingface.co/cross-encoder/nli-deberta-v3-small/blob/main/config.json).
4. Hugging Face Transformers, [Installation and offline mode](https://huggingface.co/docs/transformers/installation).
5. Cross-Encoder, [NLI DeBERTa-v3-base model card](https://huggingface.co/cross-encoder/nli-deberta-v3-base) (model identifier used in Experiment 6).

---

**Maintenance rule:** Update this document as decisions are approved and experiments are completed. Clearly separate agreed design, candidate ideas, implemented behavior and measured results. Keep the overarching architecture, decisions and roadmap consistent without duplicating every technical derivation across multiple files.
