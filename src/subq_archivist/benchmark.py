"""CodeRAG/RepoQA-style benchmark runner.

The benchmark compares a whole-repository, AST-stripped full-context prompt with a
classic chunked BM25 retrieval baseline. It is deliberately dependency-free: BM25,
chunking, answer scoring, and report generation run locally, while the model calls
reuse the strict :class:`~subq_archivist.subq_client.SubQClient` implementation.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

from .cache_optimizer import build_context_payload
from .indexer import atomic_write_json, build_or_sync_index_with_state, materialize_file_slots
from .models import (
    BenchmarkAnswerResult,
    BenchmarkCase,
    BenchmarkMethodResult,
    BenchmarkQuestionResult,
    BenchmarkReport,
)
from .subq_client import DEFAULT_MODEL, SubQClient, SubQResponse
from .tokenizer import DEFAULT_SOFT_BUDGET, count_tokens, total_cost_usd

FULL_CONTEXT_METHOD = "full_context_ast"
BM25_RAG_METHOD = "bm25_chunked_rag"

_WORD_RE = re.compile(r"[A-Za-z]+|\d+", re.UNICODE)
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


@dataclass(slots=True, frozen=True)
class SourceChunk:
    """One retrievable chunk of AST-stripped source."""

    path: str
    index: int
    content: str
    start_line: int
    end_line: int
    tokens: int

    @property
    def key(self) -> str:
        return f"{self.path}#{self.index}"


def lexical_tokens(text: str) -> list[str]:
    """Tokenize code text for BM25, splitting snake/camel-case identifiers."""

    pieces: list[str] = []
    for part in re.split(r"[^A-Za-z0-9]+", text):
        if not part:
            continue
        for snake_part in part.split("_"):
            if not snake_part:
                continue
            pieces.extend(_CAMEL_RE.sub(" ", snake_part).split())
    terms: list[str] = []
    for piece in pieces:
        terms.extend(match.group(0).lower() for match in _WORD_RE.finditer(piece))
    return terms


class BM25Index:
    """Small exact Okapi-BM25 implementation over source chunks."""

    def __init__(self, chunks: Sequence[SourceChunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = float(k1)
        self.b = float(b)
        self.document_terms = [lexical_tokens(chunk.content + "\n" + chunk.path) for chunk in self.chunks]
        self.document_lengths = [len(terms) for terms in self.document_terms]
        self.average_length = sum(self.document_lengths) / len(self.document_lengths) if self.document_lengths else 0.0
        document_frequency: Counter[str] = Counter()
        self.term_frequencies: list[Counter[str]] = []
        for terms in self.document_terms:
            counts = Counter(terms)
            self.term_frequencies.append(counts)
            document_frequency.update(counts.keys())
        self.document_frequency = document_frequency

    def idf(self, term: str) -> float:
        document_count = len(self.chunks)
        frequency = self.document_frequency.get(term, 0)
        if document_count == 0 or frequency == 0:
            return 0.0
        # Robertson/Walker non-negative idf form.
        return math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))

    def score(self, query: str, chunk_index: int) -> float:
        if chunk_index < 0 or chunk_index >= len(self.chunks):
            return 0.0
        length = self.document_lengths[chunk_index]
        denominator_norm = self.k1 * (1.0 - self.b + self.b * (length / self.average_length if self.average_length else 0.0))
        score = 0.0
        for term in set(lexical_tokens(query)):
            frequency = self.term_frequencies[chunk_index].get(term, 0)
            if frequency <= 0:
                continue
            score += self.idf(term) * (frequency * (self.k1 + 1.0)) / (frequency + denominator_norm)
        return score

    def search(self, query: str, top_k: int = 5) -> list[tuple[SourceChunk, float]]:
        """Return the highest-scoring chunks in deterministic score/path order."""

        if top_k <= 0 or not self.chunks:
            return []
        scored = [(index, self.score(query, index)) for index in range(len(self.chunks))]
        scored.sort(key=lambda item: (-item[1], self.chunks[item[0]].path, self.chunks[item[0]].index))
        return [(self.chunks[index], score) for index, score in scored[: min(top_k, len(scored))]]


def chunk_text_by_tokens(text: str, *, max_tokens: int = 512, overlap_tokens: int = 64) -> list[tuple[str, int, int]]:
    """Split text into token-bounded chunks with honest physical line provenance.

    Ordinary lines remain intact. A single over-budget logical line is split into
    exact contiguous fragments; every fragment keeps that physical line number and
    no synthetic newline is inserted inside it. Overlap is then applied in complete
    line/fragment units so chunk boundaries never mutate source bytes.
    """

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    overlap_tokens = max(0, min(overlap_tokens, max_tokens - 1 if max_tokens > 1 else 0))
    if not text:
        return []

    segments: list[tuple[str, int, int]] = []  # content, physical line, token count
    physical_lines = text.splitlines(keepends=True)
    for line_number, raw_line in enumerate(physical_lines, start=1):
        if raw_line.endswith("\r\n"):
            body, ending = raw_line[:-2], "\r\n"
        elif raw_line.endswith(("\n", "\r")):
            body, ending = raw_line[:-1], raw_line[-1]
        else:
            body, ending = raw_line, ""
        line_tokens = count_tokens(raw_line)
        if line_tokens <= max_tokens:
            segments.append((raw_line, line_number, line_tokens))
            continue

        # One token can be as small as one character in the worst case, so use
        # max_tokens as the initial character width and halve defensively until
        # every fragment really fits the token budget.
        width = max(1, max_tokens)
        offset = 0
        while offset < len(body):
            piece_width = min(width, len(body) - offset)
            while piece_width > 1:
                candidate_end = offset + piece_width
                candidate = body[offset:candidate_end] + (ending if candidate_end >= len(body) else "")
                if count_tokens(candidate) <= max_tokens:
                    break
                piece_width //= 2
            piece_end = offset + piece_width
            is_final = piece_end >= len(body)
            piece = body[offset:piece_end] + (ending if is_final else "")
            piece_tokens = count_tokens(piece)
            if piece_tokens > max_tokens and len(piece) == 1:
                # A single indivisible source character exceeding the budget is
                # pathological for o200k but retaining it is better than dropping data.
                piece_tokens = max_tokens
            segments.append((piece, line_number, piece_tokens))
            offset = piece_end

    chunks: list[tuple[str, int, int]] = []
    current: list[tuple[str, int, int]] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if not current:
            return
        content = "".join(segment for segment, _line, _tokens in current)
        chunks.append((content, current[0][1], current[-1][1]))

    for segment, line_number, token_count in segments:
        if current and current_tokens + token_count > max_tokens:
            flush()
            overlap: list[tuple[str, int, int]] = []
            overlap_cost = 0
            if overlap_tokens:
                for prior in reversed(current):
                    prior_cost = prior[2]
                    if overlap_cost + prior_cost > overlap_tokens:
                        break
                    overlap.insert(0, prior)
                    overlap_cost += prior_cost
            current = overlap
            current_tokens = overlap_cost
        current.append((segment, line_number, token_count))
        current_tokens += token_count
    flush()
    return chunks


def chunks_from_file_slots(slots: dict[str, Any], *, chunk_tokens: int = 512, overlap_tokens: int = 64) -> list[SourceChunk]:
    """Create BM25 retrieval chunks from stripped source blobs."""

    chunks: list[SourceChunk] = []
    for path in sorted(slots):
        content = getattr(slots[path], "content", "") or ""
        for index, (piece, start_line, end_line) in enumerate(
            chunk_text_by_tokens(content, max_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
        ):
            chunks.append(
                SourceChunk(
                    path=path,
                    index=index,
                    content=piece,
                    start_line=start_line,
                    end_line=end_line,
                    tokens=count_tokens(piece),
                )
            )
    return chunks


def normalize_answer(text: str) -> str:
    """Lowercase alphanumeric whitespace-normalized answer text."""

    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def answer_token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 commonly used by QA benchmarks."""

    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return 1.0 if predicted == expected else 0.0
    predicted_counts = Counter(predicted)
    expected_counts = Counter(expected)
    overlap = sum((predicted_counts & expected_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def score_answer(prediction: str, reference: str | None, *, f1_threshold: float = 0.5) -> bool | None:
    """Judge correctness by exact/contained normalized answer or token F1.

    ``None`` means the case has no reference answer and is excluded from accuracy.
    """

    if reference is None or not reference.strip():
        return None
    if not prediction.strip():
        return False
    predicted = normalize_answer(prediction)
    expected = normalize_answer(reference)
    if predicted == expected or (expected and expected in predicted):
        return True
    return answer_token_f1(prediction, reference) >= f1_threshold


def load_benchmark_cases(path: str | Path) -> list[BenchmarkCase]:
    """Load benchmark cases from JSON.

    Accepted shapes are either a list or an object with ``cases``/``questions``.
    Common aliases are recognized: ``answer``, ``expected``, ``expected_answer``,
    ``reference``, ``relevant_files``, ``files``, and ``ground_truth_files``.
    """

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("cases") or payload.get("questions") or payload.get("benchmarks")
    else:
        rows = payload
    if not isinstance(rows, list):
        raise ValueError(f"benchmark dataset {source} must be a list or contain a cases/questions list")
    cases: list[BenchmarkCase] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"benchmark case #{index + 1} is not an object")
        question = row.get("question") or row.get("query") or row.get("prompt")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"benchmark case #{index + 1} is missing a question")
        expected = row.get("expected_answer", row.get("expected", row.get("answer", row.get("reference"))))
        if expected is not None and not isinstance(expected, str):
            expected = json.dumps(expected, ensure_ascii=False, sort_keys=True)
        files = row.get("relevant_files", row.get("files", row.get("ground_truth_files", [])))
        if isinstance(files, str):
            files = [files]
        if not isinstance(files, list):
            files = []
        identifier = row.get("id") or row.get("name") or f"case-{index + 1}"
        metadata = {key: value for key, value in row.items() if key not in {
            "id", "name", "question", "query", "prompt", "expected_answer", "expected", "answer", "reference",
            "relevant_files", "files", "ground_truth_files",
        }}
        cases.append(
            BenchmarkCase(
                id=str(identifier),
                question=question,
                expected_answer=expected,
                relevant_files=[str(item) for item in files],
                metadata=metadata,
            )
        )
    return cases


def render_rag_context(retrieved: Sequence[tuple[SourceChunk, float] | SourceChunk]) -> str:
    """Render retrieved chunks in a deterministic chunked-RAG prompt format."""

    pieces: list[str] = []
    for item in retrieved:
        chunk = item[0] if isinstance(item, tuple) else item
        pieces.append(
            f"=== CHUNK: {chunk.path} lines {chunk.start_line}-{chunk.end_line} ===\n"
            f"{chunk.content if chunk.content.endswith(chr(10)) else chunk.content + chr(10)}"
        )
    return "".join(pieces)


def full_context_question_prompt(context: str, question: str) -> str:
    return (
        context
        + "=== END REPOSITORY CONTEXT ===\n\n"
        "You are answering a repository benchmark question. Use the complete AST-stripped source context "
        "above as the source of truth and answer concisely.\n\n"
        "=== QUESTION ===\n"
        f"{question}\n"
    )


def rag_question_prompt(context: str, question: str) -> str:
    return (
        context
        + "=== END RETRIEVED CONTEXT ===\n\n"
        "You are answering a repository benchmark question using only the retrieved code chunks above. "
        "Answer concisely; if the chunks are insufficient, say so.\n\n"
        "=== QUESTION ===\n"
        f"{question}\n"
    )


def _empty_response() -> SubQResponse:
    return SubQResponse(text="")


def _call_model(
    client: SubQClient,
    prompt: str,
    *,
    endpoint: Literal["responses", "chat"],
    effort: str,
) -> SubQResponse:
    if endpoint == "responses":
        # Isolated calls make cross-question prefix caching visible in the API's
        # cache telemetry without conflating it with conversational state.
        return client.create_response(prompt, effort=effort, use_session=False)
    return client.create_chat_completion([{"role": "user", "content": prompt}], effort=effort)


def _answer_result(
    method: str,
    response: SubQResponse,
    reference: str | None,
    *,
    estimated_prompt_tokens: int,
    error: str | None = None,
) -> BenchmarkAnswerResult:
    input_tokens = response.input_tokens or response.prompt_tokens or estimated_prompt_tokens
    output_tokens = response.output_tokens or response.completion_tokens
    return BenchmarkAnswerResult(
        method=method,
        answer=response.text,
        correct=(score_answer(response.text, reference) if error is None else (False if reference and reference.strip() else None)),
        prompt_tokens=input_tokens,
        cached_tokens=response.cached_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=response.reasoning_tokens,
        latency_ms=response.latency_ms,
        cost_usd=total_cost_usd(input_tokens, response.cached_tokens, output_tokens) if input_tokens or output_tokens else 0.0,
        error=error,
    )


def _aggregate_method(method: str, rows: Iterable[BenchmarkAnswerResult]) -> BenchmarkMethodResult:
    values = list(rows)
    judged = [row for row in values if row.correct is not None]
    correct = sum(1 for row in judged if row.correct)
    latencies = [row.latency_ms for row in values if row.latency_ms]
    return BenchmarkMethodResult(
        method=method,
        questions=len(values),
        evaluated_questions=len(judged),
        correct=correct,
        accuracy=(correct / len(judged) if judged else None),
        prompt_tokens=sum(row.prompt_tokens for row in values),
        cached_tokens=sum(row.cached_tokens for row in values),
        output_tokens=sum(row.output_tokens for row in values),
        reasoning_tokens=sum(row.reasoning_tokens for row in values),
        cost_usd=sum(row.cost_usd for row in values),
        avg_latency_ms=(sum(latencies) / len(latencies) if latencies else 0.0),
        errors=sum(1 for row in values if row.error),
    )


def run_benchmark(
    repo_path: str | Path = ".",
    cases: Sequence[BenchmarkCase] | None = None,
    *,
    dataset_path: str | Path | None = None,
    strip_docstrings: bool = False,
    max_tokens: int = DEFAULT_SOFT_BUDGET,
    chunk_tokens: int = 512,
    overlap_tokens: int = 64,
    top_k: int = 5,
    endpoint: Literal["responses", "chat"] = "responses",
    effort: str = "low",
    model: str = DEFAULT_MODEL,
    dry_run: bool = False,
    client: SubQClient | None = None,
) -> BenchmarkReport:
    """Run the full-context-vs-BM25 benchmark.

    ``dry_run`` performs all indexing, compression, chunking, retrieval, prompt-size
    and cost-shape work without making network calls. Accuracy fields are then
    ``None`` because no model answer exists to judge.
    """

    root = Path(repo_path).resolve()
    if cases is None:
        if dataset_path is None:
            raise ValueError("either cases or dataset_path is required")
        cases = load_benchmark_cases(dataset_path)
    cases = list(cases)
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    state, _diff = build_or_sync_index_with_state(root, strip_docstrings=strip_docstrings, max_tokens=max_tokens)
    slots = materialize_file_slots(state, root)
    context = build_context_payload(slots, state.ordered_paths, max_tokens=max_tokens)
    context_tokens = count_tokens(context)
    chunks = chunks_from_file_slots(slots, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
    bm25 = BM25Index(chunks)

    raw_tokens = sum(record.raw_tokens for record in state.files.values())
    stripped_tokens = sum(record.stripped_tokens for record in state.files.values())
    compression_ratio = stripped_tokens / raw_tokens if raw_tokens else 0.0

    owned_client: SubQClient | None = None
    active_client = client
    if not dry_run and active_client is None:
        owned_client = SubQClient(model=model)
        active_client = owned_client

    question_results: list[BenchmarkQuestionResult] = []
    try:
        for case in cases:
            retrieved = bm25.search(case.question, top_k=top_k)
            retrieved_files = sorted({chunk.path for chunk, _score in retrieved})
            retrieval_hit = (
                any(path in retrieved_files for path in case.relevant_files) if case.relevant_files else None
            )
            rag_context = render_rag_context(retrieved)
            full_prompt = full_context_question_prompt(context, case.question)
            rag_prompt = rag_question_prompt(rag_context, case.question)
            full_estimate = count_tokens(full_prompt)
            rag_estimate = count_tokens(rag_prompt)

            method_results: dict[str, BenchmarkAnswerResult] = {}
            for method, prompt, estimate in (
                (FULL_CONTEXT_METHOD, full_prompt, full_estimate),
                (BM25_RAG_METHOD, rag_prompt, rag_estimate),
            ):
                if dry_run:
                    method_results[method] = BenchmarkAnswerResult(
                        method=method,
                        answer="",
                        correct=None,
                        prompt_tokens=estimate,
                    )
                    continue
                assert active_client is not None
                error: str | None = None
                response = _empty_response()
                try:
                    response = _call_model(active_client, prompt, endpoint=endpoint, effort=effort)
                except Exception as exc:  # benchmark records failures rather than losing the whole run
                    error = str(exc)
                method_results[method] = _answer_result(
                    method,
                    response,
                    case.expected_answer,
                    estimated_prompt_tokens=estimate,
                    error=error,
                )

            full_result = method_results[FULL_CONTEXT_METHOD]
            rag_result = method_results[BM25_RAG_METHOD]
            question_results.append(
                BenchmarkQuestionResult(
                    id=case.id,
                    question=case.question,
                    expected_answer=case.expected_answer,
                    relevant_files=case.relevant_files,
                    retrieved_files=retrieved_files,
                    retrieval_hit=retrieval_hit,
                    full_answer=full_result.answer,
                    rag_answer=rag_result.answer,
                    full_correct=full_result.correct,
                    rag_correct=rag_result.correct,
                    methods=method_results,
                )
            )
    finally:
        if owned_client is not None:
            owned_client.close()

    retrieval_rows = [row.retrieval_hit for row in question_results if row.retrieval_hit is not None]
    methods = {
        FULL_CONTEXT_METHOD: _aggregate_method(
            FULL_CONTEXT_METHOD, (row.methods[FULL_CONTEXT_METHOD] for row in question_results)
        ),
        BM25_RAG_METHOD: _aggregate_method(
            BM25_RAG_METHOD, (row.methods[BM25_RAG_METHOD] for row in question_results)
        ),
    }
    return BenchmarkReport(
        repo_path=str(root),
        dataset_path=str(Path(dataset_path).resolve()) if dataset_path is not None else None,
        case_count=len(cases),
        dry_run=dry_run,
        raw_tokens=raw_tokens,
        stripped_tokens=stripped_tokens,
        compression_ratio=compression_ratio,
        compression_savings_pct=(100.0 * (1.0 - compression_ratio) if raw_tokens else 0.0),
        context_tokens=context_tokens,
        retrieval_hit_rate=(sum(1 for hit in retrieval_rows if hit) / len(retrieval_rows) if retrieval_rows else None),
        methods=methods,
        results=question_results,
    )


def write_benchmark_report(report: BenchmarkReport, path: str | Path) -> None:
    """Write a stable formatted benchmark report JSON file."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, report.model_dump(mode="json"))


# Convenient aliases used by downstream evaluation harnesses.
run = run_benchmark
load_cases = load_benchmark_cases
