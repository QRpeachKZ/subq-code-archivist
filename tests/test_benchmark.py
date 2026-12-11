import json
from pathlib import Path

from typer.testing import CliRunner

from subq_archivist.benchmark import (
    BM25Index,
    BM25_RAG_METHOD,
    FULL_CONTEXT_METHOD,
    SourceChunk,
    answer_token_f1,
    chunk_text_by_tokens,
    load_benchmark_cases,
    run_benchmark,
    score_answer,
)
from subq_archivist.cli import app
from subq_archivist.subq_client import SubQResponse

runner = CliRunner()


def write_repo(root: Path) -> None:
    (root / "alpha.py").write_text(
        "# comment noise\n"
        "def alpha_answer():\n"
        "    return 42  # inline noise\n",
        encoding="utf-8",
    )
    (root / "beta.py").write_text(
        "def beta_answer():\n"
        "    return 'unrelated'\n",
        encoding="utf-8",
    )


def write_dataset(root: Path) -> Path:
    dataset = root / "cases.json"
    dataset.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "alpha-case",
                        "question": "What does alpha_answer return?",
                        "expected_answer": "42",
                        "relevant_files": ["alpha.py"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return dataset


def test_bm25_ranks_relevant_code_chunk_first():
    chunks = [
        SourceChunk("alpha.py", 0, "def alpha_answer():\n    return 42\n", 1, 2, 8),
        SourceChunk("beta.py", 0, "def beta_answer():\n    return 'x'\n", 1, 2, 8),
    ]
    index = BM25Index(chunks)
    results = index.search("what does alpha_answer return", top_k=1)
    assert results[0][0].path == "alpha.py"
    assert results[0][1] > 0


def test_chunking_respects_boundaries_and_overlap():
    text = "".join(f"line {index} alpha beta\n" for index in range(1, 40))
    chunks = chunk_text_by_tokens(text, max_tokens=32, overlap_tokens=8)
    assert len(chunks) > 2
    assert chunks[0][1] == 1
    assert chunks[1][1] <= chunks[0][2]  # overlap carries the boundary line forward
    assert all(content.strip() for content, _start, _end in chunks)


def test_answer_scoring_exact_contains_and_f1():
    assert score_answer("It returns 42.", "42") is True
    assert score_answer("forty two", "42") is False
    assert answer_token_f1("alpha beta", "alpha gamma") > 0.0
    assert score_answer("anything", None) is None


def test_load_benchmark_cases_aliases(tmp_path: Path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps([
            {"query": "q", "answer": "a", "files": "alpha.py"},
        ]),
        encoding="utf-8",
    )
    cases = load_benchmark_cases(dataset)
    assert len(cases) == 1
    assert cases[0].question == "q"
    assert cases[0].expected_answer == "a"
    assert cases[0].relevant_files == ["alpha.py"]


def test_run_benchmark_dry_run_reports_compression_retrieval_and_prompts(tmp_path: Path):
    write_repo(tmp_path)
    dataset = write_dataset(tmp_path)
    report = run_benchmark(tmp_path, dataset_path=dataset, dry_run=True, chunk_tokens=64, top_k=1)
    assert report.case_count == 1
    assert report.dry_run is True
    assert report.raw_tokens > report.stripped_tokens
    assert report.retrieval_hit_rate == 1.0
    assert report.results[0].retrieved_files == ["alpha.py"]
    assert report.methods[FULL_CONTEXT_METHOD].prompt_tokens > report.methods[BM25_RAG_METHOD].prompt_tokens
    assert report.methods[FULL_CONTEXT_METHOD].accuracy is None


class FakeClient:
    def __init__(self):
        self.prompts = []

    def create_response(self, prompt, *, effort="low", use_session=True, **_kwargs):
        self.prompts.append(prompt)
        # The full-context method is called first and answers correctly; the
        # chunked baseline is called second and misses the answer. Distinct
        # outcomes prove accuracy discrimination rather than a vacuous tie.
        answer = "42" if len(self.prompts) % 2 == 1 else "not present in the retrieved chunks"
        return SubQResponse(
            text=answer,
            input_tokens=len(prompt.split()),
            prompt_tokens=len(prompt.split()),
            cached_tokens=8,
            output_tokens=3,
            completion_tokens=3,
            reasoning_tokens=1,
            latency_ms=2.5,
        )


def test_run_benchmark_with_mocked_model_computes_accuracy_and_cost(tmp_path: Path):
    write_repo(tmp_path)
    dataset = write_dataset(tmp_path)
    report = run_benchmark(tmp_path, dataset_path=dataset, client=FakeClient(), top_k=1)  # type: ignore[arg-type]
    assert report.methods[FULL_CONTEXT_METHOD].accuracy == 1.0
    assert report.methods[BM25_RAG_METHOD].accuracy == 0.0
    assert report.methods[FULL_CONTEXT_METHOD].cached_tokens == 8
    assert report.methods[FULL_CONTEXT_METHOD].cost_usd > 0
    assert report.results[0].full_answer == "42"
    assert report.results[0].rag_answer != "42"


def test_cli_benchmark_dry_run_json_and_out(tmp_path: Path):
    write_repo(tmp_path)
    dataset = write_dataset(tmp_path)
    out = tmp_path / "results.json"
    result = runner.invoke(
        app,
        [
            "benchmark",
            str(tmp_path),
            "--dataset",
            str(dataset),
            "--dry-run",
            "--json",
            "--out",
            str(out),
            "--top-k",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["case_count"] == 1
    assert payload["dry_run"] is True
    assert FULL_CONTEXT_METHOD in payload["methods"]
    assert out.exists()
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["case_count"] == 1


def test_long_line_chunking_preserves_physical_line_provenance():
    long_line = "x" * 300
    chunks = chunk_text_by_tokens(long_line, max_tokens=32, overlap_tokens=0)
    assert len(chunks) > 1
    assert all((start, end) == (1, 1) for _content, start, end in chunks)
    assert all(not content.endswith("\n") for content, _start, _end in chunks)
    assert "".join(content for content, _start, _end in chunks) == long_line
