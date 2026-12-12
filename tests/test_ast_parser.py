from pathlib import Path

import pytest

from subq_archivist.ast_parser import (
    discover_source_files,
    extract_symbols,
    is_source_file,
    parse_source,
    strip_comments,
)


@pytest.mark.parametrize(
    ("language", "source", "must_keep", "must_remove"),
    [
        ("python", "# top\nvalue = '# not a comment'  # tail\n", "# not a comment", "top"),
        ("typescript", "// top\nconst value = '// not a comment'; // tail\n", "// not a comment", "top"),
        ("rust", "// top\nfn main() { let value = \"// not a comment\"; }\n", "// not a comment", "top"),
        ("go", "// top\npackage main\nfunc main() { value := \"// not a comment\" }\n", "// not a comment", "top"),
        ("java", "// top\nclass A { String value = \"// not a comment\"; }\n", "// not a comment", "top"),
        ("cpp", "// top\nint main() { const char* value = \"// not a comment\"; }\n", "// not a comment", "top"),
    ],
)
def test_comment_stripping_preserves_string_literals(language, source, must_keep, must_remove):
    stripped = strip_comments(source, language)
    assert must_keep in stripped
    assert must_remove not in stripped
    assert "tail" not in stripped


def test_python_docstring_toggle():
    source = '"""module docs"""\n\ndef f():\n    """function docs"""\n    return 1\n'
    kept = strip_comments(source, "python", strip_docstrings=False)
    stripped = strip_comments(source, "python", strip_docstrings=True)
    assert "module docs" in kept
    assert "function docs" in kept
    assert "module docs" not in stripped
    assert "function docs" not in stripped
    assert "return 1" in stripped


def test_block_comments_do_not_corrupt_strings():
    source = 'const a = "/* inner */"; /* real */ const b = 2;\n'
    stripped = strip_comments(source, "javascript")
    assert '"/* inner */"' in stripped
    assert "const b = 2" in stripped


def test_strict_file_type_exclusions():
    assert is_source_file("src/main.py")
    assert is_source_file("src/main.ts")
    assert not is_source_file("README.md")
    assert not is_source_file("notes.txt")
    assert not is_source_file("package-lock.json")
    assert not is_source_file("uv.lock")
    assert not is_source_file("image.png")
    assert not is_source_file("bundle.min.js")
    # Path eligibility is about source-code type only; dependency/build
    # directories are governed by .gitignore, not by name (see discovery test).
    assert is_source_file("node_modules/pkg/index.js")
    assert is_source_file(".venv/lib/python.py")
    assert not is_source_file(".git/config.py")


def test_discovery_respects_gitignore(tmp_path: Path):
    (tmp_path / ".gitignore").write_text("ignored.py\nsecret_dir/\nnode_modules/\n", encoding="utf-8")
    (tmp_path / "kept.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("print('no')\n", encoding="utf-8")
    (tmp_path / "secret_dir").mkdir()
    (tmp_path / "secret_dir" / "x.py").write_text("print('no')\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text("console.log('no')\n", encoding="utf-8")
    found = [path.relative_to(tmp_path).as_posix() for path in discover_source_files(tmp_path)]
    assert found == ["kept.py"]


def test_discovery_only_prunes_infrastructure_dirs(tmp_path: Path):
    """A source tree named ``target`` (Go's internal/target) must survive."""
    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "queue.go").write_text("package queue\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hook.py").write_text("print('no')\n", encoding="utf-8")
    found = [path.relative_to(tmp_path).as_posix() for path in discover_source_files(tmp_path)]
    assert found == ["target/queue.go"]


def test_symbol_extraction_python_and_typescript():
    py_symbols = extract_symbols("import os\n\nclass Alpha:\n    def method(self):\n        pass\n\ndef helper():\n    pass\n", "python")
    by_name = {symbol.name: symbol.type for symbol in py_symbols}
    assert by_name["Alpha"] == "class"
    assert by_name["method"] == "method"
    assert by_name["helper"] == "function"
    assert any(symbol.type == "import" for symbol in py_symbols)
    assert all(symbol.start_line >= 1 and symbol.end_line >= symbol.start_line for symbol in py_symbols)

    ts_symbols = extract_symbols('import x from "x";\ninterface Thing {}\nclass Box { method() {} }\nfunction run() {}\n', "typescript")
    ts_by_name = {symbol.name: symbol.type for symbol in ts_symbols}
    assert ts_by_name["Thing"] == "interface"
    assert ts_by_name["Box"] == "class"
    assert ts_by_name["method"] == "method"
    assert ts_by_name["run"] == "function"


def test_parse_source_counts_compression():
    parsed = parse_source("# comment\n\ndef f():\n    return 1  # inline\n", "python")
    assert parsed.stripped_tokens < parsed.raw_tokens
    assert "comment" not in parsed.stripped_code


def test_sql_ddl_comment_keyword_is_not_stripped():
    source = "CREATE TABLE t (a int COMMENT 'the a column');\n-- real comment\nSELECT '--not comment';\n"
    stripped = strip_comments(source, "sql")
    assert "COMMENT 'the a column'" in stripped
    assert "'--not comment'" in stripped
    assert "real comment" not in stripped


def test_multibyte_utf8_comment_stripping_uses_byte_spans_safely():
    source = 'title = "é🚀 # not a comment"  # héllo 🚀 comment\nnext = ""\n'
    stripped = strip_comments(source, "python")
    assert 'title = "é🚀 # not a comment"' in stripped
    assert 'next = ""' in stripped
    assert "héllo" not in stripped
    stripped.encode("utf-8")
