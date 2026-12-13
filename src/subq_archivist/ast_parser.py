"""Multi-language source discovery, AST comment stripping, and symbol extraction."""

from __future__ import annotations

import os
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path

import pathspec
from tree_sitter import Node, Parser
from tree_sitter_language_pack import get_parser

from .models import SymbolInfo
from .tokenizer import count_tokens

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "jsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".sh": "bash",
    ".bash": "bash",
    ".sql": "sql",
}

SUPPORTED_LANGUAGES = tuple(dict.fromkeys(LANGUAGE_BY_EXTENSION.values()))

DOCUMENT_EXTENSIONS = {".md", ".mdx", ".txt", ".rst", ".adoc"}
LOCKFILE_NAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "uv.lock",
    "Cargo.lock",
    "poetry.lock",
    "composer.lock",
    "Gemfile.lock",
    "Pipfile.lock",
    "go.sum",
}
# Only infrastructure directories are pruned unconditionally. Everything else
# (node_modules, target, build, vendor, ...) is governed by the repository's own
# .gitignore - a generic name-based rule silently drops legitimate source trees
# such as Go's internal/target or Rust crates named build.
EXCLUDED_DIR_NAMES = {
    ".git",
    ".archivist",
}
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz", ".tar",
    ".woff", ".woff2", ".ttf", ".otf", ".exe", ".dll", ".so", ".dylib", ".a", ".o",
    ".class", ".jar", ".wasm", ".mp3", ".mp4", ".mov", ".avi", ".sqlite", ".db",
}

_COMMENT_NODE_TYPES = frozenset({
    "comment",
    "line_comment",
    "block_comment",
    "doc_comment",
    "multiline_comment",
    "html_comment",
    "marginalia",
    "inner_doc_comment_marker",
    "outer_doc_comment_marker",
})
_FUNCTION_TYPES = {
    "function_definition",
    "function_declaration",
    "function_item",
    "function",
    "method_definition",
    "method_declaration",
    "method",
    "constructor_declaration",
    "arrow_function",
    "function_expression",
    "create_function",
}
_CLASS_TYPES = {
    "class_definition",
    "class_declaration",
    "class_specifier",
    "class",
}
_STRUCT_TYPES = {"struct_item", "struct_declaration", "struct_specifier", "record_declaration"}
_TRAIT_TYPES = {"trait_item", "trait_declaration"}
_INTERFACE_TYPES = {"interface_declaration", "protocol_declaration"}
_IMPORT_TYPES = {
    "import_statement",
    "import_from_statement",
    "import_declaration",
    "use_declaration",
    "use_statement",
    "using_directive",
    "package_import",
    "import_spec",
    "import_header",
    "preproc_include",
    "namespace_use_declaration",
}
_IDENTIFIER_TYPES = {
    "identifier",
    "type_identifier",
    "simple_identifier",
    "field_identifier",
    "property_identifier",
    "constant",
    "constant_identifier",
    "name",
    "word",
}
_CLASSLIKE_TYPES = _CLASS_TYPES | _STRUCT_TYPES | _TRAIT_TYPES | _INTERFACE_TYPES | {"impl_item"}


@dataclass(slots=True)
class ParsedSource:
    """Parsed representation of one source file."""

    language: str
    stripped_code: str
    symbols: list[SymbolInfo] = field(default_factory=list)
    raw_tokens: int = 0
    stripped_tokens: int = 0
    tree: object | None = None


def language_for_path(path: str | Path) -> str | None:
    """Return the supported tree-sitter language for ``path``, if any."""

    p = Path(path)
    if is_explicitly_excluded_name(p.name) or p.suffix.lower() in DOCUMENT_EXTENSIONS | BINARY_EXTENSIONS:
        return None
    if p.name.lower().endswith((".min.js", ".min.css")):
        return None
    return LANGUAGE_BY_EXTENSION.get(p.suffix.lower())


def is_explicitly_excluded_name(name: str) -> bool:
    return name in LOCKFILE_NAMES or name.lower().endswith((".min.js", ".min.css"))


def is_source_file(path: str | Path) -> bool:
    """Whether a path is eligible strict source code (before ignore rules)."""

    p = Path(path)
    if language_for_path(p) is None:
        return False
    if any(part in EXCLUDED_DIR_NAMES for part in p.parts):
        return False
    return True


def looks_binary(path: str | Path) -> bool:
    """Cheap NUL-byte binary detector."""

    try:
        with open(path, "rb") as handle:
            return b"\0" in handle.read(8192)
    except OSError:
        return True


def is_generated_build_artifact(path: str | Path) -> bool:
    """Detect huge auto-generated Cython/build artifacts that pollute AST context."""
    p = Path(path)
    if p.suffix.lower() not in {".c", ".cpp", ".cc", ".cxx", ".h", ".hpp"}:
        return False
    try:
        with open(p, "rb") as handle:
            head = handle.read(256)
        return b"Generated by Cython" in head
    except OSError:
        return False


def _ancestor_gitignore_specs(root: Path) -> list[tuple[Path, pathspec.PathSpec]]:
    """Collect .gitignore rules from enclosing repo ancestors up to the .git root."""
    ancestors: list[Path] = []
    cur = root.parent
    while cur != cur.parent:
        ancestors.append(cur)
        if (cur / ".git").exists():
            break
        cur = cur.parent
    else:
        return []
    specs: list[tuple[Path, pathspec.PathSpec]] = []
    for anc in reversed(ancestors):
        ig = anc / ".gitignore"
        if ig.exists():
            try:
                lines = ig.read_text(encoding="utf-8", errors="replace").splitlines()
                specs.append((anc, pathspec.PathSpec.from_lines("gitwildmatch", lines)))
            except OSError:
                pass
    return specs


def load_gitignore_spec(repo_path: str | Path) -> pathspec.PathSpec:
    """Load root ``.gitignore`` using gitwildmatch semantics."""

    root = Path(repo_path)
    ignore_file = root / ".gitignore"
    lines: list[str] = []
    if ignore_file.exists():
        try:
            lines = ignore_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
    return pathspec.PathSpec.from_lines("gitwildmatch", lines)


def discover_source_files(repo_path: str | Path, respect_gitignore: bool = True) -> list[Path]:
    """Discover strict source files under ``repo_path`` in deterministic order.

    Root and nested ``.gitignore`` files are interpreted relative to the directory
    containing them, with later/nested negative patterns able to override earlier
    matches. Only ``.git`` and ``.archivist`` are pruned unconditionally; every
    other directory follows the repository's ignore rules.
    """

    root = Path(repo_path).resolve()
    ancestor_specs = _ancestor_gitignore_specs(root) if respect_gitignore else []
    specs: list[tuple[str, pathspec.PathSpec]] = []

    def ignored(relative: str, is_dir: bool = False) -> bool:
        if not respect_gitignore:
            return False
        decision: bool | None = None
        probe = relative + "/" if is_dir and not relative.endswith("/") else relative
        full_path = root / relative
        for anc, spec in ancestor_specs:
            try:
                anc_rel = full_path.relative_to(anc).as_posix()
            except ValueError:
                continue
            anc_probe = anc_rel + "/" if is_dir and not anc_rel.endswith("/") else anc_rel
            check = spec.check_file(anc_probe)
            if check.index is not None:
                decision = bool(check.include)
        for base, spec in specs:
            if base:
                if relative != base and not relative.startswith(base + "/"):
                    continue
                subprobe = probe[len(base) + 1 :] if probe.startswith(base + "/") else ""
            else:
                subprobe = probe
            if not subprobe:
                continue
            check = spec.check_file(subprobe)
            if check.index is not None:
                decision = bool(check.include)
        return bool(decision)

    results: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        rel_dir = current.relative_to(root).as_posix() if current != root else ""

        if respect_gitignore:
            ignore_file = current / ".gitignore"
            if ignore_file.exists():
                try:
                    lines = ignore_file.read_text(encoding="utf-8", errors="replace").splitlines()
                    specs.append((rel_dir, pathspec.PathSpec.from_lines("gitwildmatch", lines)))
                except OSError:
                    pass

        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            rel = f"{rel_dir}/{dirname}" if rel_dir else dirname
            if dirname in EXCLUDED_DIR_NAMES:
                continue
            if ignored(rel, is_dir=True):
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            path = current / filename
            try:
                rel = path.relative_to(root).as_posix()
            except ValueError:
                continue
            candidate = Path(rel)
            if not is_source_file(candidate):
                continue
            if ignored(rel):
                continue
            if looks_binary(path) or is_generated_build_artifact(path):
                continue
            results.append(path)
    return sorted(results, key=lambda p: p.relative_to(root).as_posix())


@lru_cache(maxsize=None)
def parser_for_language(language: str) -> Parser:
    """Create a parser, accommodating naming differences in language-pack releases."""

    language = {"c#": "csharp", "c++": "cpp", "shell": "bash"}.get(language.lower(), language.lower())
    aliases = {
        "csharp": ("csharp", "c_sharp", "c-sharp"),
        "cpp": ("cpp", "c++"),
        "tsx": ("tsx", "typescriptreact"),
        "jsx": ("jsx", "javascript"),
    }
    attempts = aliases.get(language, (language,))
    errors: list[Exception] = []
    for name in attempts:
        try:
            return get_parser(name)  # type: ignore[arg-type]
        except Exception as exc:  # pragma: no cover - depends on installed grammar names
            errors.append(exc)
    raise ValueError(f"unsupported tree-sitter language {language!r}: {errors[-1]}")


def parse_bytes(source: bytes, language: str):
    """Parse UTF-8 source bytes and return a tree-sitter tree."""

    parser = parser_for_language(language)
    return parser.parse(source)


def iter_nodes(root: Node):
    """Yield every syntax-tree node in deterministic preorder."""

    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.children))


def _is_comment_node(node: Node) -> bool:
    # Exact grammar node allowlist: SQL exposes DDL keywords such as
    # ``keyword_comment`` whose names contain "comment" but are executable syntax
    # rather than expendable comments.
    return node.type.lower() in _COMMENT_NODE_TYPES


def _first_statement_in_scope(node: Node) -> bool:
    """Whether a string node is the first statement of module/function/class scope."""

    parent = node.parent
    if parent is None or parent.type not in {"module", "block"}:
        return False
    for child in parent.children:
        if not child.is_named or _is_comment_node(child):
            continue
        return child == node
    return False


def _is_python_docstring(node: Node) -> bool:
    # The Python grammar represents standalone string statements as direct
    # ``string`` children of module/block rather than expression_statement nodes.
    return node.type in {"string", "concatenated_string"} and _first_statement_in_scope(node)


def collect_comment_spans(root: Node, language: str, strip_docstrings: bool = False) -> list[tuple[int, int]]:
    """Collect disjoint UTF-8 byte spans for comments (and optional docstrings)."""

    spans: list[tuple[int, int]] = []
    for node in iter_nodes(root):
        if _is_comment_node(node):
            parent = node.parent
            if parent is not None and parent.type == "jsx_expression":
                named = [child for child in parent.children if child.is_named]
                if named and all(_is_comment_node(child) for child in named):
                    # JSX comments are written ``{/* ... */}``. Removing only the
                    # comment leaves an invalid empty expression, so excise the
                    # complete comment-only expression container.
                    spans.append((parent.start_byte, parent.end_byte))
                    continue
            spans.append((node.start_byte, node.end_byte))
        elif strip_docstrings and language == "python" and _is_python_docstring(node):
            spans.append((node.start_byte, node.end_byte))

    # Merge overlaps defensively. Grammar nesting can occasionally expose a broad
    # documentation node and a narrower comment node at the same time.
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def clean_whitespace(text: str, protected_lines: set[int] | None = None) -> str:
    """Trim trailing whitespace and collapse blank lines outside string literals.

    ``protected_lines`` contains zero-based source lines belonging to multiline
    strings/heredocs. Their whitespace is literal program data and is preserved.
    """

    protected_lines = protected_lines or set()
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    output: list[str] = []
    blank_run = 0
    for line_number, raw_line in enumerate(raw_lines):
        protected = line_number in protected_lines
        line = raw_line if protected else raw_line.rstrip()
        if line.strip() or protected:
            blank_run = 0
            output.append(line)
        else:
            blank_run += 1
            if blank_run <= 1 and output:
                output.append("")
    while output and output[0] == "":
        output.pop(0)
    while output and output[-1] == "":
        output.pop()
    return "\n".join(output) + ("\n" if output else "")


def _multiline_literal_lines(source: str, language: str) -> set[int]:
    """Return zero-based lines inside multiline string-like AST nodes."""

    try:
        tree = parse_bytes(source.encode("utf-8"), language)
    except Exception:
        return set()
    protected: set[int] = set()
    for node in iter_nodes(tree.root_node):
        node_type = node.type.lower()
        string_like = "string" in node_type or node_type in {"heredoc_body", "template_substitution"}
        if string_like and node.end_point[0] > node.start_point[0]:
            protected.update(range(node.start_point[0], node.end_point[0] + 1))
    return protected


def strip_comments(source: str | bytes, language: str, strip_docstrings: bool = False) -> str:
    """Strip comments through syntax-tree byte spans, never regular expressions.

    Since spans come from the parser, comment-like text inside string literals is
    preserved exactly. Spans are removed in reverse byte order so offsets remain
    stable while editing the immutable source representation.
    """

    raw = source if isinstance(source, bytes) else source.encode("utf-8")
    tree = parse_bytes(raw, language)
    spans = collect_comment_spans(tree.root_node, language, strip_docstrings=strip_docstrings)
    data = bytearray(raw)
    adjusted_spans: list[tuple[int, int]] = []
    for start, end in spans:
        # Whitespace before an inline/full-line comment becomes trailing or blank
        # whitespace once the comment is excised. Remove that horizontal run too;
        # stop at newlines so indentation semantics of following code are untouched.
        while start > 0 and raw[start - 1] in (32, 9):  # space / tab
            start -= 1
        adjusted_spans.append((start, end))
    # Re-merge after whitespace expansion because adjacent comment-only lines can
    # now overlap/touch.
    merged_spans: list[list[int]] = []
    for start, end in sorted(adjusted_spans):
        if merged_spans and start <= merged_spans[-1][1]:
            merged_spans[-1][1] = max(merged_spans[-1][1], end)
        else:
            merged_spans.append([start, end])
    for start, end in reversed(merged_spans):
        del data[start:end]
    intermediate = bytes(data).decode("utf-8", errors="replace")
    return clean_whitespace(intermediate, _multiline_literal_lines(intermediate, language))


def node_text(source: bytes, node: Node) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _name_node(node: Node) -> Node | None:
    if node.type in {"arrow_function", "function_expression"}:
        parent = node.parent
        if parent is not None and parent.type == "variable_declarator":
            named = parent.child_by_field_name("name")
            if named is not None:
                return named
        return None
    for field_name in ("name", "declarator"):
        child = node.child_by_field_name(field_name)
        if child is not None:
            if child.type in _IDENTIFIER_TYPES:
                return child
            found = _deep_identifier(child)
            if found is not None:
                return found
    return _deep_identifier(node, maximum_depth=3)


def _deep_identifier(node: Node, maximum_depth: int = 5) -> Node | None:
    if node.type in _IDENTIFIER_TYPES:
        return node
    if maximum_depth <= 0:
        return None
    # Prefer identifier-like children close to the beginning. For C/C++ nested
    # declarators this recursively reaches the actual function/type identifier.
    for child in node.children:
        found = _deep_identifier(child, maximum_depth - 1)
        if found is not None:
            return found
    return None


def _has_ancestor_type(node: Node, types: set[str]) -> bool:
    parent = node.parent
    while parent is not None:
        if parent.type in types:
            return True
        parent = parent.parent
    return False


def _symbol_kind(node: Node, language: str = "") -> str | None:
    if node.type in _IMPORT_TYPES:
        return "import"
    # Go exposes struct/interface names on type_spec; the type child determines
    # which nominal symbol kind is being declared.
    if node.type == "type_spec":
        type_child = node.child_by_field_name("type")
        if type_child is not None and type_child.type == "struct_type":
            return "struct"
        if type_child is not None and type_child.type == "interface_type":
            return "interface"
    # Kotlin and Swift use class_declaration nodes whose first keyword child is
    # respectively interface/struct/class.
    if node.type == "class_declaration" and node.children:
        keyword = node.children[0].type
        if keyword == "interface":
            return "interface"
        if keyword == "struct":
            return "struct"
    if node.type in _INTERFACE_TYPES:
        return "interface"
    if node.type in _TRAIT_TYPES:
        return "trait"
    if node.type in _STRUCT_TYPES:
        return "struct"
    if node.type in _CLASS_TYPES:
        return "class"
    if node.type in _FUNCTION_TYPES:
        if "method" in node.type:
            if language == "ruby" and not _has_ancestor_type(node, {"class", "module"}):
                return "function"
            return "method"
        if _has_ancestor_type(node, _CLASSLIKE_TYPES):
            return "method"
        return "function"
    return None


def extract_symbols(source: str | bytes, language: str) -> list[SymbolInfo]:
    """Extract classes, functions/methods, structs/traits/interfaces, and imports."""

    raw = source if isinstance(source, bytes) else source.encode("utf-8")
    tree = parse_bytes(raw, language)
    symbols: list[SymbolInfo] = []
    seen: set[tuple[str, str, int]] = set()
    for node in iter_nodes(tree.root_node):
        kind = _symbol_kind(node, language)
        if language == "ruby" and node.type == "call":
            call_text = node_text(raw, node).strip()
            if call_text.startswith(("require ", "require_relative ")):
                kind = "import"
        if kind is None:
            continue
        if node.type == "import_declaration" and any(child.type == "import_spec_list" for child in node.children):
            # Grouped Go imports are represented once per import_spec below.
            continue
        if node.type == "import_spec" and node.parent is not None and node.parent.type == "import_declaration":
            # A single Go import is already represented semantically by its declaration.
            continue
        if kind == "import":
            text = " ".join(node_text(raw, node).strip().split())
            if node.type == "import_spec":
                text = text.strip('"')
            name = text[:160]
        else:
            identifier = _name_node(node)
            if identifier is None:
                continue
            name = node_text(raw, identifier)
        key = (kind, name, node.start_point[0] + 1)
        if key in seen:
            continue
        seen.add(key)
        first_line = node_text(raw, node).splitlines()[0].strip() if node.end_byte > node.start_byte else ""
        symbols.append(
            SymbolInfo(
                name=name,
                type=kind,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                signature=first_line[:240] if kind != "import" else name,
            )
        )
    return sorted(symbols, key=lambda item: (item.start_line, item.type, item.name))


def parse_source(source: str | bytes, language: str, strip_docstrings: bool = False) -> ParsedSource:
    """Parse source, strip comments, extract symbols, and count tokens."""

    raw_text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else source
    stripped = strip_comments(raw_text, language, strip_docstrings=strip_docstrings)
    # Symbol coordinates refer to the original source file for local grounding.
    # Comment-only edits therefore do not shift symbol line numbers in the index.
    symbols = extract_symbols(raw_text, language) if raw_text.strip() else []
    return ParsedSource(
        language=language,
        stripped_code=stripped,
        symbols=symbols,
        raw_tokens=count_tokens(raw_text),
        stripped_tokens=count_tokens(stripped),
    )


def parse_file(path: str | Path, language: str | None = None, strip_docstrings: bool = False) -> ParsedSource:
    """Parse a source file after inferring or validating its language."""

    p = Path(path)
    lang = language or language_for_path(p)
    if lang is None:
        raise ValueError(f"unsupported source file: {p}")
    return parse_source(p.read_bytes(), lang, strip_docstrings=strip_docstrings)


# Backwards/intuitive aliases used by tests and downstream callers.
strip_source_comments = strip_comments
find_source_files = discover_source_files
