"""Tree-sitter powered AST code intelligence for Nova v2.0.

Uses official prebuilt tree-sitter binary wheels for Rust, TypeScript, TSX, JavaScript,
Python, C, C++, PHP, and Go to provide compact compiler-accurate outlines with 1-based line ranges.
"""
from __future__ import annotations

import os
import re
from typing import Any

try:
    from tree_sitter import Language, Parser  # type: ignore
    _HAS_TS = True
except Exception:
    Language = None
    Parser = None
    _HAS_TS = False

_PARSERS_CACHE: dict[str, Any] = {}


def _get_ts_parser(lang: str) -> Any | None:
    if not _HAS_TS:
        return None
    if lang in _PARSERS_CACHE:
        return _PARSERS_CACHE[lang]
    raw_lang = None
    try:
        if lang == "rust":
            import tree_sitter_rust  # type: ignore
            raw_lang = tree_sitter_rust.language()
        elif lang == "typescript":
            import tree_sitter_typescript  # type: ignore
            raw_lang = tree_sitter_typescript.language_typescript()
        elif lang == "tsx":
            import tree_sitter_typescript  # type: ignore
            raw_lang = tree_sitter_typescript.language_tsx()
        elif lang == "javascript":
            import tree_sitter_javascript  # type: ignore
            raw_lang = tree_sitter_javascript.language()
        elif lang == "python":
            import tree_sitter_python  # type: ignore
            raw_lang = tree_sitter_python.language()
        elif lang == "c":
            import tree_sitter_c  # type: ignore
            raw_lang = tree_sitter_c.language()
        elif lang == "cpp":
            import tree_sitter_cpp  # type: ignore
            raw_lang = tree_sitter_cpp.language()
        elif lang == "php":
            import tree_sitter_php  # type: ignore
            raw_lang = tree_sitter_php.language_php()
        elif lang == "go":
            import tree_sitter_go  # type: ignore
            raw_lang = tree_sitter_go.language()
    except Exception:
        raw_lang = None
    if raw_lang is None:
        _PARSERS_CACHE[lang] = None
        return None
    parser = Parser(Language(raw_lang))
    _PARSERS_CACHE[lang] = parser
    return parser


EXT_TO_LANG: dict[str, str] = {
    ".rs": "rust",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".py": "python",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".php": "php",
    ".go": "go",
}

OUTLINE_NODE_TYPES: dict[str, set[str]] = {
    "rust": {
        "function_item", "struct_item", "enum_item", "trait_item", "impl_item",
        "mod_item", "type_item", "const_item", "static_item", "macro_definition",
    },
    "typescript": {
        "function_declaration", "class_declaration", "interface_declaration",
        "type_alias_declaration", "enum_declaration", "method_definition",
        "export_statement", "lexical_declaration",
    },
    "tsx": {
        "function_declaration", "class_declaration", "interface_declaration",
        "type_alias_declaration", "enum_declaration", "method_definition",
        "export_statement", "lexical_declaration",
    },
    "javascript": {
        "function_declaration", "class_declaration", "method_definition",
        "export_statement", "lexical_declaration",
    },
    "python": {"function_definition", "class_definition", "decorated_definition"},
    "c": {"function_definition", "struct_specifier", "enum_specifier", "type_definition"},
    "cpp": {
        "function_definition", "class_specifier", "struct_specifier",
        "enum_specifier", "namespace_definition", "type_definition",
    },
    "php": {"function_definition", "class_declaration", "interface_declaration", "trait_declaration", "method_declaration"},
    "go": {"function_declaration", "method_declaration", "type_declaration"},
}


def _first_header_line(code_bytes: bytes, start_byte: int, end_byte: int) -> str:
    snippet = code_bytes[start_byte:min(end_byte, start_byte + 220)].decode("utf-8", errors="replace")
    first = snippet.splitlines()[0].strip() if snippet.splitlines() else snippet.strip()
    if len(first) > 130:
        first = first[:127] + "..."
    return first


def _regex_fallback_outline(code: str, max_items: int = 80) -> list[str]:
    pat = re.compile(
        r"^(?:export\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
        r"(?:fn|struct|enum|trait|impl|mod|def|class|interface|type|function|const\s+\w+\s*=\s*(?:async\s*)?\(|static\s+fn)\b.*"
    )
    items: list[str] = []
    for idx, line in enumerate(code.splitlines(), 1):
        s = line.strip()
        if pat.match(s):
            items.append(f"L{idx}: {s[:130]}")
            if len(items) >= max_items:
                break
    return items


def extract_ast_outline(path: str, code: str, max_items: int = 80) -> dict[str, Any]:
    """Return structured AST outline (engine='tree-sitter' or 'regex') with 1-based line ranges."""
    ext = os.path.splitext(path.lower())[1]
    lang = EXT_TO_LANG.get(ext, "")
    total_lines = len(code.splitlines())
    parser = _get_ts_parser(lang) if (lang and lang in OUTLINE_NODE_TYPES) else None

    if parser is None:
        items = _regex_fallback_outline(code, max_items=max_items)
        return {
            "engine": "regex",
            "language": lang or "text",
            "total_lines": total_lines,
            "items": items,
            "text": f"Outline ({lang or 'text'}, {total_lines} lignes, regex):\n" + ("\n".join(items) if items else "(aucun symbole détecté)"),
        }

    try:
        code_bytes = code.encode("utf-8", errors="replace")
        tree = parser.parse(code_bytes)
        wanted = OUTLINE_NODE_TYPES[lang]
        items: list[str] = []
        seen_lines: set[int] = set()

        def walk(node: Any, depth: int) -> None:
            if len(items) >= max_items or depth > 5:
                return
            ntype = node.type
            if ntype in wanted:
                if ntype == "lexical_declaration" and depth > 2:
                    return
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                if start_line not in seen_lines:
                    hdr = _first_header_line(code_bytes, node.start_byte, node.end_byte)
                    if ntype == "lexical_declaration" and "=>" not in hdr and "function" not in hdr and "class" not in hdr and "{" not in hdr:
                        pass
                    else:
                        seen_lines.add(start_line)
                        indent = "  " * min(depth - 1, 2) if depth > 1 else ""
                        rng = f"L{start_line}-L{end_line}" if end_line > start_line else f"L{start_line}"
                        items.append(f"{indent}{rng}: {hdr}")
                if ntype in ("impl_item", "class_declaration", "class_specifier", "class_definition", "trait_item", "namespace_definition", "mod_item", "export_statement", "declaration_list", "class_body"):
                    for ch in node.children:
                        walk(ch, depth + 1)
                return
            for ch in node.children:
                walk(ch, depth + 1)

        walk(tree.root_node, 0)
        return {
            "engine": "tree-sitter",
            "language": lang,
            "total_lines": total_lines,
            "items": items,
            "text": f"AST Tree-sitter ({lang}, {total_lines} lignes, {len(items)} symboles):\n" + ("\n".join(items) if items else "(aucun symbole)"),
        }
    except Exception:
        items = _regex_fallback_outline(code, max_items=max_items)
        return {
            "engine": "regex-fallback",
            "language": lang,
            "total_lines": total_lines,
            "items": items,
            "text": f"Outline ({lang}, {total_lines} lignes):\n" + ("\n".join(items) if items else "(aucun symbole)"),
        }
