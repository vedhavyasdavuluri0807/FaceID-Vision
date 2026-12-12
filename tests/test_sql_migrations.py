"""Regression tests ensuring SQL migrations are UTF-8 without BOM, ASCII-clean, and balanced."""

from __future__ import annotations

import re

from faceid_vision.config import PROJECT_ROOT


def test_sql_migrations_clean_encoding_and_syntax() -> None:
    migrations_dir = PROJECT_ROOT / "supabase" / "migrations"
    sql_files = sorted(migrations_dir.glob("*.sql"))
    assert len(sql_files) >= 2

    for path in sql_files:
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{path.name} must not contain a UTF-8 BOM"
        text = raw.decode("utf-8")

        for idx, ch in enumerate(text):
            code = ord(ch)
            assert ch == "\n" or (32 <= code <= 126), (
                f"{path.name} contains invalid/non-ASCII char {hex(code)} at offset {idx}"
            )

        dollar_count = text.count("$$")
        assert dollar_count > 0 and dollar_count % 2 == 0, (
            f"{path.name} has unbalanced $$ dollar-quote delimiters ({dollar_count})"
        )

        no_comments = re.sub(r"--.*", "", text)
        in_str = False
        in_dollar = False
        paren_depth = 0
        i = 0
        while i < len(no_comments):
            if not in_str and no_comments[i : i + 2] == "$$":
                in_dollar = not in_dollar
                i += 2
                continue
            if no_comments[i] == "'":
                if in_str and i + 1 < len(no_comments) and no_comments[i + 1] == "'":
                    i += 2
                    continue
                in_str = not in_str
            elif not in_str:
                if no_comments[i] == "(":
                    paren_depth += 1
                elif no_comments[i] == ")":
                    paren_depth -= 1
                    assert paren_depth >= 0, f"{path.name} has unmatched ')'"
            i += 1

        assert not in_str, f"{path.name} has an unclosed single-quoted string"
        assert not in_dollar, f"{path.name} has an unclosed $$ block"
        assert paren_depth == 0, f"{path.name} has unbalanced parentheses ({paren_depth})"
