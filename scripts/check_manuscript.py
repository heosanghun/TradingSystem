"""
Check a thesis manuscript before submission.

Three checks, each reported with its location:
1. forbidden numbers, listed in a private JSON config;
2. outdated terms, listed in the same config;
3. every number_id cited in the manuscript exists in the ledger CSV, and the value written
   next to it equals the ledger value at the written precision.

The config is private and stays out of the repository. All inputs are only read.
Exit code: 0 no violation, 1 violations found, 2 the check could not run.
Usage: docs/MANUSCRIPT_CHECK.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

FORBIDDEN_NUMBER = "금지수치"
FORBIDDEN_TERM = "구판용어"
UNKNOWN_ID = "원장에없는ID"
VALUE_MISMATCH = "값불일치"
ID_WITHOUT_VALUE = "값없는ID"

TEXT_SUFFIXES = (".txt", ".md")

# Forms used by ledger/numbers_rev3.csv (rev3/...) and ledger/numbers.csv (T6.8_..., CH6_...).
# Tokens of this form are treated as citations even when the ledger does not contain them.
DEFAULT_ID_PATTERN = r"rev3/[A-Za-z0-9_./-]+|T\d+\.\d+_[A-Za-z0-9_.]+|CH\d+_[A-Za-z0-9_.]+"

# One character to one character, so positions stay valid.
_CHAR_MAP = str.maketrans(
    {
        "−": "-", "–": "-", "‒": "-", "﹣": "-", "－": "-",
        "×": "x", "✕": "x", "╳": "x",
        "％": "%", "．": ".", "，": ",", "＋": "+", "\u00a0": " ",
        **{chr(0xFF10 + i): str(i) for i in range(10)},
    }
)
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")

_NUMBER_RE = re.compile(
    r"""
    (?<![A-Za-z0-9])(?<!\d\.)
    (?P<sign>(?<![A-Za-z0-9)\]%])[+-])?
    (?P<mantissa>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)
    (?!\d|\.\d)
    (?:[eE](?P<exp>[+-]?\d{1,3})
      |\s?x\s?10(?:\^\{?(?P<pow>-?\d{1,3})\}?|(?P<sup>⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3})))?
    (?P<percent>[ \t]?\\?%p?|[ \t]?퍼센트)?
    """,
    re.VERBOSE,
)
_UNIT_RE = r"(?:[ \t]?(?:ms|초|개|건|배|회|bars|bp))?"
_GAP_BEFORE_ID = re.compile(
    _UNIT_RE + r"[\s|()\[{`*$\"']*(?:(?:출처|number_id)\s*[:=]?\s*)?[`*\"']*"
)
_GAP_AFTER_ID = re.compile(r"[`*\"')\]}]*(?:은|는|이|가)?[\s|()\[{`*$\"':=]*")
_PLUS_MINUS_RE = re.compile(r"\s*(?:±|\+/-|\\pm)\s*")


class CheckError(Exception):
    """The check cannot run: unreadable input, invalid config or invalid ledger."""


@dataclass(frozen=True)
class Violation:
    kind: str
    offset: int
    end: int
    message: str


@dataclass(frozen=True)
class NumberToken:
    start: int
    end: int
    raw: str
    value: Decimal
    tolerance: Decimal
    decimals: int
    percent: bool


@dataclass(frozen=True)
class Rule:
    name: str
    note: str
    pattern: Optional[re.Pattern] = None
    value: Optional[Decimal] = None
    percent_only: bool = False


@dataclass(frozen=True)
class Allowance:
    rule: str
    line_contains: str


@dataclass
class Config:
    numbers: List[Rule] = field(default_factory=list)
    terms: List[Rule] = field(default_factory=list)
    allow: List[Allowance] = field(default_factory=list)
    id_pattern: str = DEFAULT_ID_PATTERN
    min_decimals: int = 0


@dataclass(frozen=True)
class LedgerRow:
    value: Optional[Decimal]
    raw_value: str
    in_percent: bool


@dataclass
class Report:
    violations: List[Violation]
    allowed: int
    cited_ids: int


def normalize(text: str) -> str:
    """Compose Hangul and unify minus signs, multiplication signs and full-width digits."""
    return unicodedata.normalize("NFC", text).translate(_CHAR_MAP)


class Document:
    """Manuscript text plus the mapping from an offset to page, line and column."""

    def __init__(self, name: str, pages: Sequence[str], paged: bool = False) -> None:
        self.name = name
        self.paged = paged
        self.notices: List[str] = []
        pages = [normalize(p.replace("\r\n", "\n").replace("\r", "\n")) for p in pages]
        self.text = "\n".join(pages)
        self._page_starts: List[int] = []
        position = 0
        for page in pages:
            self._page_starts.append(position)
            position += len(page) + 1
        self._line_starts = [0] + [m.end() for m in re.finditer("\n", self.text)]

    def location(self, offset: int) -> str:
        line = bisect_right(self._line_starts, offset)
        column = offset - self._line_starts[line - 1] + 1
        if not self.paged:
            return f"{self.name}:{line}:{column}"
        page = bisect_right(self._page_starts, offset)
        first_line = bisect_right(self._line_starts, self._page_starts[page - 1])
        return f"{self.name}:p{page}:{line - first_line + 1}:{column}"

    def lines_at(self, start: int, end: int) -> str:
        """All lines touched by the span."""
        left = self.text.rfind("\n", 0, start) + 1
        right = self.text.find("\n", max(start, end - 1))
        return self.text[left : right if right != -1 else len(self.text)]

    def excerpt(self, start: int, end: int, margin: int = 30) -> str:
        return " ".join(self.text[max(0, start - margin) : end + margin].split())


def _pdf_pages(path: Path) -> Tuple[List[str], str]:
    if shutil.which("pdftotext"):
        done = subprocess.run(
            ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"], capture_output=True
        )
        if done.returncode != 0:
            raise CheckError(f"PDF를 읽지 못함: {path}: {done.stderr.decode('utf-8', 'replace').strip()}")
        pages = done.stdout.decode("utf-8", "replace").split("\f")
        return (pages[:-1] if len(pages) > 1 else pages), "pdftotext"
    try:
        from pypdf import PdfReader
    except ImportError:
        raise CheckError(
            "PDF 검사에는 pdftotext(poppler) 또는 pypdf가 필요함. "
            "`pip install pypdf`로 설치하거나 원고를 txt/md로 저장해 검사"
        ) from None
    try:
        return [page.extract_text() or "" for page in PdfReader(str(path)).pages], "pypdf"
    except Exception as exc:  # pypdf raises many unrelated types on damaged files
        raise CheckError(f"PDF를 읽지 못함: {path}: {exc}") from exc


def load_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        if not path.is_file():
            raise CheckError(f"파일이 없음: {path}")
        pages, extractor = _pdf_pages(path)
        document = Document(str(path), pages, paged=True)
        document.notices.append(f"PDF 본문을 {extractor}로 추출함. 그림 속 글자는 검사하지 못함")
        empty = [str(i) for i, page in enumerate(pages, 1) if not page.strip()]
        if empty:
            document.notices.append(f"글자를 추출하지 못한 쪽: {', '.join(empty)}")
    elif suffix in TEXT_SUFFIXES:
        raw = path.read_bytes()
        try:
            text, encoding = raw.decode("utf-8-sig"), "utf-8"
        except UnicodeDecodeError:
            try:
                text, encoding = raw.decode("cp949"), "cp949"
            except UnicodeDecodeError:
                raise CheckError(f"UTF-8도 CP949도 아닌 파일: {path}") from None
        document = Document(str(path), [text])
        if encoding != "utf-8":
            document.notices.append(f"{encoding}로 읽음")
    else:
        raise CheckError(f"지원하지 않는 형식: {path} (txt, md, pdf만 가능)")
    if not document.text.strip():
        raise CheckError(f"검사할 글자가 없음: {path}")
    return document


def _term_pattern(term: str) -> re.Pattern:
    """
    Case-insensitive pattern. A space in the term matches any or no whitespace, and Hangul
    words may be broken by a line end, as happens in text extracted from a PDF.
    """
    term = normalize(term).strip()
    parts: List[str] = []
    for i, char in enumerate(term):
        if char.isspace():
            if not term[i - 1].isspace():
                parts.append(r"\s*")
            continue
        if i and "가" <= char <= "힣" and "가" <= term[i - 1] <= "힣":
            parts.append(r"(?:[ \t]*\n[ \t]*)?")
        if char == "x" and re.search(r"\d\s*$", term[:i]) and re.match(r"\s*\d", term[i + 1 :]):
            parts.append(r"\s*x\s*")
        else:
            parts.append(re.escape(char))
    pattern = "".join(parts)
    if term[0].isascii() and term[0].isalnum():
        pattern = r"(?<![A-Za-z0-9])" + (r"(?<!\d[.,])" if term[0].isdigit() else "") + pattern
    if term[-1].isdigit():
        pattern += r"(?![.,]?\d)"
    return re.compile(pattern, re.IGNORECASE)


def _entries(data: dict, key: str, allowed: set) -> List[dict]:
    entries = data.get(key, [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise CheckError(f"설정 {key}는 객체의 목록이어야 함")
    for entry in entries:
        if set(entry) - allowed:
            raise CheckError(f"설정 {key}에 모르는 항목: {sorted(set(entry) - allowed)}")
    return entries


def parse_config(data: object) -> Config:
    if not isinstance(data, dict):
        raise CheckError("설정 파일의 최상위는 객체여야 함")
    known = {"forbidden_numbers", "forbidden_terms", "allow", "id_pattern", "min_decimals"}
    if set(data) - known:
        raise CheckError(f"설정에 모르는 항목: {sorted(set(data) - known)}")
    for key in ("forbidden_numbers", "forbidden_terms"):
        if key not in data:
            raise CheckError(f"설정에 {key}가 없음. 검사할 항목이 없으면 빈 목록 []을 적음")

    config = Config()
    for entry in _entries(data, "forbidden_numbers", {"value", "unit", "note"}):
        raw = str(entry.get("value", "")).strip()
        token = _NUMBER_RE.fullmatch(normalize(raw))
        if not token:
            raise CheckError(f"금지 수치를 숫자로 읽지 못함: {raw!r}")
        if entry.get("unit") not in (None, "%"):
            raise CheckError(f"금지 수치의 unit은 %만 가능함: {raw!r}")
        parsed = _number_token(token)
        config.numbers.append(
            Rule(
                name=raw,
                note=str(entry.get("note", "")),
                value=abs(parsed.value),
                percent_only=entry.get("unit") == "%" or parsed.percent,
            )
        )
    for entry in _entries(data, "forbidden_terms", {"term", "regex", "note"}):
        if ("term" in entry) == ("regex" in entry):
            raise CheckError("구판 용어마다 term과 regex 중 하나만 적어야 함")
        name = entry.get("term", entry.get("regex"))
        if not isinstance(name, str) or not name.strip():
            raise CheckError("빈 구판 용어가 있음")
        if "term" in entry:
            pattern = _term_pattern(name)
        else:
            try:
                pattern = re.compile(normalize(name), re.IGNORECASE)
            except re.error as exc:
                raise CheckError(f"정규식 오류: {name!r}: {exc}") from exc
            if pattern.search(""):
                raise CheckError(f"빈 문자열과 일치하는 정규식: {name!r}")
        config.terms.append(Rule(name=name, note=str(entry.get("note", "")), pattern=pattern))

    names = {rule.name for rule in config.numbers + config.terms}
    for entry in _entries(data, "allow", {"rule", "line_contains", "reason"}):
        if not all(isinstance(entry.get(k), str) and entry[k].strip() for k in ("rule", "line_contains", "reason")):
            raise CheckError("allow 항목에는 rule, line_contains, reason이 모두 필요함")
        if entry["rule"] not in names:
            raise CheckError(f"allow가 가리키는 규칙이 없음: {entry['rule']!r}")
        config.allow.append(Allowance(entry["rule"], normalize(entry["line_contains"])))

    config.id_pattern = data.get("id_pattern", DEFAULT_ID_PATTERN)
    try:
        re.compile(config.id_pattern)
    except (re.error, TypeError) as exc:
        raise CheckError(f"id_pattern 오류: {exc}") from exc
    config.min_decimals = data.get("min_decimals", 0)
    if type(config.min_decimals) is not int or config.min_decimals < 0:
        raise CheckError("min_decimals는 0 이상의 정수여야 함")
    return config


def load_config(path: Path) -> Config:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CheckError(f"설정 파일을 읽지 못함: {path}: {exc}") from exc
    return parse_config(data)


def load_ledger(path: Path) -> Dict[str, LedgerRow]:
    rows: Dict[str, LedgerRow] = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = {"number_id", "value"} - set(reader.fieldnames or ())
            if missing:
                raise CheckError(f"원장에 필요한 열이 없음: {sorted(missing)}")
            for row in reader:
                number_id = (row["number_id"] or "").strip()
                if not number_id:
                    raise CheckError(f"원장 {reader.line_num}행에 number_id가 없음")
                if number_id in rows:
                    raise CheckError(f"원장에 중복된 number_id: {number_id}")
                raw_value = (row["value"] or "").strip()
                try:
                    value: Optional[Decimal] = Decimal(raw_value)
                    if not value.is_finite():
                        value = None
                except InvalidOperation:
                    value = None
                name = (row.get("metric_name") or number_id).lower()
                in_percent = (row.get("unit") or "").strip() == "%" or name.endswith("_pct")
                rows[number_id] = LedgerRow(value, raw_value, in_percent)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise CheckError(f"원장을 읽지 못함: {path}: {exc}") from exc
    if not rows:
        raise CheckError(f"원장에 행이 없음: {path}")
    return rows


def _number_token(match: re.Match) -> NumberToken:
    mantissa = match["mantissa"].replace(",", "")
    decimals = len(mantissa.partition(".")[2])
    exponent = int(match["exp"] or match["pow"] or (match["sup"] or "0").translate(_SUPERSCRIPTS))
    value = Decimal(mantissa).scaleb(exponent)
    return NumberToken(
        start=match.start(),
        end=match.end(),
        raw=match.group().strip(),
        value=-value if match["sign"] == "-" else value,
        tolerance=Decimal("0.5").scaleb(exponent - decimals),
        decimals=decimals,
        percent=bool(match["percent"]),
    )


def find_ids(text: str, ledger: Dict[str, LedgerRow], id_pattern: str) -> List[Tuple[int, int, str]]:
    """Citations as (start, end, number_id): `[[id]]`, a ledger id, or a token shaped like one."""
    shape = re.compile(id_pattern)
    found = []
    # A backslash before an underscore is Markdown or LaTeX escaping.
    token_re = r"(?:[A-Za-z0-9_./-]|\\_)+"
    for match in re.finditer(rf"\[\[\s*({token_re})\s*\]\]|(?<![\w/\\.-]){token_re}", text, re.ASCII):
        if match[1]:
            number_id = match[1].replace("\\_", "_")
            if re.search("[A-Za-z]", number_id):  # `[[12]]` is a literature reference
                found.append((match.start(), match.end(), number_id))
            continue
        if match.group()[-1] in "/_" and text.startswith("*", match.end()):
            continue  # a family of ids, `rev3/1A/*` or `CH6_REF_*`
        token = match.group().rstrip("./-")
        # Markdown emphasis, `_id_`.
        lead = len(token) - len(token.lstrip("_"))
        if lead:
            token = token.strip("_")
        number_id = token.replace("\\_", "_")
        if number_id in ledger or shape.fullmatch(number_id):
            start = match.start() + lead
            found.append((start, start + len(token), number_id))
    return found


def _pair_values(
    text: str, ids: List[Tuple[int, int, str]], tokens: List[NumberToken]
) -> List[Optional[NumberToken]]:
    """
    Find the value written for each citation: the number directly before or directly after it.

    All citations on a line are read in the same direction, set by the first one, so that a
    table row `id | value | id | value` is not paired across cells. A neighbouring line is
    used only when the citation has no value on its own line.
    """
    starts = [t.start for t in tokens]

    def before(start: int) -> Optional[NumberToken]:
        i = bisect_right(starts, start) - 1
        if i < 0 or not _GAP_BEFORE_ID.fullmatch(text, tokens[i].end, start):
            return None
        # "mean ± deviation [[id]]" cites the mean.
        if i and _PLUS_MINUS_RE.fullmatch(text, tokens[i - 1].end, tokens[i].start):
            i -= 1
        return tokens[i]

    def after(end: int) -> Optional[NumberToken]:
        i = bisect_right(starts, end - 1)
        if i < len(tokens) and _GAP_AFTER_ID.fullmatch(text, end, tokens[i].start):
            return tokens[i]
        return None

    def same_line(a: int, b: int) -> bool:
        return "\n" not in text[a:b]

    def next_line(a: int, b: int) -> bool:
        return text.count("\n", a, b) == 1 and "|" not in text[a:b]

    result: List[Optional[NumberToken]] = []
    reads_before = False
    previous_end = None
    for start, end, _ in ids:
        left, right = before(start), after(end)
        if previous_end is None or not same_line(previous_end, start):
            reads_before = left is not None and same_line(left.end, start)
        previous_end = end
        if reads_before:
            result.append(left if left and same_line(left.end, start) else None)
        elif right and same_line(end, right.start):
            result.append(right)
        elif left and next_line(left.end, start):
            result.append(left)
        elif right and next_line(end, right.start):
            result.append(right)
        else:
            result.append(None)
    return result


def check_document(document: Document, config: Config, ledger: Dict[str, LedgerRow]) -> Report:
    text = document.text
    violations: List[Violation] = []
    allowed = 0
    ids = find_ids(text, ledger, config.id_pattern)
    id_starts = [start for start, _, _ in ids]

    def inside_id(position: int) -> bool:
        i = bisect_right(id_starts, position) - 1
        return i >= 0 and position < ids[i][1]

    tokens = [_number_token(m) for m in _NUMBER_RE.finditer(text) if not inside_id(m.start())]

    def add_rule_hit(kind: str, rule: Rule, start: int, end: int, shown: str) -> None:
        nonlocal allowed
        lines = document.lines_at(start, end)
        if any(a.rule == rule.name and a.line_contains in lines for a in config.allow):
            allowed += 1
            return
        note = f" ({rule.note})" if rule.note else ""
        violations.append(Violation(kind, start, end, f"{' '.join(shown.split())}{note}"))

    for token in tokens:
        for rule in config.numbers:
            if abs(token.value) == rule.value and (token.percent or not rule.percent_only):
                add_rule_hit(FORBIDDEN_NUMBER, rule, token.start, token.end, token.raw)
    for rule in config.terms:
        for match in rule.pattern.finditer(text):
            if match.group():
                add_rule_hit(FORBIDDEN_TERM, rule, match.start(), match.end(), match.group())

    for (start, end, number_id), token in zip(ids, _pair_values(text, ids, tokens)):
        row = ledger.get(number_id)
        if row is None:
            violations.append(Violation(UNKNOWN_ID, start, end, number_id))
            continue
        if token is None:
            violations.append(
                Violation(ID_WITHOUT_VALUE, start, end, f"{number_id}: 바로 앞이나 뒤에 대조할 값이 없음")
            )
            continue
        if row.value is None:
            violations.append(
                Violation(VALUE_MISMATCH, start, end, f"{number_id}: 원장 값이 숫자가 아님 ({row.raw_value!r})")
            )
            continue
        # A fraction in the ledger may be written as a percentage.
        expected = row.value * 100 if token.percent and not row.in_percent else row.value
        if abs(expected - token.value) > token.tolerance:
            message = f"{number_id}: 원고 {token.raw}, 원장 {row.raw_value}"
        elif token.decimals < config.min_decimals and token.value != expected:
            message = f"{number_id}: 원고 {token.raw}, 소수 {config.min_decimals}자리 이상 필요"
        else:
            continue
        violations.append(Violation(VALUE_MISMATCH, token.start, token.end, message))

    violations.sort(key=lambda v: (v.offset, v.kind))
    return Report(violations, allowed, len(ids))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="논문 원고의 금지 수치, 구판 용어, number_id를 검사")
    parser.add_argument("manuscripts", nargs="+", type=Path, help="원고 파일 (txt, md, pdf)")
    parser.add_argument("--ledger", required=True, type=Path, help="원장 CSV")
    parser.add_argument("--config", required=True, type=Path, help="비공개 검사 설정 JSON")
    parser.add_argument("--require-ids", action="store_true", help="number_id가 하나도 없는 원고를 위반으로 처리")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # a CP949 console lacks some characters

    try:
        config = load_config(args.config)
        ledger = load_ledger(args.ledger)
        documents = [load_document(path) for path in args.manuscripts]
    except (CheckError, OSError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2

    if not config.numbers:
        print("주의: 설정에 금지 수치가 없어 금지 수치 검사를 하지 않음")
    if not config.terms:
        print("주의: 설정에 구판 용어가 없어 구판 용어 검사를 하지 않음")

    total = 0
    for document in documents:
        report = check_document(document, config, ledger)
        for notice in document.notices:
            print(f"주의: {document.name}: {notice}")
        for v in report.violations:
            print(f"{document.location(v.offset)}: [{v.kind}] {v.message} | {document.excerpt(v.offset, v.end)}")
        count = len(report.violations)
        if not report.cited_ids:
            if args.require_ids:
                count += 1
                print(f"{document.name}: [{ID_WITHOUT_VALUE}] 원고에 number_id가 하나도 없음")
            else:
                print(f"주의: {document.name}: number_id가 없어 원장 대조를 하지 않음")
        print(
            f"{document.name}: 위반 {count}건, 대조한 number_id {report.cited_ids}개, "
            f"allow로 넘어간 항목 {report.allowed}건"
        )
        total += count
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
