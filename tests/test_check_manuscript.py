"""Tests for scripts/check_manuscript.py. Every number, term and id here is synthetic."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unicodedata
from importlib.util import find_spec
from pathlib import Path

import pytest

from scripts import check_manuscript as cm

ROOT = Path(__file__).resolve().parents[1]
LEDGER = """number_id,metric_name,value,unit
rev3/Demo/mean/sharpe,sharpe,0.6078,
rev3/Demo/mean/mdd_pct,mdd_pct,-12.3456,
rev3/Demo/mean/turnover,turnover,0.01493,
rev3/Demo/mean/total_bars,total_bars,19728.0,
rev3/Demo/mean/tiny,tiny,-0.0000016639,
rev3/Demo/mean/broken,broken,nan,
T9.1_DEMO_CAGR,demo,-55.555,%
"""
CONFIG = {
    "forbidden_numbers": [{"value": "123.45", "note": "synthetic"}, {"value": "67.8", "unit": "%"}],
    "forbidden_terms": [
        {"term": "OldNet"},
        {"term": "7×9"},
        {"term": "옛 토론"},
        {"regex": r"약\s*12개"},
    ],
}


@pytest.fixture
def ledger(tmp_path: Path) -> dict:
    path = tmp_path / "ledger.csv"
    path.write_text(LEDGER, encoding="utf-8")
    return cm.load_ledger(path)


def run(text: str, ledger: dict, **overrides) -> cm.Report:
    return cm.check_document(cm.Document("m.md", [text]), cm.parse_config({**CONFIG, **overrides}), ledger)


def kinds(report: cm.Report) -> list:
    return [v.kind for v in report.violations]


@pytest.mark.parametrize(
    "text",
    ["수익 123.45 달성", "수익은 123.450이다", "**123.45**", "값 −123.45", "값１２３.４５", "1.0,123.45,2.0", "67.8%", r"67.8\%"],
)
def test_forbidden_number_is_found(text: str, ledger: dict) -> None:
    assert kinds(run(text, ledger)) == [cm.FORBIDDEN_NUMBER]


@pytest.mark.parametrize("text", ["1123.45", "123.456", "123.4", "67.8 ms", "v123.45", "0.123.45", "2026-12-20"])
def test_similar_numbers_are_not_forbidden(text: str, ledger: dict) -> None:
    assert kinds(run(text, ledger)) == []


@pytest.mark.parametrize(
    "text",
    ["oldnet 사용", "OldNet-V2", "OldNetV2", "7x9 입력", "7 × 9 입력", "7X9", "옛토론", "옛  토론", "옛 토\n론", "약 12개",
     unicodedata.normalize("NFD", "옛 토론")],
)
def test_outdated_term_is_found(text: str, ledger: dict) -> None:
    assert kinds(run(text, ledger)) == [cm.FORBIDDEN_TERM]


@pytest.mark.parametrize("text", ["GoldNet", "17x9", "7x90", "검토 토론"])
def test_similar_terms_are_not_outdated(text: str, ledger: dict) -> None:
    assert kinds(run(text, ledger)) == []


@pytest.mark.parametrize(
    "text",
    [
        "샤프 0.61 [[rev3/Demo/mean/sharpe]]",
        "샤프 0.608 (출처: rev3/Demo/mean/sharpe).",
        "rev3/Demo/mean/sharpe = 0.61",
        "`rev3/Demo/mean/sharpe`는 0.61이다",
        "| rev3/Demo/mean/sharpe | 0.61 | rev3/Demo/mean/mdd_pct | -12.35 |",
        "| 0.61 | rev3/Demo/mean/sharpe | -12.35 | rev3/Demo/mean/mdd_pct |",
        "| rev3/Demo/mean/sharpe | 0.61 |\n| rev3/Demo/mean/mdd_pct | -12.35 |",
        "MDD −12.3% [[rev3/Demo/mean/mdd_pct]]",
        "회전율 1.49% [[rev3/Demo/mean/turnover]]",
        "총 19,728개 [[rev3/Demo/mean/total_bars]]",
        "-1.66e-6 [[rev3/Demo/mean/tiny]]",
        "-1.66×10⁻⁶ [[rev3/Demo/mean/tiny]]",
        "0.61 ± 0.05 [[rev3/Demo/mean/sharpe]]",
        r"0.01 [[rev3/Demo/mean/turnover]], 19728 rev3/Demo/mean/total\_bars",
        "샤프는 0.61\n[[rev3/Demo/mean/sharpe]]",
        "CAGR -55.56% [[T9.1_DEMO_CAGR]]",
    ],
)
def test_matching_citation_passes(text: str, ledger: dict) -> None:
    report = run(text, ledger)
    assert report.violations == []
    assert report.cited_ids >= 1


@pytest.mark.parametrize(
    "text",
    [
        "0.62 [[rev3/Demo/mean/sharpe]]",
        "0.60 [[rev3/Demo/mean/sharpe]]",  # truncated, not rounded
        "12.35 [[rev3/Demo/mean/mdd_pct]]",  # sign lost
        "0.61% [[rev3/Demo/mean/sharpe]]",
        "1.49 [[rev3/Demo/mean/turnover]]",
        "0.1 [[rev3/Demo/mean/broken]]",
        "| rev3/Demo/mean/sharpe | 0.61 | rev3/Demo/mean/mdd_pct | 0.61 |",
    ],
)
def test_wrong_value_is_reported(text: str, ledger: dict) -> None:
    assert kinds(run(text, ledger)) == [cm.VALUE_MISMATCH]


@pytest.mark.parametrize("text", ["0.61 [[rev3/Demo/mean/typo]]", "0.61 rev3/Demo/typo", "0.61 T9.9_NONE_X", "0.61 [[typo]]"])
def test_unknown_id_is_reported(text: str, ledger: dict) -> None:
    assert kinds(run(text, ledger)) == [cm.UNKNOWN_ID]


def test_citation_without_value_is_reported(ledger: dict) -> None:
    assert kinds(run("근거는 rev3/Demo/mean/sharpe 행이다", ledger)) == [cm.ID_WITHOUT_VALUE]
    assert kinds(run("0.61 [[rev3/Demo/mean/sharpe]] [[rev3/Demo/mean/turnover]]", ledger)) == [cm.ID_WITHOUT_VALUE]


def test_paths_and_references_are_not_citations(ledger: dict) -> None:
    assert run("runs/rev3/demo/metrics.json, 문헌 [[12]], rev3/Demo/*, CH9_REF_*", ledger).cited_ids == 0


def test_numbers_inside_ids_are_not_forbidden_numbers(ledger: dict) -> None:
    report = run("-55.56% T9.1_DEMO_CAGR", ledger, forbidden_numbers=[{"value": "9.1"}, {"value": "1"}])
    assert report.violations == []


def test_min_decimals(ledger: dict) -> None:
    text = "1 [[rev3/Demo/mean/sharpe]], 19728 [[rev3/Demo/mean/total_bars]]"
    assert kinds(run(text, ledger)) == []
    assert kinds(run(text, ledger, min_decimals=2)) == [cm.VALUE_MISMATCH]


def test_allow_applies_only_to_its_rule_and_line(ledger: dict) -> None:
    allow = [{"rule": "OldNet", "line_contains": "선행 연구", "reason": "이름만 언급"}]
    report = run("선행 연구의 OldNet\n본 연구의 OldNet\n선행 연구의 7x9", ledger, allow=allow)
    assert report.allowed == 1
    assert [v.message for v in report.violations] == ["OldNet", "7x9"]


def test_locations() -> None:
    document = cm.Document("m.txt", ["첫 줄\r\n둘째 OldNet"])
    assert document.location(document.text.index("OldNet")) == "m.txt:2:4"
    paged = cm.Document("m.pdf", ["a\nb", "c\nd OldNet"], paged=True)
    assert paged.location(paged.text.index("OldNet")) == "m.pdf:p2:2:3"


@pytest.mark.parametrize(
    "config",
    [
        [],
        {"forbidden_numbers": []},
        {**CONFIG, "forbiden_terms": []},
        {**CONFIG, "forbidden_numbers": [{"value": "약 3"}]},
        {**CONFIG, "forbidden_numbers": [{"value": "3", "unit": "ms"}]},
        {**CONFIG, "forbidden_terms": [{"term": " "}]},
        {**CONFIG, "forbidden_terms": [{"regex": "("}]},
        {**CONFIG, "forbidden_terms": [{"regex": "a*"}]},
        {**CONFIG, "allow": [{"rule": "OldNet", "line_contains": "x"}]},
        {**CONFIG, "allow": [{"rule": "없음", "line_contains": "x", "reason": "y"}]},
    ],
)
def test_invalid_config_is_rejected(config: object) -> None:
    with pytest.raises(cm.CheckError):
        cm.parse_config(config)


@pytest.mark.parametrize("content", ["", "number_id,value\n", "number_id\na\n", "number_id,value\na,1\na,2\n"])
def test_invalid_ledger_is_rejected(content: str, tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(cm.CheckError):
        cm.load_ledger(path)


def test_repository_files_load() -> None:
    cm.load_config(ROOT / "configs" / "manuscript_check.example.json")
    for name in ("numbers.csv", "numbers_rev3.csv"):
        ledger = cm.load_ledger(ROOT / "ledger" / name)
        text = "\n".join(ledger)
        cited = [number_id for _, _, number_id in cm.find_ids(text, {}, cm.DEFAULT_ID_PATTERN)]
        assert cited == list(ledger)  # every real id has the default form


@pytest.fixture
def files(tmp_path: Path) -> dict:
    paths = {name: tmp_path / name for name in ("ledger.csv", "config.json", "good.md", "bad.txt")}
    paths["ledger.csv"].write_text(LEDGER, encoding="utf-8")
    paths["config.json"].write_text(json.dumps(CONFIG), encoding="utf-8")
    paths["good.md"].write_text("샤프 0.61 [[rev3/Demo/mean/sharpe]]", encoding="utf-8")
    paths["bad.txt"].write_text("옛 토론을 쓴다\n샤프 0.99 [[rev3/Demo/mean/sharpe]]", encoding="cp949")
    return paths


def cli(files: dict, *manuscripts: Path, extra: tuple = ()) -> int:
    options = ["--ledger", str(files["ledger.csv"]), "--config", str(files["config.json"]), *extra]
    return cm.main([*map(str, manuscripts), *options])


def test_exit_codes_and_output(files: dict, tmp_path: Path, capsys) -> None:
    assert cli(files, files["good.md"]) == 0
    capsys.readouterr()
    assert cli(files, files["good.md"], files["bad.txt"]) == 1
    out = capsys.readouterr().out
    assert f"{files['bad.txt']}:1:1: [{cm.FORBIDDEN_TERM}]" in out
    assert f"{files['bad.txt']}:2:4: [{cm.VALUE_MISMATCH}]" in out
    assert cli(files, tmp_path / "missing.md") == 2
    assert cli(files, tmp_path / "missing.pdf") == 2
    assert cli(files, files["config.json"]) == 2


def test_skipped_checks_are_announced(files: dict, tmp_path: Path, capsys) -> None:
    files["config.json"].write_text('{"forbidden_numbers": [], "forbidden_terms": []}', encoding="utf-8")
    plain = tmp_path / "plain.md"
    plain.write_text("본문", encoding="utf-8")
    assert cli(files, plain) == 0
    assert capsys.readouterr().out.count("주의:") == 3
    assert cli(files, plain, extra=("--require-ids",)) == 1


def test_runs_as_a_script(files: dict) -> None:
    command = [sys.executable, str(ROOT / "scripts" / "check_manuscript.py"), str(files["bad.txt"])]
    command += ["--ledger", str(files["ledger.csv"]), "--config", str(files["config.json"])]
    assert subprocess.run(command, capture_output=True).returncode == 1


def _pdf(lines: list) -> bytes:
    """One page per line of ASCII text."""
    count = len(lines)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, line in enumerate(lines):
        stream = f"BT /F1 12 Tf 72 700 Td ({line}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("ascii")


@pytest.mark.parametrize("extractor", ["pdftotext", "pypdf"])
def test_pdf(extractor: str, files: dict, tmp_path: Path, capsys, monkeypatch) -> None:
    if not (shutil.which("pdftotext") if extractor == "pdftotext" else find_spec("pypdf")):
        pytest.skip(f"{extractor} is not installed")
    if extractor == "pypdf":
        monkeypatch.setattr(cm.shutil, "which", lambda name: None)
    pdf = tmp_path / "m.pdf"
    pdf.write_bytes(_pdf(["Sharpe 0.61 rev3/Demo/mean/sharpe", "We use OldNet here"]))
    assert cli(files, pdf) == 1
    out = capsys.readouterr().out
    assert f"{pdf}:p2:" in out
    assert f"[{cm.FORBIDDEN_TERM}] OldNet" in out
    assert "위반 1건, 대조한 number_id 1개" in out
    pdf.write_bytes(b"not a pdf")
    assert cli(files, pdf) == 2
