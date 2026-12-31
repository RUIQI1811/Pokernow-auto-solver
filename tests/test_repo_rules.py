"""Checks for mistakes that have already happened in this repo, more than once or against a
firm rule. Each failure names the line and what to write instead. The rule table in
CLAUDE.md says which rule each check stands for."""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
CODE = ("src", "scripts", "tests")


def files(folders: tuple[str, ...], *suffixes: str) -> list[Path]:
    return [
        p
        for d in folders
        for p in sorted((ROOT / d).rglob("*"))
        if p.suffix in suffixes and "_livetracker" not in p.parts  # vendored unchanged
    ]


def report(problems: list[str]) -> None:
    assert not problems, "\n" + "\n".join(problems)


# ------------------------------------------------------------------ text encoding
# `.open` on these is not a text file opened with the locale's encoding
NOT_TEXT_OPEN = {"os", "gzip", "zipfile", "tarfile", "webbrowser"}


def text_io_without_encoding(source: str) -> list[int]:
    """Lines that read or write a text file in the platform's default encoding. Not subprocess
    output: Windows' own tools really do answer in the local encoding."""
    bad = []
    for call in ast.walk(ast.parse(source)):
        if not isinstance(call, ast.Call):
            continue
        f = call.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
        owner = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else None
        kw = {k.arg: k.value for k in call.keywords}
        if "encoding" in kw or None in kw:  # None: **kwargs, cannot tell
            continue
        if name == "read_text":
            missing = not call.args
        elif name == "write_text":
            missing = len(call.args) < 2
        elif name == "open" and owner not in NOT_TEXT_OPEN:
            at = 0 if isinstance(f, ast.Attribute) else 1  # Path.open(mode) / open(path, mode)
            mode = kw.get("mode") or (call.args[at] if len(call.args) > at else None)
            missing = not (isinstance(mode, ast.Constant) and "b" in str(mode.value))
        else:
            continue
        if missing:
            bad.append(call.lineno)
    return sorted(bad)


def test_text_io_names_its_encoding():
    """Ruiqi's Windows PC defaults to GBK: text written or read without a named encoding breaks
    there and passes here (43e8fd5)."""
    report(
        [
            f'{p.relative_to(ROOT)}:{n}: add encoding="utf-8" (Windows defaults to GBK)'
            for p in files(CODE, ".py")
            for n in text_io_without_encoding(p.read_text(encoding="utf-8"))
        ]
    )


@pytest.mark.parametrize(
    ("line", "ok"),
    [
        ("p.read_text()", False),
        ("p.write_text(x)", False),
        ("open(p)", False),
        ("open(p, 'a')", False),
        ("p.open('a')", False),
        ("p.read_text(encoding='utf-8')", True),
        ("p.write_text(x, 'utf-8')", True),
        ("open(p, 'rb')", True),
        ("p.open(mode='wb')", True),
        ("subprocess.run(c, text=True)", True),
    ],
)
def test_the_encoding_check_itself(line, ok):
    assert text_io_without_encoding(line) == ([] if ok else [1])


# -------------------------------------------------------------------- suggest-only
ACTS_ON_A_PAGE = re.compile(
    r"\.click\(|dispatchEvent|stealth|webdriver"
    r"|(?:import|from)\s+(?:playwright|selenium|pyautogui|pynput|pydirectinput)"
)


def test_nothing_can_act_on_the_table():
    """Ruiqi clicks every action himself. An automatic mode was built once (e10b245) and
    dropped; its remains stayed importable for three weeks."""
    report(
        [
            f"{p.relative_to(ROOT)}:{n}: suggest-only: show the suggestion instead of acting on the page"
            for p in files(("src", "scripts", "userscripts"), ".py", ".js")
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if ACTS_ON_A_PAGE.search(line)
        ]
    )


BY_NAME = re.compile(r"taskkill\b.*/im\b|Stop-Process\b.*-Name|\bpkill\b|\bkillall\b", re.I)


def test_nothing_kills_a_program_by_name():
    """Live runs on a gto-server too: killing by name takes the suggestions down in the middle of a hand."""
    report(
        [
            f"{p.relative_to(ROOT)}:{n}: kill by PID (taskkill /F /T /PID), live has a gto-server of the same name"
            for p in files(("src", "scripts"), ".py", ".sh", ".cmd", ".ps1")
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if BY_NAME.search(line)
        ]
    )


# ------------------------------------------------------------ pointers to other files
REPO_PATH = re.compile(
    r"(?<![\w/\\.-])((?:docs|scripts|src|tests|userscripts)/[\w./-]+\.(?:md|py|js|json|sh)\b)"
)


READMES = ("README.md", "README.en.md")


def test_every_doc_is_linked_from_both_readmes():
    """The README listed what had been tried only up to phase 7 while the docs went on to phase 13."""
    report(
        [
            f"{readme}: no link to {doc}: add it, to the table of what has been tried if it is an experiment"
            for readme in READMES
            for doc in (p.relative_to(ROOT).as_posix() for p in files(("docs",), ".md"))
            if f"({doc})" not in (ROOT / readme).read_text(encoding="utf-8")
        ]
    )


def test_files_named_in_code_and_rules_exist():
    """A renamed doc left five dead pointers behind, two of them in error messages. The records
    in docs/ are not checked: they may name what existed then."""
    rules = [*(ROOT / f for f in ("CLAUDE.md", "AGENTS.md", *READMES)), *files((".claude",), ".md")]
    report(
        [
            f"{p.relative_to(ROOT)}:{n}: {name} does not exist: fix or drop the pointer"
            for p in [*rules, *files((*CODE, "userscripts"), ".py", ".js", ".sh")]
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            for name in REPO_PATH.findall(line)
            if not (ROOT / name).exists()
        ]
    )


# ---------------------------------------------------------------- ruff and GitHub
def test_ruff_is_clean():
    """What CI checks first. In the test run too, so that it is not forgotten before a push
    (87c0394, 99a2184, 8bc212c and ff86443 only fixed formatting)."""
    if importlib.util.find_spec("ruff") is None:
        pytest.skip('ruff is not installed: uv pip install -e ".[dev]"')
    for args in (["check"], ["format", "--check"]):
        out = subprocess.run(
            [sys.executable, "-m", "ruff", *args, *CODE],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert out.returncode == 0, f"run: ruff check --fix, then ruff format\n{out.stdout}{out.stderr}"


def test_no_long_runs_on_github():
    """Long runs belong on Ruiqi's PC (his choice, 2026-11-25; b972857 had put them on GitHub
    with a 350-minute limit)."""
    problems = []
    for p in sorted((ROOT / ".github" / "workflows").glob("*.y*ml")):
        text = p.read_text(encoding="utf-8")
        limits = [int(x) for x in re.findall(r"^    timeout-minutes: (\d+)\s*$", text, re.M)]
        jobs = len(re.findall(r"^    runs-on:", text, re.M))
        if len(limits) != jobs or any(x > 30 for x in limits):
            problems.append(f"{p.name}: give every job timeout-minutes of at most 30; long runs go on the PC")
    report(problems)
