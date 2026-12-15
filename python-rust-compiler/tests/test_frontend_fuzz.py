import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from py_rust.compiler.driver import CompilerDriver

RUSTC_BIN = shutil.which("rustc")


@settings(max_examples=150, deadline=None)
@given(source=st.text(max_size=160))
def test_arbitrary_text_never_crashes_frontend(source: str) -> None:
    CompilerDriver().check(source)


@settings(max_examples=150, deadline=None)
@given(
    tokens=st.lists(
        st.sampled_from(
            [
                "fn",
                "main",
                "let",
                "mut",
                "if",
                "else",
                "match",
                "loop",
                "break",
                "true",
                "false",
                "i32",
                "String",
                "->",
                "=>",
                "{",
                "}",
                "(",
                ")",
                "[",
                "]",
                ";",
                ",",
                ":",
                "&",
                "&mut",
                "=",
                "==",
                "+",
                "-",
                "*",
                "/",
                "_",
                "0",
                '"text"',
            ]
        ),
        max_size=60,
    )
)
def test_malformed_rust_token_sequences_never_crash_frontend(tokens: list[str]) -> None:
    CompilerDriver().check(" ".join(tokens))


@settings(max_examples=5, deadline=None)
@given(source=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=48))
def test_cli_check_and_emit_c_never_raise_tracebacks(source: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        rs_file = Path(td) / "fuzz.rs"
        rs_file.write_text(source, encoding="utf-8")

        checked = subprocess.run(
            [sys.executable, "-m", "py_rust", "check", str(rs_file)],
            capture_output=True,
            text=True,
        )
        emitted = subprocess.run(
            [sys.executable, "-m", "py_rust", "build", str(rs_file), "--emit-c"],
            capture_output=True,
            text=True,
        )
        assert "Traceback" not in checked.stderr
        assert "Traceback" not in emitted.stderr
        assert checked.returncode in (0, 1)
        assert emitted.returncode in (0, 1)
        if checked.returncode == 0:
            assert emitted.returncode == 0, emitted.stderr
            assert emitted.stdout.strip()


@pytest.mark.skipif(RUSTC_BIN is None, reason="rustc is not installed")
@settings(max_examples=8, deadline=None, derandomize=True)
@given(
    start=st.integers(min_value=0, max_value=100),
    deltas=st.lists(st.integers(min_value=-10, max_value=10), max_size=6),
)
def test_generated_programs_match_vm_native_and_rustc(
    start: int,
    deltas: list[int],
) -> None:
    adjustments = "\n".join(f"    value += {delta};" for delta in deltas)
    source = f"""
fn compute(value: i32) -> i32 {{
    if value % 2 == 0 {{ value * 2 }} else {{ value + 3 }}
}}

fn main() {{
    let mut value = {start};
{adjustments}
    println!("{{}}", compute(value));
}}
"""
    driver = CompilerDriver()
    checked = driver.check(source)
    assert not checked.diagnostics.has_errors, checked.diagnostics.format_all()
    emitted = driver.compile(source)
    assert not emitted.diagnostics.has_errors, emitted.diagnostics.format_all()
    assert emitted.c_source

    vm_result, vm_output, vm_code = driver.run_interp(source)
    native_result, native_output, native_code = driver.run_native(source)
    assert not vm_result.diagnostics.has_errors, vm_result.diagnostics.format_all()
    assert not native_result.diagnostics.has_errors, native_result.diagnostics.format_all()

    value = start + sum(deltas)
    expected = f"{value * 2 if value % 2 == 0 else value + 3}\n"
    assert vm_output == expected
    assert native_output == expected

    with tempfile.TemporaryDirectory() as td:
        rs_file = Path(td) / "generated.rs"
        bin_file = Path(td) / ("generated.exe" if os.name == "nt" else "generated")
        rs_file.write_text(source)
        compiled = subprocess.run(
            [RUSTC_BIN, "--edition", "2021", str(rs_file), "-o", str(bin_file)],
            capture_output=True,
            text=True,
        )
        assert compiled.returncode == 0, compiled.stderr
        run = subprocess.run([str(bin_file)], capture_output=True, text=True)
        assert (vm_output, vm_code) == (run.stdout, run.returncode)
        assert (native_output, native_code) == (run.stdout, run.returncode)
