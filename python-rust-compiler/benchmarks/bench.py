#!/usr/bin/env python3
"""Reproducible PyRust / rustc runtime and compiler-pipeline benchmarks."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
CLI_CODE = "from py_rust.compiler.cli import main; raise SystemExit(main())"

sys.path.insert(0, str(ROOT))

from py_rust.compiler.ast_nodes import Crate
from py_rust.compiler.borrow_checker import BorrowChecker
from py_rust.compiler.codegen_c import CCodeGenerator, compile_c_to_binary
from py_rust.compiler.diagnostics import DiagnosticBag
from py_rust.compiler.driver import CompilerDriver
from py_rust.compiler.ir import IRLowerer
from py_rust.compiler.lexer import Lexer
from py_rust.compiler.optimizer import IROptimizer
from py_rust.compiler.parser import Parser
from py_rust.compiler.resolver import NameResolver
from py_rust.compiler.type_checker import TypeChecker


INTERP_CODE = """
import io, json, statistics, sys, time
from pathlib import Path
from py_rust.compiler.driver import CompilerDriver
from py_rust.compiler.ir_vm import IRInterpreter, RustPanicError
p = Path(sys.argv[1])
repeats = int(sys.argv[2])
t0 = time.perf_counter()
result = CompilerDriver().compile_file(p)
compile_ms = (time.perf_counter() - t0) * 1000
if not result.success or result.ir_module is None:
    print(json.dumps({"status": "compile_failed", "compile_ms": round(compile_ms, 3),
                      "diagnostics": result.format_diagnostics()}))
    raise SystemExit(0)
samples, outputs = [], []
for _ in range(repeats):
    output = io.StringIO()
    vm = IRInterpreter(result.ir_module, stdout=output)
    t0 = time.perf_counter()
    try:
        vm.run("main")
    except (RustPanicError, RecursionError) as exc:
        print(json.dumps({"status": "execution_failed", "compile_ms": round(compile_ms, 3),
                          "error": str(exc)}))
        raise SystemExit(0)
    samples.append((time.perf_counter() - t0) * 1000)
    outputs.append(output.getvalue())
print(json.dumps({"status": "ok", "compile_ms": round(compile_ms, 3),
                  "median_ms": round(statistics.median(samples), 3),
                  "samples_ms": [round(x, 3) for x in samples],
                  "stdout": outputs[0] if outputs else "",
                  "consistent_output": len(set(outputs)) <= 1}))
"""


def runtime_programs(scale: float) -> dict[str, str]:
    nbody_steps = max(1, int(100000 * scale))
    fib_n = max(1, min(38, int(24 + 14 * scale)))
    tree_depth = max(4, min(12, int(7 + 5 * scale)))
    tree_nodes = (1 << tree_depth) - 1
    map_keys = max(1, int(100000 * scale))
    dispatch_calls = max(1, int(1000000 * scale))
    async_polls = max(1, int(5000 * scale))
    return {
        "nbody": f"""
fn main() {{
    let mut x: f64 = 0.125;
    let mut y: f64 = 0.75;
    let mut i = 0;
    while i < {nbody_steps} {{
        x = x + y * 0.000001;
        y = y + x * 0.0000001;
        i = i + 1;
    }}
    let x_scaled = (x * 1000000000.0) as i64;
    let y_scaled = (y * 1000000000.0) as i64;
    println!("scaled={{}} {{}}", x_scaled, y_scaled);
}}
""",
        "fib": f"""
fn fib(n: i32) -> i32 {{
    if n <= 1 {{ n }} else {{ fib(n - 1) + fib(n - 2) }}
}}
fn main() {{ println!("fib={{}}", fib({fib_n})); }}
""",
        "binary_trees": f"""
struct Node {{ value: i32, left: i32, right: i32 }}
impl Drop for Node {{ fn drop(&mut self) {{}} }}
fn main() {{
    let mut nodes: Vec<Box<Node>> = Vec::new();
    let mut i: usize = 0;
    while i < {tree_nodes} {{
        let index = i as i32;
        let left = if index * 2 + 1 < {tree_nodes} {{ index * 2 + 1 }} else {{ -1 }};
        let right = if index * 2 + 2 < {tree_nodes} {{ index * 2 + 2 }} else {{ -1 }};
        let node = Box::new(Node {{ value: index, left: left, right: right }});
        nodes.push(node);
        i = i + 1;
    }}
    let mut checksum = 0;
    i = 0;
    while i < nodes.len() {{
        checksum = checksum + nodes[i].value + nodes[i].left + nodes[i].right;
        i = i + 1;
    }}
    println!("nodes={{}} checksum={{}}", nodes.len(), checksum);
}}
""",
        "word_count": f"""
use std::collections::HashMap;
fn main() {{
    let mut counts: HashMap<i32, i32> = HashMap::new();
    let mut i = 0;
    while i < {map_keys} {{
        counts.insert(i, i + 1);
        i = i + 1;
    }}
    let mut found = 0;
    i = 0;
    while i < {map_keys} {{
        if counts.contains_key(&i) {{ found = found + 1; }}
        i = i + 1;
    }}
    println!("keys={{}} found={{}}", counts.len(), found);
}}
""",
        "dyn_dispatch_loop": f"""
trait Value {{ fn value(&self) -> i32; }}
struct Item {{ amount: i32 }}
impl Value for Item {{ fn value(&self) -> i32 {{ self.amount }} }}
fn main() {{
    let item: Box<dyn Value> = Box::new(Item {{ amount: 7 }});
    let mut total = 0;
    let mut i = 0;
    while i < {dispatch_calls} {{
        total = total + item.value();
        i = i + 1;
    }}
    println!("calls={{}} total={{}}", {dispatch_calls}, total);
}}
""",
        "async_ping_pong": f"""
async fn ping(value: i32) -> i32 {{ ready(value).await }}
async fn run(count: i32) -> i32 {{
    let mut i = 0;
    let mut total = 0;
    while i < count {{
        total = total + ping(i).await;
        i = i + 1;
    }}
    total
}}
fn main() {{ println!("polls={{}} total={{}}", {async_polls}, block_on(run({async_polls}))); }}
""",
    }


def weak_reference_program(count: int) -> str:
    return f"""
use std::rc::Rc;
use std::sync::Arc;
fn main() {{
    let mut alive = 0;
    let mut freed = 0;
    let mut i = 0;
    while i < {count} {{
        let strong = Rc::new(i);
        let weak = Rc::downgrade(&strong);
        if weak.upgrade().is_some() {{ alive = alive + 1; }}
        drop(strong);
        if weak.upgrade().is_none() {{ freed = freed + 1; }}
        drop(weak);

        let shared = Arc::new(i);
        let weak_shared = Arc::downgrade(&shared);
        if weak_shared.upgrade().is_some() {{ alive = alive + 1; }}
        drop(shared);
        if weak_shared.upgrade().is_none() {{ freed = freed + 1; }}
        drop(weak_shared);
        i = i + 1;
    }}
    println!("alive={{}} freed={{}}", alive, freed);
}}
"""


def generated_pipeline_source(lines: int) -> str:
    declarations = "\n".join(f"    let v{i}: i32 = {i % 97};" for i in range(lines))
    return f"fn main() {{\n{declarations}\n    println!(\"last={{}}\", v{lines - 1});\n}}\n"


def generated_nll_source(locals_count: int, branches: int) -> str:
    declarations = "\n".join(f"    let mut v{i}: i32 = 0;" for i in range(locals_count))
    statements = "\n".join(
        f"    if true {{ v{i % locals_count} = v{i % locals_count} + 1; }} "
        f"else {{ v{i % locals_count} = v{i % locals_count} + 2; }}"
        for i in range(branches)
    )
    return (
        "fn main() {\n"
        + declarations
        + "\n"
        + statements
        + f'\n    println!("stress={{}}", v0);\n}}\n'
    )


def py_rust_command(*args: str) -> list[str]:
    return [sys.executable, "-c", CLI_CODE, *args]


def run_process(
    command: list[str], cwd: Path, timeout: float
) -> tuple[dict[str, Any], str, str]:
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
        elapsed = (time.perf_counter() - started) * 1000
        return (
            {"status": "ok" if proc.returncode == 0 else "failed",
             "elapsed_ms": round(elapsed, 3), "returncode": proc.returncode},
            proc.stdout, proc.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = (time.perf_counter() - started) * 1000
        return (
            {"status": "timeout", "elapsed_ms": round(elapsed, 3),
             "returncode": None},
            exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
            exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
        )
    except OSError as exc:
        elapsed = (time.perf_counter() - started) * 1000
        return (
            {"status": "unavailable", "elapsed_ms": round(elapsed, 3),
             "returncode": None, "error": str(exc)},
            "", str(exc),
        )


def rss_bytes(pid: int) -> int | None:
    if os.name == "nt":
        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            return None
        try:
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            return int(counters.WorkingSetSize) if ok else None
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    statm = Path(f"/proc/{pid}/statm")
    if statm.exists():
        try:
            resident_pages = int(statm.read_text().split()[1])
            return resident_pages * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            return None
    return None


def timed_executable(
    binary: Path,
    cwd: Path,
    timeout: float,
    repeats: int,
    sample_rss: bool = False,
) -> dict[str, Any]:
    measurements: list[float] = []
    outputs: list[str] = []
    peak_rss: int | None = None
    start_rss: int | None = None
    returncode: int | None = None
    for _ in range(repeats):
        started = time.perf_counter()
        try:
            proc = subprocess.Popen(
                [str(binary)], cwd=cwd, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True
            )
        except OSError as exc:
            return {"status": "unavailable", "error": str(exc)}
        try:
            if sample_rss:
                start_rss = rss_bytes(proc.pid)
                peak_rss = start_rss
                deadline = started + timeout
                while proc.poll() is None and time.perf_counter() < deadline:
                    current = rss_bytes(proc.pid)
                    if current is not None:
                        peak_rss = max(peak_rss or current, current)
                    time.sleep(0.01)
                if proc.poll() is None:
                    proc.kill()
                    stdout, stderr = proc.communicate()
                    return {
                        "status": "timeout",
                        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                        "stdout": stdout, "stderr": stderr,
                    }
                stdout, stderr = proc.communicate()
            else:
                stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            return {
                "status": "timeout",
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "stdout": stdout, "stderr": stderr,
            }
        measurements.append((time.perf_counter() - started) * 1000)
        outputs.append(stdout)
        returncode = proc.returncode
        if returncode != 0:
            return {
                "status": "failed", "returncode": returncode,
                "stdout": stdout, "stderr": stderr,
            }
    result = {
        "status": "ok",
        "median_ms": round(statistics.median(measurements), 3),
        "samples_ms": [round(value, 3) for value in measurements],
        "returncode": returncode,
        "stdout": outputs[0] if outputs else "",
        "consistent_output": len(set(outputs)) <= 1,
    }
    if sample_rss:
        result["start_rss_bytes"] = start_rss
        result["peak_rss_bytes"] = peak_rss
        if start_rss is not None and peak_rss is not None:
            growth = max(0, peak_rss - start_rss)
            result["rss_peak_growth_bytes"] = growth
            result["rss_growth_under_64_mib"] = growth <= 64 * 1024 * 1024
    return result


def run_interpreter(source_path: Path, repeats: int, timeout: float) -> dict[str, Any]:
    vm_command = [sys.executable, "-c", INTERP_CODE, str(source_path), str(repeats)]
    vm_result, vm_out, vm_err = run_process(vm_command, ROOT, timeout)
    if vm_result["status"] != "ok":
        return {
            "status": vm_result["status"],
            "elapsed_ms": vm_result.get("elapsed_ms"),
            "stderr": vm_err[-4000:],
        }
    try:
        measured = json.loads(vm_out)
    except json.JSONDecodeError as exc:
        return {"status": "failed", "error": f"invalid interpreter report: {exc}", "stderr": vm_err[-4000:]}
    if measured.get("status") != "ok":
        return measured
    cli_started = time.perf_counter()
    cli, cli_out, cli_err = run_process(
        py_rust_command("run", str(source_path), "--interp"),
        ROOT, timeout,
    )
    measured["cli_end_to_end_ms"] = cli.get("elapsed_ms")
    measured["cli_status"] = cli.get("status")
    measured["cli_stdout"] = cli_out
    measured["cli_stderr"] = cli_err[-4000:]
    measured["cli_wall_ms"] = round((time.perf_counter() - cli_started) * 1000, 3)
    return measured


def runtime_suite(
    scale: float,
    repeats: int,
    timeout: float,
    selected_cases: list[str] | None = None,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="pyrust-bench-") as temp:
        work = Path(temp)
        workloads = runtime_programs(scale)
        if selected_cases:
            workloads = {name: workloads[name] for name in selected_cases}
        for name, source in workloads.items():
            path = work / f"{name}.rs"
            path.write_text(source, encoding="utf-8")
            targets: dict[str, Any] = {}
            py_binary = work / (f"{name}-pyrust.exe" if os.name == "nt" else f"{name}-pyrust")
            rust_binary = work / (f"{name}-rustc.exe" if os.name == "nt" else f"{name}-rustc")

            py_build, _, py_error = run_process(
                py_rust_command("build", str(path), "-O", "2", "-o", str(py_binary)),
                ROOT, timeout,
            )
            targets["py_rust_c99"] = {"build": py_build}
            if py_build["status"] == "ok" and py_binary.exists():
                targets["py_rust_c99"]["execution"] = timed_executable(
                    py_binary, work, timeout, repeats, sample_rss=True
                )
            else:
                targets["py_rust_c99"]["diagnostics"] = py_error[-4000:]

            rustc = shutil.which("rustc")
            if rustc is None:
                targets["rustc"] = {"status": "unavailable", "error": "rustc not found"}
            else:
                rust_source = source
                if name == "async_ping_pong":
                    rust_source = """
use std::future::Future;
use std::task::{Context, Poll, Waker};
fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = Box::pin(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => {},
        }
    }
}
""" + source.replace(
                        "ready(value).await", "std::future::ready(value).await"
                    )
                rust_path = path
                if rust_source != source:
                    rust_path = work / f"{name}-rustc.rs"
                    rust_path.write_text(rust_source, encoding="utf-8")
                rust_build, _, rust_error = run_process(
                    [rustc, "--edition=2021", "-O", str(rust_path), "-o", str(rust_binary)],
                    work, timeout
                )
                targets["rustc"] = {"build": rust_build}
                if rust_build["status"] == "ok" and rust_binary.exists():
                    targets["rustc"]["execution"] = timed_executable(
                        rust_binary, work, timeout, repeats
                    )
                else:
                    targets["rustc"]["diagnostics"] = rust_error[-4000:]

            targets["py_rust_interp"] = run_interpreter(path, repeats, timeout)
            outs = []
            for target in ("py_rust_c99", "rustc"):
                execution = targets.get(target, {}).get("execution", {})
                if execution.get("status") == "ok":
                    outs.append(execution.get("stdout", ""))
            interp_out = targets["py_rust_interp"].get("stdout")
            if interp_out is not None:
                outs.append(interp_out)
            targets["stdout_matches"] = len(set(outs)) <= 1 and len(outs) == 3
            results[name] = targets
    return results


def _timed(
    name: str,
    action: Callable[[], Any],
    phases: dict[str, float],
    progress: bool = False,
) -> Any:
    started = time.perf_counter()
    result = action()
    phases[name] = round((time.perf_counter() - started) * 1000, 3)
    if progress:
        print(json.dumps({"phase": name, "elapsed_ms": phases[name]}), flush=True)
    return result


def compile_phases(
    source: str, filename: str, opt_level: int = 2, progress: bool = False
) -> dict[str, Any]:
    phases: dict[str, float] = {}
    diagnostics = DiagnosticBag()
    tokens = _timed(
        "lex_ms",
        lambda: Lexer(source, filename=filename, diagnostics=diagnostics).tokenize(),
        phases,
        progress,
    )
    crate = _timed(
        "parse_ms",
        lambda: Parser(tokens, diagnostics=diagnostics).parse_crate(),
        phases,
        progress,
    )
    resolver = NameResolver(diagnostics=diagnostics)
    _timed("resolve_ms", lambda: resolver.resolve(crate), phases, progress)
    checker = TypeChecker(resolver, diagnostics=diagnostics)
    _timed("type_check_ms", lambda: checker.check_crate(crate), phases, progress)
    borrow = BorrowChecker(checker, diagnostics=diagnostics)
    _timed("borrow_check_ms", lambda: borrow.check_crate(crate), phases, progress)
    module = _timed(
        "lower_ir_ms", lambda: IRLowerer(checker).lower_crate(crate), phases, progress
    )
    stats = _timed(
        "optimize_ms", lambda: IROptimizer(level=opt_level).optimize(module), phases,
        progress,
    )
    c_source = _timed(
        "c99_codegen_ms", lambda: CCodeGenerator(module).generate(), phases, progress
    )
    return {
        "status": "ok" if not diagnostics.has_errors else "compile_failed",
        "phases": phases,
        "diagnostics": diagnostics.format_all({filename: source}) if diagnostics.has_errors else "",
        "instruction_count": sum(len(block.instrs) for fn in module.functions for block in fn.blocks),
        "basic_blocks": sum(len(fn.blocks) for fn in module.functions),
        "c_lines": len(c_source.splitlines()),
        "optimizer_stats": vars(stats),
        "module": module,
        "c_source": c_source,
    }


def check_phases(source: str, filename: str, progress: bool = False) -> dict[str, Any]:
    phases: dict[str, float] = {}
    diagnostics = DiagnosticBag()
    tokens = _timed(
        "lex_ms", lambda: Lexer(source, filename=filename, diagnostics=diagnostics).tokenize(),
        phases, progress,
    )
    crate = _timed(
        "parse_ms", lambda: Parser(tokens, diagnostics=diagnostics).parse_crate(),
        phases, progress,
    )
    resolver = NameResolver(diagnostics=diagnostics)
    _timed("resolve_ms", lambda: resolver.resolve(crate), phases, progress)
    checker = TypeChecker(resolver, diagnostics=diagnostics)
    _timed("type_check_ms", lambda: checker.check_crate(crate), phases, progress)
    borrow = BorrowChecker(checker, diagnostics=diagnostics)
    _timed("borrow_check_ms", lambda: borrow.check_crate(crate), phases, progress)
    module = _timed(
        "lower_ir_ms", lambda: IRLowerer(checker).lower_crate(crate), phases, progress
    )
    return {
        "status": "ok" if not diagnostics.has_errors else "compile_failed",
        "phases": phases,
        "diagnostics": diagnostics.format_all({filename: source}) if diagnostics.has_errors else "",
        "cfg_basic_blocks": sum(len(fn.blocks) for fn in module.functions),
    }


def pipeline_worker(mode: str, source_path: Path, timeout: float) -> dict[str, Any]:
    source = source_path.read_text(encoding="utf-8")
    if mode == "large":
        result = compile_phases(source, str(source_path), progress=True)
        return {key: value for key, value in result.items() if key not in {"module", "c_source"}}
    if mode == "nll":
        result = check_phases(source, str(source_path), progress=True)
        result["source_lines"] = len(source.splitlines())
        return result
    if mode.startswith("optimizer-"):
        level = int(mode.rsplit("-", 1)[1])
        started = time.perf_counter()
        result = CompilerDriver(opt_level=level).compile(source, filename=str(source_path))
        elapsed = (time.perf_counter() - started) * 1000
        if not result.success or result.ir_module is None or result.c_source is None:
            return {
                "status": "compile_failed",
                "compile_pipeline_ms": round(elapsed, 3),
                "diagnostics": result.format_diagnostics(),
            }
        with tempfile.TemporaryDirectory(prefix="pyrust-opt-bench-") as temp:
            binary = Path(temp) / ("opt.exe" if os.name == "nt" else "opt")
            ok, error = compile_c_to_binary(result.c_source, binary)
            entry: dict[str, Any] = {
                "status": "ok" if ok else "native_build_failed",
                "compile_pipeline_ms": round(elapsed, 3),
                "instruction_count": sum(
                    len(block.instrs) for fn in result.ir_module.functions for block in fn.blocks
                ),
                "basic_blocks": sum(len(fn.blocks) for fn in result.ir_module.functions),
                "c_lines": len(result.c_source.splitlines()),
                "optimizer_stats": vars(result.opt_stats) if result.opt_stats else {},
            }
            if ok:
                entry["execution"] = timed_executable(binary, Path(temp), timeout, 3)
            else:
                entry["diagnostics"] = error[-4000:]
            return entry
    return {"status": "invalid_worker", "mode": mode}


def run_pipeline_worker(mode: str, source_path: Path, timeout: float) -> dict[str, Any]:
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--_worker", mode, "--_source", str(source_path),
        "--timeout", str(timeout),
    ]
    result, output, error = run_process(command, ROOT, timeout)
    progress: list[dict[str, Any]] = []
    final_report: dict[str, Any] | None = None
    for line in output.splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "phase" in item:
            progress.append(item)
        else:
            final_report = item
    if result["status"] != "ok":
        return {
            "status": result["status"],
            "elapsed_ms": result["elapsed_ms"],
            "progress": progress,
            "stderr": error[-4000:],
        }
    if final_report is None:
        return {"status": "failed", "error": "worker returned no JSON report", "stderr": error[-4000:]}
    final_report["worker_elapsed_ms"] = result["elapsed_ms"]
    if progress:
        final_report["progress"] = progress
    if error:
        final_report["stderr"] = error[-4000:]
    return final_report


def pipeline_suite(lines: int, locals_count: int, branches: int, timeout: float) -> dict[str, Any]:
    large_source = generated_pipeline_source(lines)
    with tempfile.TemporaryDirectory(prefix="pyrust-pipeline-bench-") as temp:
        generated_path = Path(temp) / "generated.rs"
        generated_path.write_text(large_source, encoding="utf-8")
        large = run_pipeline_worker("large", generated_path, timeout)
        stress_source = generated_nll_source(locals_count, branches)
        stress_path = Path(temp) / "nll_stress.rs"
        stress_path.write_text(stress_source, encoding="utf-8")
        nll = run_pipeline_worker("nll", stress_path, timeout)
        nll["locals"] = locals_count
        nll["requested_branches"] = branches
        optimizer_path = Path(temp) / "optimizer.rs"
        optimizer_path.write_text(stress_source, encoding="utf-8")
        optimize_results = {
            str(level): run_pipeline_worker(f"optimizer-{level}", optimizer_path, timeout)
            for level in (0, 2)
        }
    return {"large_file": large, "nll_stress": nll, "optimizer_impact": optimize_results}


def sanitizer_probe(timeout: float) -> dict[str, Any]:
    gcc = shutil.which("gcc") or shutil.which("clang")
    if gcc is None:
        return {"status": "unavailable", "reason": "gcc/clang not found"}
    with tempfile.TemporaryDirectory(prefix="pyrust-asan-probe-") as temp:
        source = Path(temp) / "probe.c"
        binary = Path(temp) / ("probe.exe" if os.name == "nt" else "probe")
        source.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        build, _, error = run_process(
            [gcc, "-fsanitize=address,undefined", str(source), "-o", str(binary)],
            Path(temp), timeout,
        )
        if build["status"] != "ok":
            return {"status": "unavailable", "stage": "compile", "details": error[-2000:]}
        result, _, error = run_process([str(binary)], Path(temp), timeout)
        if result["status"] != "ok":
            return {"status": "unavailable", "stage": "runtime", "details": error[-2000:]}
        return {"status": "available"}


def memory_suite(count: int, timeout: float, repeats: int) -> dict[str, Any]:
    source = weak_reference_program(count)
    result: dict[str, Any] = {
        "asan_ubsan": sanitizer_probe(timeout),
        "valgrind": {
            "status": "available" if shutil.which("valgrind") else "unavailable",
            "binary": shutil.which("valgrind"),
        },
        "weak_rc_arc_stress": {},
        "strong_reference_cycle_test": "not_exercised",
    }
    with tempfile.TemporaryDirectory(prefix="pyrust-memory-bench-") as temp:
        work = Path(temp)
        path = work / "weak_refs.rs"
        path.write_text(source, encoding="utf-8")
        py_binary = work / ("weak-pyrust.exe" if os.name == "nt" else "weak-pyrust")
        rust_binary = work / ("weak-rustc.exe" if os.name == "nt" else "weak-rustc")

        py_build, _, py_error = run_process(
            py_rust_command("build", str(path), "-O", "2", "-o", str(py_binary)),
            ROOT, timeout,
        )
        result["weak_rc_arc_stress"]["py_rust_c99"] = {"build": py_build}
        if py_build["status"] == "ok":
            result["weak_rc_arc_stress"]["py_rust_c99"]["execution"] = timed_executable(
                py_binary, work, timeout, repeats, sample_rss=True
            )
        else:
            result["weak_rc_arc_stress"]["py_rust_c99"]["diagnostics"] = py_error[-4000:]

        rustc = shutil.which("rustc")
        if rustc:
            build, _, error = run_process(
                [rustc, "--edition=2021", "-O", str(path), "-o", str(rust_binary)],
                work, timeout
            )
            result["weak_rc_arc_stress"]["rustc"] = {"build": build}
            if build["status"] == "ok":
                result["weak_rc_arc_stress"]["rustc"]["execution"] = timed_executable(
                    rust_binary, work, timeout, repeats, sample_rss=True
                )
            else:
                result["weak_rc_arc_stress"]["rustc"]["diagnostics"] = error[-4000:]
        else:
            result["weak_rc_arc_stress"]["rustc"] = {"status": "unavailable"}
        result["weak_rc_arc_stress"]["py_rust_interp"] = run_interpreter(
            path, repeats, timeout
        )
        expected = f"alive={count * 2} freed={count * 2}\n"
        result["weak_rc_arc_stress"]["expected_stdout"] = expected
        result["weak_rc_arc_stress"]["outputs_match"] = all(
            target.get("execution", {}).get("stdout") == expected
            for name, target in result["weak_rc_arc_stress"].items()
            if isinstance(target, dict) and name != "py_rust_interp"
        ) and result["weak_rc_arc_stress"]["py_rust_interp"].get("stdout") == expected

        if result["asan_ubsan"]["status"] == "available":
            compiled = CompilerDriver(opt_level=2).compile_file(path)
            if compiled.success and compiled.c_source:
                gcc = shutil.which("gcc") or shutil.which("clang")
                asan_binary = work / ("weak-asan.exe" if os.name == "nt" else "weak-asan")
                c_path = work / "weak_refs.c"
                c_path.write_text(compiled.c_source, encoding="utf-8")
                build, _, error = run_process(
                    [gcc, "-std=c99", "-O2", "-fsanitize=address,undefined",
                     str(c_path), "-o", str(asan_binary)],
                    work, timeout,
                )
                result["asan_ubsan"]["weak_ref_build"] = build
                if build["status"] == "ok":
                    result["asan_ubsan"]["weak_ref_execution"] = timed_executable(
                        asan_binary, work, timeout, 1, sample_rss=True
                    )
                else:
                    result["asan_ubsan"]["weak_ref_diagnostics"] = error[-4000:]
            else:
                result["asan_ubsan"]["weak_ref_compile"] = (
                    "failed: " + compiled.format_diagnostics()
                )
        valgrind = shutil.which("valgrind")
        if valgrind and py_build["status"] == "ok":
            result["valgrind"]["execution"], _, vg_error = run_process(
                [valgrind, "--leak-check=full", "--error-exitcode=99", str(py_binary)],
                work, timeout,
            )
            result["valgrind"]["diagnostics"] = vg_error[-4000:]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "runtime", "pipeline", "memory"), default="all")
    parser.add_argument("--scale", type=float, default=1.0, help="Runtime workload multiplier")
    parser.add_argument("--repeats", type=int, default=3, help="Timed executions per native workload")
    parser.add_argument("--timeout", type=float, default=90.0, help="Per-build or per-run timeout in seconds")
    parser.add_argument(
        "--case", action="append", choices=tuple(runtime_programs(1).keys()),
        help="Limit runtime measurements to a workload (repeat for multiple cases)",
    )
    parser.add_argument("--pipeline-lines", type=int, default=5000)
    parser.add_argument("--nll-locals", type=int, default=500)
    parser.add_argument("--nll-branches", type=int, default=1000)
    parser.add_argument("--weak-iterations", type=int, default=100000)
    parser.add_argument("--json", type=Path, help="Also write the report to this path")
    parser.add_argument("--_worker", choices=("large", "nll", "optimizer-0", "optimizer-2"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--_source", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.scale <= 0 or args.repeats < 1 or args.timeout <= 0:
        parser.error("--scale, --repeats, and --timeout must be positive")
    if args._worker:
        if args._source is None:
            parser.error("--_source is required for internal workers")
        try:
            worker_result = pipeline_worker(args._worker, args._source, args.timeout)
        except Exception as exc:
            worker_result = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        print(json.dumps(worker_result, sort_keys=True))
        return 0

    report: dict[str, Any] = {
        "environment": {
            "python": sys.version.split()[0],
            "os": sys.platform,
            "rustc": shutil.which("rustc"),
            "gcc": shutil.which("gcc"),
            "valgrind": shutil.which("valgrind"),
            "scale": args.scale,
            "repeats": args.repeats,
            "note": "Native execution medians exclude build time; interpreter medians exclude compilation. CLI end-to-end time is separate. The C backend uses GCC -O2 for both PyRust IR optimization levels.",
        }
    }
    if args.suite in ("all", "runtime"):
        report["runtime"] = runtime_suite(
            args.scale, args.repeats, args.timeout, args.case
        )
    if args.suite in ("all", "pipeline"):
        report["pipeline"] = pipeline_suite(
            args.pipeline_lines, args.nll_locals, args.nll_branches, args.timeout
        )
    if args.suite in ("all", "memory"):
        report["memory"] = memory_suite(args.weak_iterations, args.timeout, args.repeats)

    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
