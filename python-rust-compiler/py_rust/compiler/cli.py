"""Command-line interface (CLI) for py-rust."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from .. import __version__
from ..playground.repl import run_repl
from ..playground.server import serve_playground
from .cargo import (
    CargoDependencyCycleError,
    find_cargo_toml,
    load_cargo_manifest,
    resolve_manifest_dependencies,
    run_crate_tests,
)
from .driver import CompilerDriver


def _cmd_info() -> int:
    cc = shutil.which("gcc") or shutil.which("cc") or "none (IR VM fallback available)"
    print(f"py-rust {__version__} (Python Rust Compiler)")
    print(f"Python:          {platform.python_version()} ({platform.python_implementation()})")
    print(f"Host:            {platform.system()} {platform.machine()}")
    print(f"Native Backend:  C99 via {cc}")
    print(f"IR VM Backend:   Pure-Python CFG Three-Address Code Interpreter")
    print()
    print("Compiler Pipeline:")
    print("  1. Lexer & Tokenizer         (full Rust tokens, raw strings, lifetimes, nested comments)")
    print("  2. Recursive Descent/Pratt   (expressions, patterns, generics, traits, impls, closures, async)")
    print("  3. Name Resolution & Sema    (scoped symbol tables, multi-file modules, use imports, trait impls)")
    print("  4. Type Checker & Inference  (Hindley-Milner unification, method dispatch, dyn traits, Futures)")
    print("  5. Borrow & Lifetime Checker (ownership moves, Copy vs Move, NLL borrows, Drop, unwinding)")
    print("  6. CFG IR Lowering           (three-address code basic blocks + async state machines)")
    print("  7. IR Optimizer              (constant folding, algebraic simp, copy prop, DCE)")
    print("  8. Codegen / Execution       (C99 native binary via gcc + Pure-Python IR VM)")
    print("  9. Cargo & Test Runner       (Cargo.toml, path deps, multi-file mod trees, #[test] runner)")
    print(" 10. Interactive Playground    (CLI REPL + Local Web UI)")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    driver = CompilerDriver()
    res = driver.check_file(path)
    if res.diagnostics.diagnostics:
        print(res.format_diagnostics(), file=sys.stderr)
    if not res.success:
        print(f"error: could not compile `{path.name}` due to {res.diagnostics.error_count} previous error(s)", file=sys.stderr)
        return 1
    print(f"Checking {path} ... ok")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    driver = CompilerDriver(opt_level=args.opt_level, panic_mode=getattr(args, "panic", "unwind"))
    out_path = Path(args.output) if args.output else path.with_suffix("")
    res = driver.compile_file(path, output_path=None if (args.emit_ir or args.emit_c) else out_path)
    if res.diagnostics.diagnostics:
        print(res.format_diagnostics(), file=sys.stderr)
    if not res.success:
        print(f"error: could not compile `{path.name}` due to {res.diagnostics.error_count} previous error(s)", file=sys.stderr)
        return 1
    if args.emit_ir and res.ir_module:
        print(res.ir_module.format())
        return 0
    if args.emit_c and res.c_source:
        print(res.c_source)
        return 0
    print(f"Compiled {path} -> {out_path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    driver = CompilerDriver(opt_level=args.opt_level, panic_mode=getattr(args, "panic", "unwind"))
    if args.interp or (shutil.which("gcc") is None and shutil.which("cc") is None):
        res, out, code = driver.run_file_interp(path)
    else:
        res, out, code = driver.run_file_native(path)
    if res.diagnostics.diagnostics:
        print(res.format_diagnostics(), file=sys.stderr)
    if not res.success:
        print(f"error: could not compile `{path.name}` due to {res.diagnostics.error_count} previous error(s)", file=sys.stderr)
        return 1
    if out:
        print(out, end="")
    return code


def _print_test_results(suite_res) -> int:
    if suite_res.diagnostics_text:
        print(suite_res.diagnostics_text, file=sys.stderr)
    for r in suite_res.results:
        status = "ok" if r.passed else "FAILED"
        extra = f" ({r.message})" if r.message and not r.passed else ""
        print(f"test {r.name} [{r.backend}] ... {status}{extra}")
    print()
    status_word = "ok" if suite_res.success else "FAILED"
    print(
        f"test result: {status_word}. {suite_res.passed_count} passed; "
        f"{suite_res.failed_count} failed"
    )
    return 0 if suite_res.success else 1


def _cmd_test(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    backend = "interp" if (args.interp or (shutil.which("gcc") is None and shutil.which("cc") is None)) else "native"
    suite_res = run_crate_tests(
        path,
        opt_level=args.opt_level,
        panic_mode=args.panic,
        backend=backend,
        filter_name=args.filter,
    )
    return _print_test_results(suite_res)


def _cmd_cargo(args: argparse.Namespace) -> int:
    manifest_arg = getattr(args, "manifest_path", None)
    manifest_path = find_cargo_toml(Path(manifest_arg) if manifest_arg else Path.cwd())
    if manifest_path is None or not manifest_path.is_file():
        print("error: could not find `Cargo.toml` in current directory or any parent directory", file=sys.stderr)
        return 1

    manifest = load_cargo_manifest(manifest_path)
    try:
        extra_crates = resolve_manifest_dependencies(manifest)
    except CargoDependencyCycleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    opt_level = 2 if getattr(args, "release", False) else getattr(args, "opt_level", 1)
    panic_mode = getattr(args, "panic", "unwind")
    driver = CompilerDriver(opt_level=opt_level, panic_mode=panic_mode)

    subcmd = args.cargo_command
    if subcmd == "check":
        targets = []
        if manifest.lib and manifest.lib.path.is_file():
            targets.append(manifest.lib)
        targets.extend(manifest.bins)
        if not targets:
            print("error: no library or binary targets found in Cargo.toml", file=sys.stderr)
            return 1
        for tgt in targets:
            deps = {k: v for k, v in extra_crates.items() if tgt.kind == "bin" or k != tgt.name}
            res = driver.check_file(tgt.path, extra_crates=deps)
            if res.diagnostics.diagnostics:
                print(res.format_diagnostics(), file=sys.stderr)
            if not res.success:
                print(f"error: could not compile `{tgt.name}`", file=sys.stderr)
                return 1
        print(f"Finished `check` for {manifest.package_name} v{manifest.version}")
        return 0

    if subcmd in ("build", "run"):
        bin_name = getattr(args, "bin", None)
        target = None
        if bin_name:
            for b in manifest.bins:
                if b.name == bin_name:
                    target = b
                    break
            if target is None:
                print(f"error: no bin target named `{bin_name}`", file=sys.stderr)
                return 1
        elif manifest.bins:
            target = manifest.bins[0]
        elif subcmd == "build" and manifest.lib and manifest.lib.path.is_file():
            res = driver.check_file(manifest.lib.path, extra_crates=extra_crates)
            if res.diagnostics.diagnostics:
                print(res.format_diagnostics(), file=sys.stderr)
            if not res.success:
                return 1
            print(f"Compiled lib `{manifest.lib.name}` ({manifest.package_name} v{manifest.version})")
            return 0
        else:
            print("error: no binary target found in Cargo.toml", file=sys.stderr)
            return 1

        if subcmd == "build":
            target_dir = manifest.root_dir / "target" / ("release" if getattr(args, "release", False) else "debug")
            target_dir.mkdir(parents=True, exist_ok=True)
            executable_name = target.name + (".exe" if os.name == "nt" else "")
            out_bin = target_dir / executable_name
            res = driver.compile_file(target.path, output_path=out_bin, extra_crates=extra_crates)
            if res.diagnostics.diagnostics:
                print(res.format_diagnostics(), file=sys.stderr)
            if not res.success:
                return 1
            print(f"Finished `{manifest.package_name}` -> {out_bin}")
            return 0

        # subcmd == "run"
        if getattr(args, "interp", False) or (shutil.which("gcc") is None and shutil.which("cc") is None):
            res, out, code = driver.run_file_interp(target.path, extra_crates=extra_crates)
        else:
            res, out, code = driver.run_file_native(target.path, extra_crates=extra_crates)
        if res.diagnostics.diagnostics:
            print(res.format_diagnostics(), file=sys.stderr)
        if not res.success:
            return 1
        if out:
            print(out, end="")
        return code

    if subcmd == "test":
        backend = "interp" if (getattr(args, "interp", False) or (shutil.which("gcc") is None and shutil.which("cc") is None)) else "native"
        entry = None
        deps = dict(extra_crates)
        if manifest.bins:
            entry = manifest.bins[0].path
        elif manifest.lib and manifest.lib.path.is_file():
            entry = manifest.lib.path
            deps.pop(manifest.lib.name, None)
        if entry is None:
            print("error: no targets to test", file=sys.stderr)
            return 1
        suite_res = run_crate_tests(
            entry,
            opt_level=opt_level,
            panic_mode=panic_mode,
            backend=backend,
            extra_crates=deps,
            filter_name=getattr(args, "filter", None),
        )
        return _print_test_results(suite_res)

    return 1


def _cmd_playground(args: argparse.Namespace) -> int:
    if args.cli:
        return run_repl()
    serve_playground(host=args.host, port=args.port)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="py-rust", description="Rust Compiler Reimplementation in Python")
    parser.add_argument("-V", "--version", action="version", version=f"py-rust {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Compile a Rust source file to a native binary")
    p_build.add_argument("file", help="Path to .rs source file")
    p_build.add_argument("-o", "--output", help="Output binary path")
    p_build.add_argument("-O", "--opt-level", type=int, default=1, choices=[0, 1, 2], help="Optimization level")
    p_build.add_argument("--emit-ir", action="store_true", help="Print optimized IR instead of building binary")
    p_build.add_argument("--emit-c", action="store_true", help="Print generated C99 code instead of building binary")
    p_build.add_argument("--panic", default="unwind", choices=["unwind", "abort"], help="Panic strategy (unwind or abort)")

    p_check = sub.add_parser("check", help="Type-check and borrow-check a Rust source file without codegen")
    p_check.add_argument("file", help="Path to .rs source file")

    p_run = sub.add_parser("run", help="Compile and execute a Rust source file")
    p_run.add_argument("file", help="Path to .rs source file")
    p_run.add_argument("-O", "--opt-level", type=int, default=1, choices=[0, 1, 2], help="Optimization level")
    p_run.add_argument("--interp", action="store_true", help="Run using the pure-Python IR VM instead of native gcc")
    p_run.add_argument("--panic", default="unwind", choices=["unwind", "abort"], help="Panic strategy (unwind or abort)")

    p_test = sub.add_parser("test", help="Run #[test] functions in a Rust source file")
    p_test.add_argument("file", help="Path to .rs source file")
    p_test.add_argument("-O", "--opt-level", type=int, default=1, choices=[0, 1, 2], help="Optimization level")
    p_test.add_argument("--interp", action="store_true", help="Run tests using the pure-Python IR VM")
    p_test.add_argument("--filter", help="Only run tests matching this substring")
    p_test.add_argument("--panic", default="unwind", choices=["unwind", "abort"], help="Panic strategy")

    p_cargo = sub.add_parser("cargo", help="Cargo project commands (build, run, test, check)")
    cargo_sub = p_cargo.add_subparsers(dest="cargo_command", required=True)
    for cname in ("build", "run", "test", "check"):
        cp = cargo_sub.add_parser(cname, help=f"Cargo {cname}")
        cp.add_argument("--manifest-path", help="Path to Cargo.toml or project directory")
        cp.add_argument("--release", action="store_true", help="Build with optimizations (-O2)")
        cp.add_argument("-O", "--opt-level", type=int, default=1, choices=[0, 1, 2], help="Optimization level")
        cp.add_argument("--panic", default="unwind", choices=["unwind", "abort"], help="Panic strategy")
        if cname in ("build", "run"):
            cp.add_argument("--bin", help="Name of binary target")
        if cname in ("run", "test"):
            cp.add_argument("--interp", action="store_true", help="Run using the pure-Python IR VM")
        if cname == "test":
            cp.add_argument("--filter", help="Only run tests matching this substring")

    p_pg = sub.add_parser("playground", help="Launch interactive CLI REPL or local Web Playground")
    p_pg.add_argument("--cli", action="store_true", help="Run interactive terminal REPL instead of web server")
    p_pg.add_argument("--host", default="127.0.0.1", help="Host to bind web playground (default: 127.0.0.1)")
    p_pg.add_argument("--port", type=int, default=8080, help="Port for web playground (default: 8080)")

    sub.add_parser("info", help="Show compiler architecture, version, and backend details")

    args = parser.parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "check":
        return _cmd_check(args)
    if args.command == "build":
        return _cmd_build(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "test":
        return _cmd_test(args)
    if args.command == "cargo":
        return _cmd_cargo(args)
    if args.command == "playground":
        return _cmd_playground(args)
    return 1
