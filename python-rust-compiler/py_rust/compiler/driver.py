"""End-to-end compilation pipeline driver for py-rust."""

from __future__ import annotations

import io
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from .ast_nodes import Crate
from .borrow_checker import BorrowChecker
from .codegen_c import CCodeGenerator, compile_c_to_binary
from .diagnostics import DiagnosticBag
from .ir import IRLowerer, IRModule
from .ir_vm import IRInterpreter, RustPanicError
from .lexer import Lexer
from .optimizer import IROptimizer, OptStats
from .parser import ParseError, Parser
from .resolver import NameResolver
from .type_checker import TypeChecker


@dataclass
class CompileResult:
    success: bool
    diagnostics: DiagnosticBag
    sources: Dict[str, str]
    crate: Optional[Crate] = None
    ir_module: Optional[IRModule] = None
    opt_stats: Optional[OptStats] = None
    c_source: Optional[str] = None
    output_binary: Optional[Path] = None

    def format_diagnostics(self) -> str:
        return self.diagnostics.format_all(self.sources)


class CompilerDriver:
    """Orchestrates all compiler phases from Rust source to execution."""

    def __init__(self, opt_level: int = 1, panic_mode: str = "unwind") -> None:
        self.opt_level = opt_level
        self.panic_mode = panic_mode

    def check(self, source: str, filename: str = "<input>") -> CompileResult:
        diags = DiagnosticBag()
        sources = {filename: source}

        # Phase 1: Lexing
        lexer = Lexer(source, filename=filename, diagnostics=diags)
        tokens = lexer.tokenize()
        if diags.has_errors:
            return CompileResult(False, diags, sources)

        # Phase 2: Parsing
        parser = Parser(tokens, diagnostics=diags)
        try:
            crate = parser.parse_crate()
        except ParseError:
            return CompileResult(False, diags, sources)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        # Phase 3: Name Resolution & Semantic Validation
        resolver = NameResolver(diagnostics=diags)
        resolver.resolve(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        # Phase 4: Type Checking & Type Inference
        tc = TypeChecker(resolver, diagnostics=diags)
        tc.check_crate(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        # Phase 5: Ownership, Borrow Checking & Lifetime Analysis
        bc = BorrowChecker(tc, diagnostics=diags)
        bc.check_crate(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        return CompileResult(True, diags, sources, crate=crate)

    def compile(
        self,
        source: str,
        filename: str = "<input>",
        output_path: Optional[Path] = None,
        emit_c_only: bool = False,
    ) -> CompileResult:
        diags = DiagnosticBag()
        sources = {filename: source}

        lexer = Lexer(source, filename=filename, diagnostics=diags)
        tokens = lexer.tokenize()
        if diags.has_errors:
            return CompileResult(False, diags, sources)

        parser = Parser(tokens, diagnostics=diags)
        try:
            crate = parser.parse_crate()
        except ParseError:
            return CompileResult(False, diags, sources)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        resolver = NameResolver(diagnostics=diags)
        resolver.resolve(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        tc = TypeChecker(resolver, diagnostics=diags)
        tc.check_crate(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        bc = BorrowChecker(tc, diagnostics=diags)
        bc.check_crate(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        # Phase 6: IR Lowering
        lowerer = IRLowerer(tc)
        ir_mod = lowerer.lower_crate(crate)

        # Phase 7: Optimization Passes
        opt = IROptimizer(level=self.opt_level)
        stats = opt.optimize(ir_mod)

        # Phase 8: Code Generation (C99)
        codegen = CCodeGenerator(ir_mod, panic_mode=self.panic_mode)
        c_src = codegen.generate()

        if output_path is not None and not emit_c_only:
            ok, err = compile_c_to_binary(c_src, output_path)
            if not ok:
                diags.error(f"native C compilation failed: {err}")
                return CompileResult(False, diags, sources, crate, ir_mod, stats, c_src)

        return CompileResult(
            success=True,
            diagnostics=diags,
            sources=sources,
            crate=crate,
            ir_module=ir_mod,
            opt_stats=stats,
            c_source=c_src,
            output_binary=output_path if (output_path and not emit_c_only) else None,
        )

    def run_interp(self, source: str, filename: str = "<input>") -> tuple[CompileResult, str, int]:
        res = self.compile(source, filename=filename)
        if not res.success or res.ir_module is None:
            return res, "", 1
        buf = io.StringIO()
        interp = IRInterpreter(res.ir_module, stdout=buf, panic_mode=self.panic_mode)
        try:
            interp.run("main")
            return res, buf.getvalue(), 0
        except RustPanicError as exc:
            return res, buf.getvalue() + f"\nthread 'main' panicked at '{exc}'\n", 101

    def run_native(self, source: str, filename: str = "<input>") -> tuple[CompileResult, str, int]:
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "a.out"
            res = self.compile(source, filename=filename, output_path=bin_path)
            if not res.success:
                return res, "", 1
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
            return res, proc.stdout + proc.stderr, proc.returncode

    def check_file(
        self,
        entry_path: Path,
        extra_crates: Optional[Dict[str, Path]] = None,
    ) -> CompileResult:
        from .cargo import load_crate_from_file
        diags = DiagnosticBag()
        sources: Dict[str, str] = {}
        crate = load_crate_from_file(entry_path, diags, sources, extra_crates=extra_crates)
        if diags.has_errors or crate is None:
            return CompileResult(False, diags, sources, crate=crate)

        resolver = NameResolver(diagnostics=diags)
        resolver.resolve(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        tc = TypeChecker(resolver, diagnostics=diags)
        tc.check_crate(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        bc = BorrowChecker(tc, diagnostics=diags)
        bc.check_crate(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        return CompileResult(True, diags, sources, crate=crate)

    def compile_file(
        self,
        entry_path: Path,
        output_path: Optional[Path] = None,
        emit_c_only: bool = False,
        extra_crates: Optional[Dict[str, Path]] = None,
    ) -> CompileResult:
        from .cargo import load_crate_from_file
        diags = DiagnosticBag()
        sources: Dict[str, str] = {}
        crate = load_crate_from_file(entry_path, diags, sources, extra_crates=extra_crates)
        if diags.has_errors or crate is None:
            return CompileResult(False, diags, sources, crate=crate)

        resolver = NameResolver(diagnostics=diags)
        resolver.resolve(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        tc = TypeChecker(resolver, diagnostics=diags)
        tc.check_crate(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        bc = BorrowChecker(tc, diagnostics=diags)
        bc.check_crate(crate)
        if diags.has_errors:
            return CompileResult(False, diags, sources, crate=crate)

        lowerer = IRLowerer(tc)
        ir_mod = lowerer.lower_crate(crate)

        opt = IROptimizer(level=self.opt_level)
        stats = opt.optimize(ir_mod)

        codegen = CCodeGenerator(ir_mod, panic_mode=self.panic_mode)
        c_src = codegen.generate()

        if output_path is not None and not emit_c_only:
            ok, err = compile_c_to_binary(c_src, output_path)
            if not ok:
                diags.error(f"native C compilation failed: {err}")
                return CompileResult(False, diags, sources, crate, ir_mod, stats, c_src)

        return CompileResult(
            success=True,
            diagnostics=diags,
            sources=sources,
            crate=crate,
            ir_module=ir_mod,
            opt_stats=stats,
            c_source=c_src,
            output_binary=output_path if (output_path and not emit_c_only) else None,
        )

    def run_file_interp(
        self,
        entry_path: Path,
        extra_crates: Optional[Dict[str, Path]] = None,
    ) -> tuple[CompileResult, str, int]:
        res = self.compile_file(entry_path, extra_crates=extra_crates)
        if not res.success or res.ir_module is None:
            return res, "", 1
        buf = io.StringIO()
        interp = IRInterpreter(res.ir_module, stdout=buf, panic_mode=self.panic_mode)
        try:
            interp.run("main")
            return res, buf.getvalue(), 0
        except RustPanicError as exc:
            return res, buf.getvalue() + f"\nthread 'main' panicked at '{exc}'\n", 101

    def run_file_native(
        self,
        entry_path: Path,
        extra_crates: Optional[Dict[str, Path]] = None,
    ) -> tuple[CompileResult, str, int]:
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "a.out"
            res = self.compile_file(entry_path, output_path=bin_path, extra_crates=extra_crates)
            if not res.success:
                return res, "", 1
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
            return res, proc.stdout + proc.stderr, proc.returncode
