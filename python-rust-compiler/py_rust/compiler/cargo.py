"""Cargo manifest parsing, multi-file module resolution, and #[test] runner."""

from __future__ import annotations

import io
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .ast_nodes import Crate, FnDef, Item, ModDef
from .codegen_c import CCodeGenerator, compile_c_to_binary
from .diagnostics import SYNTHETIC_SPAN, DiagnosticBag
from .ir import IRLowerer, IRModule
from .ir_vm import IRInterpreter, RustPanicError
from .lexer import Lexer
from .optimizer import IROptimizer
from .parser import ParseError, Parser
from .resolver import NameResolver
from .type_checker import TypeChecker
from .borrow_checker import BorrowChecker


@dataclass
class CargoTarget:
    name: str
    path: Path
    kind: str  # "lib" or "bin"


@dataclass
class CargoManifest:
    package_name: str
    version: str
    edition: str
    root_dir: Path
    lib: Optional[CargoTarget] = None
    bins: List[CargoTarget] = field(default_factory=list)
    dependencies: Dict[str, Path] = field(default_factory=dict)

    @property
    def crate_name(self) -> str:
        if self.lib is not None:
            return self.lib.name
        return self.package_name.replace("-", "_")


class CargoDependencyCycleError(ValueError):
    pass


def find_cargo_toml(start: Optional[Path] = None) -> Optional[Path]:
    cur = (start or Path.cwd()).resolve()
    if cur.is_file() and cur.name == "Cargo.toml":
        return cur
    if cur.is_file():
        cur = cur.parent
    for parent in [cur, *cur.parents]:
        candidate = parent / "Cargo.toml"
        if candidate.is_file():
            return candidate
    return None


def load_cargo_manifest(manifest_path: Path) -> CargoManifest:
    manifest_path = manifest_path.resolve()
    root_dir = manifest_path.parent
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))

    pkg = data.get("package", {})
    pkg_name = str(pkg.get("name", root_dir.name))
    version = str(pkg.get("version", "0.1.0"))
    edition = str(pkg.get("edition", "2021"))

    lib_target: Optional[CargoTarget] = None
    lib_cfg = data.get("lib")
    if isinstance(lib_cfg, dict):
        lib_name = str(lib_cfg.get("name", pkg_name.replace("-", "_"))).replace("-", "_")
        lib_path = (root_dir / lib_cfg.get("path", "src/lib.rs")).resolve()
        lib_target = CargoTarget(name=lib_name, path=lib_path, kind="lib")
    elif (root_dir / "src" / "lib.rs").is_file():
        lib_target = CargoTarget(
            name=pkg_name.replace("-", "_"),
            path=(root_dir / "src" / "lib.rs").resolve(),
            kind="lib",
        )

    bins: List[CargoTarget] = []
    bin_cfgs = data.get("bin")
    if isinstance(bin_cfgs, list):
        for entry in bin_cfgs:
            if isinstance(entry, dict):
                bname = str(entry.get("name", pkg_name))
                bpath = (root_dir / entry.get("path", f"src/bin/{bname}.rs")).resolve()
                bins.append(CargoTarget(name=bname, path=bpath, kind="bin"))
    else:
        default_main = root_dir / "src" / "main.rs"
        if default_main.is_file():
            bins.append(CargoTarget(name=pkg_name, path=default_main.resolve(), kind="bin"))
        bin_dir = root_dir / "src" / "bin"
        if bin_dir.is_dir():
            for rs_file in sorted(bin_dir.glob("*.rs")):
                bins.append(CargoTarget(name=rs_file.stem, path=rs_file.resolve(), kind="bin"))

    deps: Dict[str, Path] = {}
    deps_cfg = data.get("dependencies", {})
    if isinstance(deps_cfg, dict):
        for dep_name, dep_val in deps_cfg.items():
            norm_name = dep_name.replace("-", "_")
            if isinstance(dep_val, dict) and "path" in dep_val:
                deps[norm_name] = (root_dir / dep_val["path"]).resolve()

    return CargoManifest(
        package_name=pkg_name,
        version=version,
        edition=edition,
        root_dir=root_dir,
        lib=lib_target,
        bins=bins,
        dependencies=deps,
    )


def _resolve_mod_file(parent_file: Path, mod_name: str) -> Optional[Path]:
    parent_dir = parent_file.parent
    if parent_file.name in ("main.rs", "lib.rs", "mod.rs"):
        search_dir = parent_dir
    else:
        search_dir = parent_dir / parent_file.stem

    cand1 = search_dir / f"{mod_name}.rs"
    if cand1.is_file():
        return cand1.resolve()
    cand2 = search_dir / mod_name / "mod.rs"
    if cand2.is_file():
        return cand2.resolve()
    return None


def _load_external_mods(
    items: List[Item],
    current_file: Path,
    diagnostics: DiagnosticBag,
    sources: Dict[str, str],
    visited: Set[Path],
) -> None:
    for item in items:
        if isinstance(item, ModDef):
            if item.items is None:
                mod_file = _resolve_mod_file(current_file, item.name)
                if mod_file is None:
                    diagnostics.error(
                        f"file not found for module `{item.name}`",
                        item.span,
                        code="E0583",
                        help=f"to create the module `{item.name}`, create file `{item.name}.rs` or `{item.name}/mod.rs`",
                    )
                    continue
                if mod_file in visited:
                    diagnostics.error(
                        f"circular module dependency involving `{item.name}`",
                        item.span,
                        code="E0583",
                    )
                    continue
                visited.add(mod_file)
                src = mod_file.read_text(encoding="utf-8")
                sources[str(mod_file)] = src
                lexer = Lexer(src, filename=str(mod_file), diagnostics=diagnostics)
                tokens = lexer.tokenize()
                if diagnostics.has_errors:
                    continue
                parser = Parser(tokens, diagnostics=diagnostics)
                try:
                    sub_crate = parser.parse_crate()
                except ParseError:
                    continue
                _load_external_mods(sub_crate.items, mod_file, diagnostics, sources, visited)
                item.items = sub_crate.items
            else:
                # Inline `mod foo { ... }` — submodules inside it resolve relative to a dir named `item.name`
                # if it has external `mod bar;` children, or relative to current_file's module dir.
                sub_virtual = (
                    current_file.parent / item.name / "mod.rs"
                    if current_file.name in ("main.rs", "lib.rs", "mod.rs")
                    else current_file.parent / current_file.stem / item.name / "mod.rs"
                )
                _load_external_mods(item.items, sub_virtual, diagnostics, sources, visited)


def load_crate_from_file(
    entry_path: Path,
    diagnostics: DiagnosticBag,
    sources: Dict[str, str],
    extra_crates: Optional[Dict[str, Path]] = None,
    dependency_stack: Optional[Tuple[Path, ...]] = None,
) -> Optional[Crate]:
    entry_path = entry_path.resolve()
    if not entry_path.is_file():
        diagnostics.error(f"source file not found: {entry_path}")
        return None

    src = entry_path.read_text(encoding="utf-8")
    sources[str(entry_path)] = src
    lexer = Lexer(src, filename=str(entry_path), diagnostics=diagnostics)
    tokens = lexer.tokenize()
    if diagnostics.has_errors:
        return None

    parser = Parser(tokens, diagnostics=diagnostics)
    try:
        crate = parser.parse_crate()
    except ParseError:
        return None
    if diagnostics.has_errors:
        return crate

    visited: Set[Path] = {entry_path}
    _load_external_mods(crate.items, entry_path, diagnostics, sources, visited)

    if extra_crates:
        existing_mods = {it.name for it in crate.items if isinstance(it, ModDef)}
        injected: List[Item] = []
        for dep_name, dep_entry in extra_crates.items():
            if dep_name in existing_mods:
                continue
            resolved_dep_entry = dep_entry.resolve()
            stack = dependency_stack or (entry_path,)
            if resolved_dep_entry in stack:
                chain = " -> ".join(path.parent.name for path in (*stack, resolved_dep_entry))
                diagnostics.error(
                    f"cyclic path dependency: {chain}",
                    SYNTHETIC_SPAN,
                    code="E0463",
                )
                continue
            dep_manifest_path = _manifest_path_for_entry(resolved_dep_entry)
            nested_dependencies: Dict[str, Path] = {}
            if dep_manifest_path is not None:
                dep_manifest = load_cargo_manifest(dep_manifest_path)
                nested_dependencies = _direct_dependency_entrypoints(dep_manifest)
            dep_crate = load_crate_from_file(
                resolved_dep_entry,
                diagnostics,
                sources,
                extra_crates=nested_dependencies,
                dependency_stack=(*stack, resolved_dep_entry),
            )
            if dep_crate is not None:
                injected.append(
                    ModDef(
                        span=SYNTHETIC_SPAN,
                        is_pub=True,
                        name=dep_name,
                        items=dep_crate.items,
                    )
                )
        if injected:
            crate.items = injected + crate.items

    return crate


def _manifest_path_for_dependency(dep_dir: Path) -> Optional[Path]:
    path = dep_dir / "Cargo.toml" if dep_dir.is_dir() else dep_dir
    return path.resolve() if path.is_file() else None


def _manifest_path_for_entry(entry_path: Path) -> Optional[Path]:
    current = entry_path.parent
    while True:
        candidate = current / "Cargo.toml"
        if candidate.is_file():
            return candidate.resolve()
        if current.parent == current:
            return None
        current = current.parent


def _direct_dependency_entrypoints(manifest: CargoManifest) -> Dict[str, Path]:
    direct: Dict[str, Path] = {}
    for dep_name, dep_dir in manifest.dependencies.items():
        dep_manifest_path = _manifest_path_for_dependency(dep_dir)
        if dep_manifest_path is not None:
            dep_manifest = load_cargo_manifest(dep_manifest_path)
            if dep_manifest.lib is not None and dep_manifest.lib.path.is_file():
                direct[dep_name] = dep_manifest.lib.path
        elif (dep_dir / "src" / "lib.rs").is_file():
            direct[dep_name] = (dep_dir / "src" / "lib.rs").resolve()
    return direct


def _check_dependency_cycles(manifest: CargoManifest) -> None:
    def visit(current: CargoManifest, path_stack: List[Path], name_stack: List[str], visited: Set[Path]) -> None:
        for dep_name, dep_dir in current.dependencies.items():
            dep_manifest_path = _manifest_path_for_dependency(dep_dir)
            if dep_manifest_path is None:
                continue
            dependency = load_cargo_manifest(dep_manifest_path)
            dep_root = dependency.root_dir.resolve()
            if dep_root in path_stack:
                cycle_start = path_stack.index(dep_root)
                chain = name_stack[cycle_start:] + [dependency.package_name]
                raise CargoDependencyCycleError(
                    "dependency cycle: " + " -> ".join(chain)
                )
            if dep_root in visited:
                continue
            visit(dependency, [*path_stack, dep_root], [*name_stack, dependency.package_name], visited)
            visited.add(dep_root)

    root = manifest.root_dir.resolve()
    visit(manifest, [root], [manifest.package_name], {root})


def resolve_manifest_dependencies(manifest: CargoManifest) -> Dict[str, Path]:
    """Return this package's library and direct path dependency entry points."""
    _check_dependency_cycles(manifest)
    extra: Dict[str, Path] = {}
    if manifest.lib is not None and manifest.lib.path.is_file():
        extra[manifest.lib.name] = manifest.lib.path
    extra.update(_direct_dependency_entrypoints(manifest))
    return extra


def collect_test_functions(
    items: List[Item],
    display_prefix: str = "",
    ir_prefix: str = "",
) -> List[Tuple[str, str, bool]]:
    """Return list of (display_name, ir_fn_name, should_panic) for #[test] functions."""
    tests: List[Tuple[str, str, bool]] = []
    for item in items:
        if isinstance(item, FnDef):
            if "test" in item.attributes:
                should_panic = any("should_panic" in a for a in item.attributes)
                disp = f"{display_prefix}{item.name}"
                ir_name = f"{ir_prefix}{item.name}"
                tests.append((disp, ir_name, should_panic))
        elif isinstance(item, ModDef) and item.items is not None:
            tests.extend(
                collect_test_functions(
                    item.items,
                    display_prefix=f"{display_prefix}{item.name}::",
                    ir_prefix=f"{ir_prefix}{item.name}__",
                )
            )
    return tests


@dataclass
class TestCaseResult:
    name: str
    passed: bool
    backend: str
    message: str = ""


@dataclass
class TestSuiteResult:
    success: bool
    results: List[TestCaseResult] = field(default_factory=list)
    diagnostics_text: str = ""
    outputs: Dict[str, str] = field(default_factory=dict)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if not r.passed)


def run_crate_tests(
    entry_path: Path,
    opt_level: int = 1,
    panic_mode: str = "unwind",
    backend: str = "both",
    extra_crates: Optional[Dict[str, Path]] = None,
    filter_name: Optional[str] = None,
) -> TestSuiteResult:
    diags = DiagnosticBag()
    sources: Dict[str, str] = {}
    crate = load_crate_from_file(entry_path, diags, sources, extra_crates=extra_crates)
    if diags.has_errors or crate is None:
        return TestSuiteResult(False, diagnostics_text=diags.format_all(sources))

    resolver = NameResolver(diagnostics=diags)
    resolver.resolve(crate)
    if diags.has_errors:
        return TestSuiteResult(False, diagnostics_text=diags.format_all(sources))

    tc = TypeChecker(resolver, diagnostics=diags)
    tc.check_crate(crate)
    if diags.has_errors:
        return TestSuiteResult(False, diagnostics_text=diags.format_all(sources))

    bc = BorrowChecker(tc, diagnostics=diags)
    bc.check_crate(crate)
    if diags.has_errors:
        return TestSuiteResult(False, diagnostics_text=diags.format_all(sources))

    tests = collect_test_functions(crate.items)
    if filter_name:
        tests = [t for t in tests if filter_name in t[0]]

    if not tests:
        return TestSuiteResult(True, results=[])

    lowerer = IRLowerer(tc)
    ir_mod = lowerer.lower_crate(crate)
    opt = IROptimizer(level=opt_level)
    opt.optimize(ir_mod)

    results: List[TestCaseResult] = []
    outputs: Dict[str, str] = {}

    if backend in ("interp", "both"):
        interpreter_output: List[str] = []
        for disp, ir_name, should_panic in tests:
            buf = io.StringIO()
            interp = IRInterpreter(ir_mod, stdout=buf, panic_mode=panic_mode)
            try:
                interp.run(ir_name)
                if should_panic:
                    results.append(TestCaseResult(disp, False, "interp", "expected panic, but test completed normally"))
                else:
                    results.append(TestCaseResult(disp, True, "interp"))
            except RustPanicError as exc:
                if should_panic:
                    results.append(TestCaseResult(disp, True, "interp"))
                else:
                    results.append(TestCaseResult(disp, False, "interp", f"panicked: {exc}"))
            except Exception as exc:
                results.append(TestCaseResult(disp, False, "interp", f"error: {exc}"))
            interpreter_output.append(buf.getvalue())
        outputs["interp"] = "".join(interpreter_output)

    if backend in ("native", "both"):
        # Build a C99 test runner binary that executes each test inside PyRustUnwindFrame
        test_ir = IRModule(
            functions=[fn for fn in ir_mod.functions if fn.name != "main"],
            structs=ir_mod.structs,
            enums=ir_mod.enums,
            globals=ir_mod.globals,
            vtables=ir_mod.vtables,
        )
        c_src = CCodeGenerator(test_ir, panic_mode="unwind").generate()
        lines = [c_src, "", "int main(void) {", "    int _failed = 0;"]
        for disp, ir_name, should_panic in tests:
            safe_disp = disp.replace("\\", "\\\\").replace('"', '\\"')
            lines.append("    {")
            lines.append("        PyRustUnwindFrame _uw;")
            lines.append("        _uw.prev = pyrust_unwind_top;")
            lines.append("        pyrust_unwind_top = &_uw;")
            lines.append("        int _panicked = 0;")
            lines.append("        if (setjmp(_uw.buf) == 0) {")
            lines.append(f"            {ir_name}();")
            lines.append("            pyrust_unwind_top = _uw.prev;")
            lines.append("        } else {")
            lines.append("            pyrust_unwind_top = _uw.prev;")
            lines.append("            _panicked = 1;")
            lines.append("        }")
            if should_panic:
                lines.append(f'        if (_panicked) {{ printf("PYRUST_TEST_PASS %s\\n", "{safe_disp}"); }}')
                lines.append(f'        else {{ printf("PYRUST_TEST_FAIL %s expected panic\\n", "{safe_disp}"); _failed++; }}')
            else:
                lines.append(f'        if (!_panicked) {{ printf("PYRUST_TEST_PASS %s\\n", "{safe_disp}"); }}')
                lines.append(f'        else {{ printf("PYRUST_TEST_FAIL %s panicked: %s\\n", "{safe_disp}", pyrust_panic_msg); _failed++; }}')
            lines.append("    }")
        lines.append("    return _failed ? 101 : 0;")
        lines.append("}")
        full_c = "\n".join(lines)

        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "test_runner"
            ok, err = compile_c_to_binary(full_c, bin_path)
            if not ok:
                return TestSuiteResult(False, results=results, diagnostics_text=f"native C test compilation failed: {err}")
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
            outputs["native"] = proc.stdout
            parsed_native: Dict[str, Tuple[bool, str]] = {}
            for line in proc.stdout.splitlines():
                if line.startswith("PYRUST_TEST_PASS "):
                    tname = line[len("PYRUST_TEST_PASS "):].strip()
                    parsed_native[tname] = (True, "")
                elif line.startswith("PYRUST_TEST_FAIL "):
                    rest = line[len("PYRUST_TEST_FAIL "):].strip()
                    parts = rest.split(" ", 1)
                    tname = parts[0]
                    msg = parts[1] if len(parts) > 1 else "failed"
                    parsed_native[tname] = (False, msg)
            for disp, _, _ in tests:
                if disp in parsed_native:
                    ok_t, msg = parsed_native[disp]
                    results.append(TestCaseResult(disp, ok_t, "native", msg))
                else:
                    results.append(TestCaseResult(disp, False, "native", f"did not report status (exit {proc.returncode})"))

    all_ok = all(r.passed for r in results)
    return TestSuiteResult(all_ok, results=results, outputs=outputs)
