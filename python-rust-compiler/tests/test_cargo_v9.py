"""Tests for PyRust 0.9.0: Cargo projects, multi-file modules, path deps, and #[test] runner."""

import io
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from py_rust.compiler.cargo import (
    load_cargo_manifest,
    resolve_manifest_dependencies,
    run_crate_tests,
)
from py_rust.compiler.cli import main as cli_main
from py_rust.compiler.driver import CompilerDriver


def _write_project(root: Path, files: dict[str, str]) -> None:
    for relative_path, contents in files.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")


class TestCargoV9(unittest.TestCase):
    def _run_cli(self, args: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli_main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def _run_real_cargo(self, manifest: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["cargo", "run", "--quiet", "--manifest-path", str(manifest)],
            cwd=manifest.parent,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_multifile_mod_and_nested_mod_rs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "main.rs").write_text(
                "mod math;\nmod util;\nuse math::add;\nuse util::ops::mul;\n"
                "fn main() {\n    println!(\"{} {}\", add(2, 3), mul(4, 5));\n}\n",
                encoding="utf-8",
            )
            (root / "math.rs").write_text(
                "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
                encoding="utf-8",
            )
            (root / "util").mkdir()
            (root / "util" / "mod.rs").write_text(
                "pub mod ops;\n",
                encoding="utf-8",
            )
            (root / "util" / "ops.rs").write_text(
                "pub fn mul(a: i32, b: i32) -> i32 { a * b }\n",
                encoding="utf-8",
            )

            drv = CompilerDriver()
            r1, out1, c1 = drv.run_file_interp(root / "main.rs")
            self.assertTrue(r1.success, r1.format_diagnostics())
            self.assertEqual(c1, 0)
            self.assertEqual(out1, "5 20\n")

            r2, out2, c2 = drv.run_file_native(root / "main.rs")
            self.assertTrue(r2.success, r2.format_diagnostics())
            self.assertEqual(c2, 0)
            self.assertEqual(out2, "5 20\n")

    def test_missing_module_diagnostic_e0583(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "main.rs").write_text("mod nonexistent;\nfn main() {}\n", encoding="utf-8")
            res = CompilerDriver().check_file(root / "main.rs")
            self.assertFalse(res.success)
            diag = res.format_diagnostics()
            self.assertIn("E0583", diag)
            self.assertIn("nonexistent", diag)

    def test_multifile_error_reports_submodule_filename(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "main.rs").write_text("mod broken;\nfn main() {}\n", encoding="utf-8")
            (root / "broken.rs").write_text(
                "pub fn bad() -> i32 {\n    let x: i32 = true;\n    x\n}\n",
                encoding="utf-8",
            )
            res = CompilerDriver().check_file(root / "main.rs")
            self.assertFalse(res.success)
            diag = res.format_diagnostics()
            self.assertIn("broken.rs", diag)

    def test_cargo_manifest_lib_bin_and_path_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            # Path dependency crate
            dep = ws / "geom"
            (dep / "src").mkdir(parents=True)
            (dep / "Cargo.toml").write_text(
                '[package]\nname = "geom"\nversion = "0.1.0"\nedition = "2021"\n',
                encoding="utf-8",
            )
            (dep / "src" / "lib.rs").write_text(
                "pub fn area(w: i32, h: i32) -> i32 { w * h }\n",
                encoding="utf-8",
            )

            # Main app crate with both src/lib.rs and src/main.rs
            app = ws / "app"
            (app / "src").mkdir(parents=True)
            (app / "Cargo.toml").write_text(
                '[package]\nname = "app"\nversion = "0.2.0"\nedition = "2021"\n\n'
                '[dependencies]\ngeom = { path = "../geom" }\n',
                encoding="utf-8",
            )
            (app / "src" / "lib.rs").write_text(
                "pub fn double_area(w: i32, h: i32) -> i32 { w * h * 2 }\n",
                encoding="utf-8",
            )
            (app / "src" / "main.rs").write_text(
                "use geom::area;\nuse app::double_area;\n"
                "fn main() {\n    println!(\"{} {}\", area(3, 4), double_area(3, 4));\n}\n",
                encoding="utf-8",
            )

            manifest = load_cargo_manifest(app / "Cargo.toml")
            self.assertEqual(manifest.package_name, "app")
            self.assertIsNotNone(manifest.lib)
            self.assertEqual(len(manifest.bins), 1)
            extra = resolve_manifest_dependencies(manifest)
            self.assertIn("geom", extra)
            self.assertIn("app", extra)

            drv = CompilerDriver()
            r1, out1, _ = drv.run_file_interp(manifest.bins[0].path, extra_crates=extra)
            self.assertTrue(r1.success, r1.format_diagnostics())
            self.assertEqual(out1, "12 24\n")

            r2, out2, _ = drv.run_file_native(manifest.bins[0].path, extra_crates=extra)
            self.assertTrue(r2.success, r2.format_diagnostics())
            self.assertEqual(out2, "12 24\n")

    @unittest.skipIf(shutil.which("cargo") is None, "cargo is not installed")
    def test_nested_module_paths_and_library_binary_targets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = Path(td) / "multi-target"
            _write_project(
                app,
                {
                    "Cargo.toml": (
                        '[package]\nname = "multi-target"\nversion = "0.1.0"\nedition = "2021"\n'
                    ),
                    "src/lib.rs": (
                        "pub mod net;\n"
                        "pub mod peer;\n"
                        "pub fn root_helper() -> i32 { 1 }\n"
                    ),
                    "src/net/mod.rs": (
                        "pub mod http;\n"
                        "fn local() -> i32 { 3 }\n"
                        "pub fn helper() -> i32 { 2 }\n"
                        "pub fn combined() -> i32 { self::local() + super::root_helper() }\n"
                    ),
                    "src/net/http.rs": (
                        "fn local() -> i32 { 4 }\n"
                        "pub fn get() -> i32 { self::local() + super::helper() + crate::root_helper() }\n"
                    ),
                    "src/peer.rs": (
                        "pub fn via_public_path() -> i32 { crate::net::http::get() }\n"
                    ),
                    "src/main.rs": (
                        "fn main() {\n"
                        "    println!(\"{} {} {}\", multi_target::net::http::get(), "
                        "multi_target::net::combined(), multi_target::peer::via_public_path());\n"
                        "}\n"
                    ),
                },
            )
            manifest = app / "Cargo.toml"
            cargo = self._run_real_cargo(manifest)
            self.assertEqual(cargo.returncode, 0, cargo.stderr)
            self.assertEqual(cargo.stdout, "7 4 7\n")

            for extra in ([], ["--interp"]):
                code, output, error = self._run_cli(
                    ["cargo", "run", "--manifest-path", str(manifest), *extra]
                )
                self.assertEqual(code, 0, error)
                self.assertEqual(output, cargo.stdout)

    def test_private_sibling_module_access_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = Path(td) / "private-access"
            _write_project(
                app,
                {
                    "Cargo.toml": (
                        '[package]\nname = "private-access"\nversion = "0.1.0"\nedition = "2021"\n'
                    ),
                    "src/lib.rs": "pub mod net;\nmod sibling;\n",
                    "src/net.rs": "fn secret() -> i32 { 7 }\n",
                    "src/sibling.rs": (
                        "pub fn leak() -> i32 { crate::net::secret() }\n"
                    ),
                    "src/main.rs": "fn main() {}\n",
                },
            )
            code, _, error = self._run_cli(
                ["cargo", "check", "--manifest-path", str(app / "Cargo.toml")]
            )
            self.assertNotEqual(code, 0)
            self.assertIn("secret", error)
            self.assertTrue("private" in error or "E0603" in error, error)

    @unittest.skipIf(shutil.which("cargo") is None, "cargo is not installed")
    def test_local_path_dependencies_traits_and_transitive_visibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            _write_project(
                workspace / "math_lib",
                {
                    "Cargo.toml": (
                        '[package]\nname = "math-lib"\nversion = "0.1.0"\nedition = "2021"\n'
                    ),
                    "src/lib.rs": (
                        "pub struct Number { pub value: i32 }\n"
                        "pub trait Measure { fn measure(&self) -> i32; }\n"
                        "pub fn double(number: Number) -> i32 { number.value * 2 }\n"
                    ),
                },
            )
            _write_project(
                workspace / "app",
                {
                    "Cargo.toml": (
                        '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n\n'
                        '[dependencies]\nmath-lib = { path = "../math_lib" }\n'
                    ),
                    "src/main.rs": (
                        "use math_lib::Measure;\n"
                        "struct LocalMeasure { value: i32 }\n"
                        "impl math_lib::Measure for LocalMeasure {\n"
                        "    fn measure(&self) -> i32 { self.value }\n"
                        "}\n"
                        "fn main() {\n"
                        "    let local = LocalMeasure { value: 21 };\n"
                        "    let foreign = math_lib::Number { value: local.measure() };\n"
                        "    println!(\"{}\", math_lib::double(foreign));\n"
                        "}\n"
                    ),
                },
            )
            math_app_manifest = workspace / "app" / "Cargo.toml"
            cargo = self._run_real_cargo(math_app_manifest)
            self.assertEqual(cargo.returncode, 0, cargo.stderr)
            self.assertEqual(cargo.stdout, "42\n")
            for extra in ([], ["--interp"]):
                code, output, error = self._run_cli(
                    ["cargo", "run", "--manifest-path", str(math_app_manifest), *extra]
                )
                self.assertEqual(code, 0, error)
                self.assertEqual(output, cargo.stdout)

            _write_project(
                workspace / "core_lib",
                {
                    "Cargo.toml": (
                        '[package]\nname = "core-lib"\nversion = "0.1.0"\nedition = "2021"\n'
                    ),
                    "src/lib.rs": "pub fn seed() -> i32 { 40 }\n",
                },
            )
            _write_project(
                workspace / "mid_lib",
                {
                    "Cargo.toml": (
                        '[package]\nname = "mid-lib"\nversion = "0.1.0"\nedition = "2021"\n\n'
                        '[dependencies]\ncore-lib = { path = "../core_lib" }\n'
                    ),
                    "src/lib.rs": (
                        "pub fn add_two() -> i32 { core_lib::seed() + 2 }\n"
                    ),
                },
            )
            _write_project(
                workspace / "transitive_app",
                {
                    "Cargo.toml": (
                        '[package]\nname = "transitive-app"\nversion = "0.1.0"\nedition = "2021"\n\n'
                        '[dependencies]\nmid-lib = { path = "../mid_lib" }\n'
                    ),
                    "src/main.rs": (
                        "fn main() { println!(\"{}\", mid_lib::add_two()); }\n"
                    ),
                },
            )
            transitive_manifest = workspace / "transitive_app" / "Cargo.toml"
            cargo = self._run_real_cargo(transitive_manifest)
            self.assertEqual(cargo.returncode, 0, cargo.stderr)
            self.assertEqual(cargo.stdout, "42\n")
            for extra in ([], ["--interp"]):
                code, output, error = self._run_cli(
                    ["cargo", "run", "--manifest-path", str(transitive_manifest), *extra]
                )
                self.assertEqual(code, 0, error)
                self.assertEqual(output, cargo.stdout)

            (workspace / "transitive_app" / "src" / "main.rs").write_text(
                "fn main() { println!(\"{}\", core_lib::seed()); }\n",
                encoding="utf-8",
            )
            code, _, error = self._run_cli(
                ["cargo", "check", "--manifest-path", str(transitive_manifest)]
            )
            self.assertNotEqual(code, 0)
            self.assertIn("core_lib", error)

    def test_circular_path_dependencies_fail_with_cycle_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            for name, dependency in (("crate_a", "crate_b"), ("crate_b", "crate_a")):
                _write_project(
                    workspace / name,
                    {
                        "Cargo.toml": (
                            f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n\n'
                            f'[dependencies]\n{dependency} = {{ path = "../{dependency}" }}\n'
                        ),
                        "src/lib.rs": "pub fn value() -> i32 { 1 }\n",
                    },
                )
            code, _, error = self._run_cli(
                [
                    "cargo",
                    "check",
                    "--manifest-path",
                    str(workspace / "crate_a" / "Cargo.toml"),
                ]
            )
            self.assertNotEqual(code, 0)
            self.assertIn("cycle", error.lower())
            self.assertNotIn("RecursionError", error)

    def test_unit_test_runner_and_should_panic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "lib.rs").write_text(
                "fn add(a: i32, b: i32) -> i32 { a + b }\n"
                "fn main() {}\n"
                "mod tests {\n"
                "    use super::add;\n"
                "    #[test]\n"
                "    fn test_add_ok() {\n"
                "        assert_eq!(add(2, 3), 5);\n"
                "    }\n"
                "    #[test]\n"
                "    #[should_panic]\n"
                "    fn test_panics() {\n"
                "        assert_eq!(add(2, 2), 5);\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            res = run_crate_tests(root / "lib.rs", backend="both")
            self.assertTrue(res.success, res.diagnostics_text)
            self.assertEqual(res.passed_count, 4)  # 2 tests * 2 backends
            self.assertEqual(res.failed_count, 0)

    def test_test_runner_continues_after_failures_and_drops_on_panic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = (
                "struct Guard { id: i32 }\n"
                "impl Drop for Guard {\n"
                "    fn drop(&mut self) { println!(\"dropped {}\", self.id); }\n"
                "}\n"
                "fn main() {}\n"
                "#[test]\nfn first_passes() { assert_eq!(2 + 2, 4); }\n"
                "#[test]\nfn second_passes() { assert_eq!(3 * 3, 9); }\n"
                "#[test]\nfn assertion_fails() { assert_eq!(1, 2); }\n"
                "#[test]\n#[should_panic]\n"
                "fn expected_panic_drops_local() { let _guard = Guard { id: 7 }; panic!(\"expected\"); }\n"
                "#[test]\n#[should_panic]\nfn missing_panic_fails() {}\n"
            )
            test_file = root / "main.rs"
            test_file.write_text(source, encoding="utf-8")

            both = run_crate_tests(test_file, backend="both")
            self.assertFalse(both.success)
            self.assertEqual(len(both.results), 10)
            self.assertEqual(both.passed_count, 6)
            self.assertEqual(both.failed_count, 4)
            self.assertEqual(
                sum(r.name == "assertion_fails" and not r.passed for r in both.results),
                2,
            )
            self.assertEqual(
                sum(r.name == "missing_panic_fails" and not r.passed for r in both.results),
                2,
            )
            for backend in ("interp", "native"):
                self.assertIn("dropped 7", both.outputs[backend])

            app = root / "cargo_app"
            _write_project(
                app,
                {
                    "Cargo.toml": (
                        '[package]\nname = "test-runner-fixture"\nversion = "0.1.0"\nedition = "2021"\n'
                    ),
                    "src/main.rs": source,
                },
            )
            for extra in ([], ["--interp"]):
                code, output, error = self._run_cli(
                    [
                        "cargo",
                        "test",
                        "--manifest-path",
                        str(app / "Cargo.toml"),
                        *extra,
                    ]
                )
                self.assertEqual(code, 1)
                self.assertIn("3 passed; 2 failed", output)
                for name in (
                    "first_passes",
                    "second_passes",
                    "assertion_fails",
                    "expected_panic_drops_local",
                    "missing_panic_fails",
                ):
                    self.assertIn(name, output)
                self.assertNotIn("Traceback", error)

    @unittest.skipIf(shutil.which("cargo") is None, "cargo is not installed")
    def test_multifile_miniprojects_match_real_cargo_run(self) -> None:
        projects = {
            "task-store": {
                "Cargo.toml": (
                    '[package]\nname = "task-store"\nversion = "0.1.0"\nedition = "2021"\n'
                ),
                "src/main.rs": (
                    "mod commands;\nuse std::collections::HashMap;\n"
                    "fn main() {\n"
                    "    let mut store: HashMap<i32, i32> = HashMap::new();\n"
                    "    store.insert(1, 2);\n"
                    "    let command = commands::seed();\n"
                    "    let total = store.len() as i32;\n"
                    "    let increment = |value: i32| value + 1;\n"
                    "    match command {\n"
                    "        Ok(value) => println!(\"count={} has1={} next={}\", store.len(), store.contains_key(&1), increment(total + value)),\n"
                    "        Err(_) => println!(\"error\"),\n"
                    "    }\n"
                    "}\n"
                ),
                "src/commands.rs": (
                    "pub trait Command { fn value(&self) -> i32; }\n"
                    "struct Put { value: i32 }\n"
                    "impl Command for Put {\n"
                    "    fn value(&self) -> i32 { self.value }\n"
                    "}\n"
                    "pub fn seed() -> Result<i32, String> {\n"
                    "    let first = Put { value: 2 };\n"
                    "    Ok(first.value())\n"
                    "}\n"
                ),
            },
            "csv-parser": {
                "Cargo.toml": (
                    '[package]\nname = "csv-parser"\nversion = "0.1.0"\nedition = "2021"\n'
                ),
                "src/main.rs": (
                    "mod lexer;\nmod parser;\n"
                    "fn parse_input() -> Result<Vec<i32>, String> {\n"
                    "    let bytes = vec![49, 44, 50, 44, 51];\n"
                    "    let values = lexer::lex(bytes)?;\n"
                    "    parser::parse(values)\n"
                    "}\n"
                    "fn main() {\n"
                    "    match parse_input() {\n"
                    "        Ok(values) => {\n"
                    "            let sum = values.iter().fold(0, |total, value| total + value);\n"
                    "            println!(\"fields={} sum={}\", values.len(), sum);\n"
                    "        },\n"
                    "        Err(error) => println!(\"error={}\", error),\n"
                    "    }\n"
                    "}\n"
                ),
                "src/lexer.rs": (
                    "pub fn lex(input: Vec<i32>) -> Result<Vec<i32>, String> {\n"
                    "    let mut values = Vec::new();\n"
                    "    let mut value = 0;\n"
                    "    let mut have_digit = false;\n"
                    "    let mut index = 0;\n"
                    "    while index < input.len() {\n"
                    "        let byte = input[index];\n"
                    "        if byte >= 48 && byte <= 57 {\n"
                    "            value = value * 10 + byte - 48;\n"
                    "            have_digit = true;\n"
                    "        } else if byte == 44 {\n"
                    "            if !have_digit { return Err(String::from(\"empty field\")); }\n"
                    "            values.push(value);\n"
                    "            value = 0;\n"
                    "            have_digit = false;\n"
                    "        } else {\n"
                    "            return Err(String::from(\"invalid byte\"));\n"
                    "        }\n"
                    "        index += 1;\n"
                    "    }\n"
                    "    if !have_digit { return Err(String::from(\"empty field\")); }\n"
                    "    values.push(value);\n"
                    "    Ok(values)\n"
                    "}\n"
                ),
                "src/parser.rs": (
                    "pub fn parse(values: Vec<i32>) -> Result<Vec<i32>, String> {\n"
                    "    if values.len() == 0 { Err(String::from(\"empty row\")) } else { Ok(values) }\n"
                    "}\n"
                ),
            },
        }

        for project_name, files in projects.items():
            with self.subTest(project=project_name), tempfile.TemporaryDirectory() as td:
                root = Path(td) / project_name
                _write_project(root, files)
                manifest = root / "Cargo.toml"
                cargo = self._run_real_cargo(manifest)
                self.assertEqual(cargo.returncode, 0, cargo.stderr)
                for extra in ([], ["--interp"]):
                    code, output, error = self._run_cli(
                        ["cargo", "run", "--manifest-path", str(manifest), *extra]
                    )
                    self.assertEqual(code, 0, error)
                    self.assertEqual(output, cargo.stdout)

    def test_cli_cargo_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = Path(td) / "demo"
            (app / "src").mkdir(parents=True)
            (app / "Cargo.toml").write_text(
                '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
                encoding="utf-8",
            )
            (app / "src" / "main.rs").write_text(
                "fn sq(x: i32) -> i32 { x * x }\n"
                "fn main() { println!(\"sq={}\", sq(7)); }\n"
                "#[test]\nfn test_sq() { assert_eq!(sq(6), 36); }\n",
                encoding="utf-8",
            )
            mpath = str(app / "Cargo.toml")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_check = cli_main(["cargo", "check", "--manifest-path", mpath])
                rc_build = cli_main(["cargo", "build", "--manifest-path", mpath])
                rc_run = cli_main(["cargo", "run", "--manifest-path", mpath, "--interp"])
                rc_test = cli_main(["cargo", "test", "--manifest-path", mpath])
            out = buf.getvalue()
            self.assertEqual(rc_check, 0, out)
            self.assertEqual(rc_build, 0, out)
            self.assertEqual(rc_run, 0, out)
            self.assertEqual(rc_test, 0, out)
            self.assertIn("sq=49", out)
            self.assertIn("1 passed; 0 failed", out)
            executable_name = "demo.exe" if os.name == "nt" else "demo"
            self.assertTrue((app / "target" / "debug" / executable_name).is_file())


if __name__ == "__main__":
    unittest.main()
