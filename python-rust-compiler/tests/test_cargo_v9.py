"""Tests for PyRust 0.9.0: Cargo projects, multi-file modules, path deps, and #[test] runner."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from py_rust.compiler.cargo import (
    load_cargo_manifest,
    resolve_manifest_dependencies,
    run_crate_tests,
)
from py_rust.compiler.cli import main as cli_main
from py_rust.compiler.driver import CompilerDriver


class TestCargoV9(unittest.TestCase):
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
            self.assertTrue((app / "target" / "debug" / "demo").is_file())


if __name__ == "__main__":
    unittest.main()
