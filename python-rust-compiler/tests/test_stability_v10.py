"""Stability and production readiness tests for PyRust 1.0.0."""

import io
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from py_rust import __version__
from py_rust.compiler.cli import main as cli_main
from py_rust.compiler.driver import CompilerDriver
from _native_test_utils import sanitizer_flags


class TestStabilityV10(unittest.TestCase):
    def _assert_both_and_sanitized_c(self, src: str, expected_stdout: str, expected_code: int = 0) -> None:
        drv = CompilerDriver()
        res_i, out_i, code_i = drv.run_interp(src)
        self.assertTrue(res_i.success, res_i.format_diagnostics())
        self.assertEqual(code_i, expected_code, out_i)
        self.assertEqual(out_i, expected_stdout)

        res_c, out_c, code_c = drv.run_native(src)
        self.assertTrue(res_c.success, res_c.format_diagnostics())
        self.assertEqual(code_c, expected_code, out_c)
        self.assertEqual(out_c, expected_stdout)

        gcc = shutil.which("gcc") or shutil.which("cc")
        if gcc and res_c.c_source:
            with tempfile.TemporaryDirectory() as td:
                c_file = Path(td) / "prog.c"
                bin_file = Path(td) / "prog"
                c_file.write_text(res_c.c_source, encoding="utf-8")
                comp = subprocess.run(
                    [
                        gcc,
                        "-std=c99",
                        "-Wall",
                        "-Wextra",
                        "-Werror=incompatible-pointer-types",
                        *sanitizer_flags(),
                        str(c_file),
                        "-o",
                        str(bin_file),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(comp.returncode, 0, f"gcc failed:\n{comp.stderr}")
                run = subprocess.run([str(bin_file)], capture_output=True, text=True)
                self.assertEqual(run.returncode, expected_code, run.stderr)
                self.assertEqual(run.stdout, expected_stdout)

    def test_version_is_1_0_0(self) -> None:
        self.assertEqual(__version__, "1.0.0")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["info"])
        self.assertEqual(rc, 0)
        self.assertIn("py-rust 1.0.0", buf.getvalue())

    def test_if_let_and_while_let_both_backends(self) -> None:
        src = """
        enum Msg {
            Num(i32),
            Quit,
        }
        fn main() {
            let m = Some(42);
            if let Some(x) = m {
                println!("got {}", x);
            } else {
                println!("none");
            }
            let mut v = Vec::new();
            v.push(1);
            v.push(2);
            v.push(3);
            while let Some(x) = v.pop() {
                println!("pop {}", x);
            }
            let msg = Msg::Num(99);
            if let Msg::Num(n) = msg {
                println!("msg {}", n);
            }
        }
        """
        self._assert_both_and_sanitized_c(src, "got 42\npop 3\npop 2\npop 1\nmsg 99\n")

    def test_wildcard_let_drops_cleanly(self) -> None:
        src = """
        struct Guard { id: i32 }
        impl Drop for Guard {
            fn drop(&mut self) {
                println!("drop {}", self.id);
            }
        }
        fn main() {
            let _ = Guard { id: 1 };
            println!("after");
        }
        """
        # Verify both backends execute Drop without leaking under LeakSanitizer
        drv = CompilerDriver()
        res_i, out_i, code_i = drv.run_interp(src)
        self.assertTrue(res_i.success, res_i.format_diagnostics())
        self.assertEqual(code_i, 0)
        self.assertIn("drop 1", out_i)
        self._assert_both_and_sanitized_c(src, out_i)

    def test_box_dyn_fn_and_ref_dyn_fn(self) -> None:
        src = """
        fn apply_box(f: Box<dyn Fn(i32) -> i32>, x: i32) -> i32 {
            f(x)
        }
        fn main() {
            let offset = 10;
            let b: Box<dyn Fn(i32) -> i32> = Box::new(move |x: i32| x + offset);
            println!("res={}", apply_box(b, 32));
        }
        """
        self._assert_both_and_sanitized_c(src, "res=42\n")

    def test_complex_async_drop_result_and_rc_weak(self) -> None:
        src = """
        use std::rc::{Rc, Weak};
        struct Res { tag: i32 }
        impl Drop for Res {
            fn drop(&mut self) {
                println!("drop Res {}", self.tag);
            }
        }
        fn maybe_fail(ok: bool) -> Result<i32, i32> {
            if ok { Ok(10) } else { Err(77) }
        }
        async fn work(ok: bool) -> Result<i32, i32> {
            let _r = Res { tag: 1 };
            yield_now().await;
            let v = maybe_fail(ok)?;
            Ok(v + 5)
        }
        fn main() {
            let r = Rc::new(123);
            let w: Weak<i32> = Rc::downgrade(&r);
            println!("strong={} weak={}", Rc::strong_count(&r), Rc::weak_count(&r));
            if let Some(up) = w.upgrade() {
                println!("up={}", *up);
            }
            let a = block_on(work(true));
            let b = block_on(work(false));
            if let Ok(v) = a { println!("a={}", v); }
            if let Err(e) = b { println!("b=Err({})", e); }
        }
        """
        self._assert_both_and_sanitized_c(
            src,
            "strong=1 weak=1\nup=123\ndrop Res 1\ndrop Res 1\na=15\nb=Err(77)\n",
        )


if __name__ == "__main__":
    unittest.main()
