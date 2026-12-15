"""Comprehensive tests for PyRust 0.8.0: Async/await, Futures, State-Machine Lowering, Poll, and Drop."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from py_rust.compiler.driver import CompilerDriver
from _native_test_utils import sanitizer_flags


class TestAsyncV8(unittest.TestCase):
    def _assert_both_and_sanitized_c(
        self,
        src: str,
        expected_out: str,
        expected_rc: int = 0,
    ) -> None:
        drv = CompilerDriver()
        res_vm, out_vm, rc_vm = drv.run_interp(src)
        self.assertFalse(res_vm.diagnostics.has_errors, res_vm.diagnostics.format_all())
        self.assertEqual(rc_vm, expected_rc)
        self.assertEqual(out_vm, expected_out)

        res_c = drv.compile(src)
        self.assertFalse(res_c.diagnostics.has_errors, res_c.diagnostics.format_all())
        assert res_c.c_source is not None

        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "prog.c"
            bin_path = Path(td) / "prog"
            c_path.write_text(res_c.c_source)
            comp = subprocess.run(
                [
                    "gcc",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror=incompatible-pointer-types",
                    *sanitizer_flags(),
                    "-g",
                    str(c_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, f"gcc failed:\n{comp.stderr}\n--- C ---\n{res_c.c_source}")
            run = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(run.returncode, expected_rc, f"stderr:\n{run.stderr}")
            self.assertEqual(run.stdout, expected_out)

    def _assert_compile_error(self, src: str, expected_code: str) -> None:
        drv = CompilerDriver()
        res = drv.compile(src)
        self.assertTrue(res.diagnostics.has_errors, f"Expected {expected_code}, but compiled cleanly!")
        codes = [d.code for d in res.diagnostics.diagnostics]
        self.assertIn(expected_code, codes, f"Expected {expected_code} in {codes}: {res.diagnostics.format_all()}")

    def test_async_fn_and_yield_now_state_machine(self) -> None:
        src = """
        struct DropLog { id: i32 }
        impl Drop for DropLog {
            fn drop(&mut self) { println!("drop {}", self.id); }
        }

        async fn step(n: i32) -> i32 {
            let d = DropLog { id: n };
            println!("before {}", d.id);
            yield_now().await;
            println!("after {}", d.id);
            n * 10
        }

        async fn pipeline(x: i32) -> i32 {
            let a = step(x).await;
            let b = async move { step(x + 1).await }.await;
            a + b
        }

        fn main() {
            let r = block_on(pipeline(2));
            println!("res={}", r);
        }
        """
        self._assert_both_and_sanitized_c(
            src,
            "before 2\nafter 2\ndrop 2\nbefore 3\nafter 3\ndrop 3\nres=50\n",
        )

    def test_async_ready_and_loop_await(self) -> None:
        src = """
        async fn sum_async(n: i32) -> i32 {
            let mut total = 0;
            let mut i = 1;
            while i <= n {
                let v = ready(i).await;
                yield_now().await;
                total = total + v;
                i = i + 1;
            }
            total
        }

        fn main() {
            println!("sum={}", block_on(sum_async(4)));
        }
        """
        self._assert_both_and_sanitized_c(src, "sum=10\n")

    def test_async_early_return_and_drop(self) -> None:
        src = """
        struct Guard { id: i32 }
        impl Drop for Guard {
            fn drop(&mut self) { println!("drop {}", self.id); }
        }

        async fn check(flag: bool) -> i32 {
            let g = Guard { id: 7 };
            yield_now().await;
            if flag {
                return g.id * 2;
            }
            0
        }

        fn main() {
            println!("v={}", block_on(check(true)));
        }
        """
        self._assert_both_and_sanitized_c(src, "drop 7\nv=14\n")

    def test_unpolled_future_drop_cleanup(self) -> None:
        src = """
        struct Bag { id: i32 }
        impl Drop for Bag {
            fn drop(&mut self) { println!("drop {}", self.id); }
        }

        async fn hold(b: Bag) -> i32 {
            yield_now().await;
            b.id
        }

        fn main() {
            {
                let _f = hold(Bag { id: 42 });
            }
            println!("after scope");
        }
        """
        self._assert_both_and_sanitized_c(src, "drop 42\nafter scope\n")

    def test_custom_future_trait_impl(self) -> None:
        src = """
        trait Future {
            type Output;
            fn poll(&mut self, cx: &mut Context) -> Poll<Self::Output>;
        }

        struct Countdown {
            rem: i32,
        }

        impl Future for Countdown {
            type Output = i32;
            fn poll(&mut self, _cx: &mut Context) -> Poll<i32> {
                println!("poll {}", self.rem);
                if self.rem == 0 {
                    Poll::Ready(100)
                } else {
                    self.rem = self.rem - 1;
                    Poll::Pending
                }
            }
        }

        async fn run_custom() -> i32 {
            let c = Countdown { rem: 2 };
            c.await
        }

        fn main() {
            println!("out={}", block_on(run_custom()));
        }
        """
        self._assert_both_and_sanitized_c(src, "poll 2\npoll 1\npoll 0\nout=100\n")

    def test_await_outside_async_rejected(self) -> None:
        src = """
        async fn f() -> i32 { 1 }
        fn main() {
            let _x = f().await;
        }
        """
        self._assert_compile_error(src, "E0728")

    def test_await_non_future_rejected(self) -> None:
        src = """
        async fn main_async() -> i32 {
            42.await
        }
        fn main() {}
        """
        self._assert_compile_error(src, "E0277")


if __name__ == "__main__":
    unittest.main()
