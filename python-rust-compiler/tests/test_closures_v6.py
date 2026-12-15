"""Comprehensive tests for PyRust 0.6.0: Closure Environments, Fn/FnMut/FnOnce, Drop, Combinators, and UnwindSafe."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from py_rust.compiler.driver import CompilerDriver
from _native_test_utils import sanitizer_flags


class TestClosuresV6(unittest.TestCase):
    def _assert_both_and_sanitized_c(
        self,
        src: str,
        expected_out: str,
        expected_rc: int = 0,
        panic_mode: str = "unwind",
    ) -> None:
        drv = CompilerDriver(panic_mode=panic_mode)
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

    def test_capture_modes_and_multiple_captures(self) -> None:
        src = """
        fn main() {
            let a = 10;
            let b = 20;
            let f_imm = |x: i32| x + a + b;
            println!("{} {}", f_imm(5), a);

            let mut count = 0;
            let mut inc = |step: i32| {
                count += step;
                count
            };
            let c1 = inc(2);
            let c2 = inc(3);
            println!("{} {} {}", c1, c2, count);

            let s = String::from("moved");
            let n = 42;
            let f_move = move || {
                println!("{} {}", s, n);
            };
            f_move();
            f_move();
        }
        """
        self._assert_both_and_sanitized_c(src, "35 10\n2 5 5\nmoved 42\nmoved 42\n")

    def test_nested_closures_and_struct_field_captures(self) -> None:
        src = """
        struct Point {
            x: i32,
            y: i32,
        }

        fn main() {
            let p = Point { x: 3, y: 4 };
            let scale = 2;
            let outer = |dx: i32| {
                let inner = |dy: i32| (p.x + dx) * scale + (p.y + dy);
                inner(1)
            };
            println!("{}", outer(5));

            let mut acc = 10;
            let mut m_outer = |v: i32| {
                let mut m_inner = |k: i32| {
                    acc += v * k;
                };
                m_inner(3);
            };
            m_outer(4);
            println!("{}", acc);
        }
        """
        self._assert_both_and_sanitized_c(src, "21\n22\n")

    def test_returning_and_passing_closures(self) -> None:
        src = """
        fn make_adder(base: i32) -> impl Fn(i32) -> i32 {
            move |x: i32| base + x
        }

        fn apply<F: Fn(i32) -> i32>(f: F, x: i32) -> i32 {
            f(x)
        }

        fn apply_impl(f: impl Fn(i32) -> i32, x: i32) -> i32 {
            f(x)
        }

        fn run_twice<F: FnMut()>(mut f: F) {
            f();
            f();
        }

        fn consume_once<F: FnOnce() -> String>(f: F) -> String {
            f()
        }

        fn main() {
            let add5 = make_adder(5);
            println!("{} {}", apply(add5, 10), apply_impl(make_adder(7), 3));

            let mut hits = 0;
            run_twice(|| {
                hits += 1;
            });
            println!("hits={}", hits);

            let msg = String::from("hello_once");
            let got = consume_once(move || msg);
            println!("{}", got);
        }
        """
        self._assert_both_and_sanitized_c(src, "15 10\nhits=2\nhello_once\n")

    def test_fn_mut_once_diagnostics(self) -> None:
        # E0382: calling FnOnce closure twice
        self._assert_compile_error(
            """
            struct Boxed { v: String }
            fn take(b: Boxed) -> String { b.v }
            fn main() {
                let b = Boxed { v: String::from("x") };
                let f = move || take(b);
                let _a = f();
                let _b = f();
            }
            """,
            "E0382",
        )
        # E0596: calling FnMut closure through immutable binding
        self._assert_compile_error(
            """
            fn main() {
                let mut x = 0;
                let f = || { x += 1; };
                f();
            }
            """,
            "E0596",
        )
        # E0373: returning non-move closure that borrows local
        self._assert_compile_error(
            """
            fn bad() -> impl Fn() -> i32 {
                let x = 10;
                || x
            }
            fn main() {}
            """,
            "E0373",
        )

    def test_drop_captures_and_no_double_drop(self) -> None:
        src = """
        struct Tracer {
            id: i32,
        }

        impl Drop for Tracer {
            fn drop(&mut self) {
                println!("drop {}", self.id);
            }
        }

        fn consume(t: Tracer) {
            println!("consumed {}", t.id);
        }

        fn main() {
            {
                let t1 = Tracer { id: 1 };
                let _unused = move || {
                    println!("never {}", t1.id);
                };
            }
            println!("after unused");
            {
                let t2 = Tracer { id: 2 };
                let f_once = move || {
                    consume(t2);
                };
                f_once();
            }
            println!("after f_once");
        }
        """
        self._assert_both_and_sanitized_c(
            src,
            "drop 1\nafter unused\nconsumed 2\ndrop 2\nafter f_once\n",
        )

    def test_combinators_with_capturing_closures(self) -> None:
        src = """
        fn main() {
            let mut v = Vec::new();
            v.push(1);
            v.push(2);
            v.push(3);
            v.push(4);

            let factor = 10;
            let scaled = v.iter().map(|x: i32| x * factor).collect();
            let threshold = 20;
            let big = scaled.iter().filter(|x: i32| x > threshold).collect();
            println!("sum={} len={}", big.iter().sum(), big.len());

            let target = 30;
            let has_target = big.iter().any(|x: i32| x == target);
            let all_pos = big.iter().all(|x: i32| x > 0);
            let bonus = 5;
            let folded = big.iter().fold(0, |acc: i32, x: i32| acc + x + bonus);
            println!("any={} all={} fold={}", has_target, all_pos, folded);

            let o = Some(7);
            let o2 = o.map(|x: i32| x + factor);
            println!("opt={}", o2.unwrap());

            let r: Result<i32, i32> = Ok(3);
            let r2 = r.map(|x: i32| x * factor);
            println!("res={}", r2.unwrap());
        }
        """
        self._assert_both_and_sanitized_c(
            src,
            "sum=70 len=2\nany=true all=true fold=80\nopt=17\nres=30\n",
        )

    def test_unwind_safe_and_catch_unwind_with_captures(self) -> None:
        # &mut capture in catch_unwind rejected with E0277
        self._assert_compile_error(
            """
            use std::panic::catch_unwind;
            fn main() {
                let mut x = 1;
                let _r = catch_unwind(|| {
                    x += 1;
                });
            }
            """,
            "E0277",
        )

        # AssertUnwindSafe + nested catch_unwind + Drop capture
        src = """
        use std::panic::{catch_unwind, AssertUnwindSafe};

        struct Guard {
            id: i32,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                println!("guard {}", self.id);
            }
        }

        fn main() {
            let mut counter = 10;
            let r1 = catch_unwind(AssertUnwindSafe(|| {
                let _g = Guard { id: 1 };
                counter += 5;
                let inner = catch_unwind(|| {
                    let _g2 = Guard { id: 2 };
                    panic!("inner boom");
                });
                println!("inner_err={}", inner.is_err());
                counter
            }));
            println!("r1_ok={} val={} counter={}", r1.is_ok(), r1.unwrap(), counter);

            let r2 = catch_unwind(|| {
                let g3 = Guard { id: 3 };
                if g3.id > 0 {
                    panic!("outer boom");
                }
                0
            });
            println!("r2_err={}", r2.is_err());
        }
        """
        self._assert_both_and_sanitized_c(
            src,
            "guard 2\ninner_err=true\nguard 1\nr1_ok=true val=15 counter=15\nguard 3\nr2_err=true\n",
        )

    def test_panic_abort_with_closure(self) -> None:
        src = """
        use std::panic::catch_unwind;
        fn main() {
            let x = 42;
            let _ = catch_unwind(move || {
                if x == 42 {
                    panic!("aborting");
                }
            });
            println!("unreachable");
        }
        """
        drv = CompilerDriver(panic_mode="abort")
        _, out_vm, rc_vm = drv.run_interp(src)
        self.assertEqual(rc_vm, 101)
        self.assertNotIn("unreachable", out_vm)

        res_c = drv.run_native(src)
        self.assertEqual(res_c[2], 101)
        self.assertNotIn("unreachable", res_c[1])


if __name__ == "__main__":
    unittest.main()
