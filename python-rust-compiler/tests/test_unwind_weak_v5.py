import subprocess
import tempfile
import unittest
from pathlib import Path

from py_rust.compiler.driver import CompilerDriver
from _native_test_utils import sanitizer_flags


class TestUnwindWeakV5(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver(panic_mode="unwind")
        self.abort_driver = CompilerDriver(panic_mode="abort")

    def _assert_both_and_sanitized_c(
        self,
        src: str,
        expected_out: str,
        expected_rc: int = 0,
        panic_mode: str = "unwind",
        check_stdout_prefix_only: bool = False,
    ) -> None:
        drv = self.driver if panic_mode == "unwind" else self.abort_driver
        res_vm, out_vm, rc_vm = drv.run_interp(src)
        self.assertFalse(res_vm.diagnostics.has_errors, res_vm.diagnostics.format_all())
        self.assertEqual(rc_vm, expected_rc)
        if check_stdout_prefix_only:
            self.assertTrue(out_vm.startswith(expected_out), f"VM output mismatch:\n{out_vm}\nexpected prefix:\n{expected_out}")
        else:
            self.assertEqual(out_vm, expected_out)

        res_c, out_c, rc_c = drv.run_native(src)
        self.assertFalse(res_c.diagnostics.has_errors, res_c.diagnostics.format_all())
        self.assertEqual(rc_c, expected_rc)
        if check_stdout_prefix_only:
            self.assertTrue(out_c.startswith(expected_out), f"C output mismatch:\n{out_c}\nexpected prefix:\n{expected_out}")
        else:
            self.assertEqual(out_c, expected_out)

        # Compile with -Wall -Wextra -fsanitize=address,undefined (LeakSanitizer enabled)
        with tempfile.TemporaryDirectory() as td:
            c_file = Path(td) / "prog.c"
            bin_file = Path(td) / "prog"
            c_file.write_text(res_c.c_source)
            g = subprocess.run(
                ["gcc", "-std=c99", "-Wall", "-Wextra", *sanitizer_flags(), str(c_file), "-lm", "-o", str(bin_file)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(g.returncode, 0, g.stderr)
            self.assertEqual(g.stderr.strip(), "", f"Unexpected C warnings: {g.stderr}")
            r = subprocess.run([str(bin_file)], capture_output=True, text=True)
            self.assertEqual(r.returncode, expected_rc, r.stderr)
            if expected_rc == 0:
                self.assertEqual(r.stdout, expected_out)
            else:
                # Ensure no LeakSanitizer error in stderr
                self.assertNotIn("LeakSanitizer", r.stderr, r.stderr)
                self.assertNotIn("AddressSanitizer", r.stderr, r.stderr)

    def test_panic_unwinding_runs_destructors_lifo_and_no_leaks(self) -> None:
        src = """
struct Guard { id: i32, msg: String }
impl Drop for Guard {
    fn drop(&mut self) {
        println!("drop {}:{}", self.id, self.msg);
    }
}
fn inner() {
    let _g2 = Guard { id: 2, msg: String::from("inner") };
    let _g3 = Guard { id: 3, msg: String::from("moved") };
    drop(_g3);
    panic!("boom");
}
fn main() {
    let _g1 = Guard { id: 1, msg: String::from("outer") };
    inner();
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "drop 3:moved\ndrop 2:inner\ndrop 1:outer\n",
            expected_rc=101,
            panic_mode="unwind",
            check_stdout_prefix_only=True,
        )

    def test_panic_abort_skips_destructors(self) -> None:
        src = """
struct Guard { id: i32 }
impl Drop for Guard {
    fn drop(&mut self) {
        println!("drop {}", self.id);
    }
}
fn main() {
    let _g1 = Guard { id: 1 };
    panic!("abort now");
}
"""
        res_vm, out_vm, rc_vm = self.abort_driver.run_interp(src)
        self.assertEqual(rc_vm, 101)
        self.assertNotIn("drop 1", out_vm)

        res_c, out_c, rc_c = self.abort_driver.run_native(src)
        self.assertEqual(rc_c, 101)
        self.assertNotIn("drop 1", out_c)

    def test_catch_unwind_and_assert_cleanup(self) -> None:
        src = """
use std::panic::catch_unwind;

struct Guard { id: i32, s: String }
impl Drop for Guard {
    fn drop(&mut self) {
        println!("drop {}:{}", self.id, self.s);
    }
}

fn may_panic(fail: bool) -> i32 {
    let _g = Guard { id: 10, s: String::from("in_catch") };
    assert!(!fail);
    42
}

fn main() {
    let r1 = catch_unwind(|| may_panic(false));
    println!("r1_ok={} val={}", r1.is_ok(), r1.unwrap_or(0));

    let r2 = catch_unwind(|| may_panic(true));
    println!("r2_err={}", r2.is_err());
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "drop 10:in_catch\nr1_ok=true val=42\ndrop 10:in_catch\nr2_err=true\n",
        )

    def test_rc_and_arc_weak_references(self) -> None:
        src = """
use std::rc::{Rc, Weak};
use std::sync::Arc;

struct Node { id: i32, name: String }
impl Drop for Node {
    fn drop(&mut self) {
        println!("drop node {}:{}", self.id, self.name);
    }
}

fn main() {
    let r = Rc::new(Node { id: 1, name: String::from("alpha") });
    let w1 = Rc::downgrade(&r);
    let w2 = w1.clone();
    println!("rc strong={} weak={}", Rc::strong_count(&r), Rc::weak_count(&r));
    match w1.upgrade() {
        Some(up) => println!("upgraded {} sc={}", up.id, Rc::strong_count(&up)),
        None => println!("none"),
    }
    drop(r);
    println!("after drop strong={} weak={}", w2.strong_count(), w2.weak_count());
    println!("after drop upgrade={}", w2.upgrade().is_some());

    let a = Arc::new(Node { id: 2, name: String::from("beta") });
    let aw = Arc::downgrade(&a);
    println!("arc strong={} weak={}", Arc::strong_count(&a), Arc::weak_count(&a));
    if aw.upgrade().is_some() {
        println!("arc upgraded");
    }
    drop(a);
    println!("arc after drop upgrade={}", aw.upgrade().is_some());
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "rc strong=1 weak=2\n"
            "upgraded 1 sc=2\n"
            "drop node 1:alpha\n"
            "after drop strong=0 weak=0\n"
            "after drop upgrade=false\n"
            "arc strong=1 weak=1\n"
            "arc upgraded\n"
            "drop node 2:beta\n"
            "arc after drop upgrade=false\n",
        )

    def test_send_and_sync_bounds(self) -> None:
        good = """
use std::sync::Arc;
fn req_send<T: Send>(_x: T) {}
fn req_sync<T: Sync>(_x: T) {}
fn main() {
    let a = Arc::new(42);
    req_send(a.clone());
    req_sync(a);
}
"""
        res_good = self.driver.check(good)
        self.assertFalse(res_good.diagnostics.has_errors, res_good.diagnostics.format_all())

        bad_rc = """
use std::rc::Rc;
fn req_send<T: Send>(_x: T) {}
fn main() {
    let r = Rc::new(42);
    req_send(r);
}
"""
        res_bad = self.driver.check(bad_rc)
        self.assertTrue(res_bad.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0277" for d in res_bad.diagnostics.diagnostics))

    def test_generic_drop_and_stress_weak_and_catch_unwind(self) -> None:
        src = """
use std::rc::Rc;
use std::panic::catch_unwind;

struct Wrap<T> { val: T }
impl<T> Drop for Wrap<T> {
    fn drop(&mut self) {}
}

fn do_work_ok() -> i32 {
    let _w = Wrap { val: String::from("ok") };
    1
}

fn do_work_panic() -> i32 {
    let _w = Wrap { val: String::from("fail") };
    panic!("even");
}

fn main() {
    let mut ok_sum = 0;
    let mut err_cnt = 0;
    let mut i = 0;
    while i < 200 {
        let r = if i % 2 == 0 {
            catch_unwind(|| do_work_panic())
        } else {
            catch_unwind(|| do_work_ok())
        };
        if r.is_ok() {
            ok_sum += r.unwrap_or(0);
        } else {
            err_cnt += 1;
        }
        let strong = Rc::new(format!("rc_{}", i));
        let weak = Rc::downgrade(&strong);
        if i % 3 == 0 {
            let _u = weak.upgrade();
        }
        drop(strong);
        let _u2 = weak.upgrade();
        i += 1;
    }
    println!("ok_sum={} err_cnt={}", ok_sum, err_cnt);
}
"""
        ok_sum = 100
        self._assert_both_and_sanitized_c(src, f"ok_sum={ok_sum} err_cnt=100\n")


if __name__ == "__main__":
    unittest.main()
