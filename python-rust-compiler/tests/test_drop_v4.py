import subprocess
import tempfile
import unittest
from pathlib import Path

from py_rust.compiler.driver import CompilerDriver
from _native_test_utils import sanitizer_flags


class TestDropV4(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def _assert_both_and_sanitized_c(self, src: str, expected_out: str) -> None:
        res_vm, out_vm, rc_vm = self.driver.run_interp(src)
        self.assertFalse(res_vm.diagnostics.has_errors, res_vm.diagnostics.format_all())
        self.assertEqual(rc_vm, 0)
        self.assertEqual(out_vm, expected_out)

        res_c, out_c, rc_c = self.driver.run_native(src)
        self.assertFalse(res_c.diagnostics.has_errors, res_c.diagnostics.format_all())
        self.assertEqual(rc_c, 0)
        self.assertEqual(out_c, expected_out)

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
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout, expected_out)

    def test_lifo_drop_order_and_nested_scopes(self) -> None:
        src = """
struct Tracer { id: i32 }
impl Drop for Tracer {
    fn drop(&mut self) {
        println!("drop {}", self.id);
    }
}
fn main() {
    let _a = Tracer { id: 1 };
    {
        let _b = Tracer { id: 2 };
        let _c = Tracer { id: 3 };
        println!("inner");
    }
    let _d = Tracer { id: 4 };
    println!("outer");
}
"""
        self._assert_both_and_sanitized_c(src, "inner\ndrop 3\ndrop 2\nouter\ndrop 4\ndrop 1\n")

    def test_struct_and_enum_field_destruction_order(self) -> None:
        src = """
struct Item { id: i32 }
impl Drop for Item {
    fn drop(&mut self) {
        println!("item {}", self.id);
    }
}
struct Container {
    first: Item,
    second: Item,
}
impl Drop for Container {
    fn drop(&mut self) {
        println!("container");
    }
}
enum Holder {
    Empty,
    Pair(Item, Item),
}
impl Drop for Holder {
    fn drop(&mut self) {
        println!("holder");
    }
}
fn main() {
    let _c = Container { first: Item { id: 1 }, second: Item { id: 2 } };
    let _h = Holder::Pair(Item { id: 3 }, Item { id: 4 });
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "holder\nitem 3\nitem 4\ncontainer\nitem 1\nitem 2\n",
        )

    def test_explicit_drop_move_and_reassignment(self) -> None:
        src = """
struct Res { id: i32, label: String }
impl Drop for Res {
    fn drop(&mut self) {
        println!("drop {}:{}", self.id, self.label);
    }
}
fn take_ownership(r: Res) {
    println!("took {}", r.id);
}
fn main() {
    let a = Res { id: 1, label: String::from("a") };
    drop(a);
    println!("after drop a");
    let mut b = Res { id: 2, label: String::from("b1") };
    b = Res { id: 3, label: String::from("b2") };
    let c = b;
    take_ownership(c);
    println!("done");
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "drop 1:a\nafter drop a\ndrop 2:b1\ntook 3\ndrop 3:b2\ndone\n",
        )

    def test_partial_init_and_partial_move(self) -> None:
        src = """
struct Part { id: i32, name: String }
impl Drop for Part {
    fn drop(&mut self) {
        println!("part {}:{}", self.id, self.name);
    }
}
struct Pair {
    left: Part,
    right: Part,
}
fn main() {
    let x: Part;
    if true {
        x = Part { id: 10, name: String::from("init") };
        println!("initialized");
    } else {
        println!("uninit");
    }
    let p = Pair {
        left: Part { id: 1, name: String::from("L") },
        right: Part { id: 2, name: String::from("R") },
    };
    let moved_left = p.left;
    println!("moved {}", moved_left.id);
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "initialized\nmoved 1\npart 1:L\npart 2:R\npart 10:init\n",
        )

    def test_control_flow_early_return_break_continue_and_try(self) -> None:
        src = """
struct Guard { id: i32 }
impl Drop for Guard {
    fn drop(&mut self) {
        println!("guard {}", self.id);
    }
}
fn early_ret(flag: bool) -> i32 {
    let _g1 = Guard { id: 1 };
    {
        let _g2 = Guard { id: 2 };
        if flag {
            return 42;
        }
    }
    0
}
fn try_fn(ok: bool) -> Result<i32, String> {
    let _g = Guard { id: 9 };
    let val: Result<i32, String> = if ok { Ok(7) } else { Err(String::from("bad")) };
    let x = val?;
    Ok(x + 1)
}
fn main() {
    println!("ret={}", early_ret(true));
    let mut i = 0;
    while i < 3 {
        let _loop_g = Guard { id: 100 + i };
        i += 1;
        if i == 2 {
            continue;
        }
        if i == 3 {
            break;
        }
        println!("iter {}", i);
    }
    match try_fn(false) {
        Ok(v) => println!("ok {}", v),
        Err(e) => println!("err {}", e),
    }
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "guard 2\nguard 1\nret=42\niter 1\nguard 100\nguard 101\nguard 102\nguard 9\nerr bad\n",
        )

    def test_rc_and_arc_drop_when_refcount_reaches_zero(self) -> None:
        src = """
use std::rc::Rc;
use std::sync::Arc;

struct Payload { id: i32, text: String }
impl Drop for Payload {
    fn drop(&mut self) {
        println!("payload {}:{}", self.id, self.text);
    }
}
fn main() {
    let r1 = Rc::new(Payload { id: 1, text: String::from("rc") });
    {
        let r2 = Rc::clone(&r1);
        println!("rc count={}", Rc::strong_count(&r2));
    }
    println!("after inner rc count={}", Rc::strong_count(&r1));

    let a1 = Arc::new(Payload { id: 2, text: String::from("arc") });
    {
        let a2 = a1.clone();
        println!("arc count={}", Arc::strong_count(&a2));
    }
    println!("after inner arc count={}", Arc::strong_count(&a1));
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "rc count=2\nafter inner rc count=1\narc count=2\nafter inner arc count=1\npayload 2:arc\npayload 1:rc\n",
        )

    def test_borrow_checker_e0509_and_dropck(self) -> None:
        # E0509: cannot move out of a type that implements Drop
        bad_e0509 = """
struct Wrapper { s: String }
impl Drop for Wrapper {
    fn drop(&mut self) {}
}
fn main() {
    let w = Wrapper { s: String::from("hi") };
    let _s = w.s;
}
"""
        res1 = self.driver.check(bad_e0509)
        self.assertTrue(res1.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0509" for d in res1.diagnostics.diagnostics))

        # Dropck: Drop type keeps borrow alive until scope exit
        bad_dropck = """
struct Holder<'a> { r: &'a i32 }
impl<'a> Drop for Holder<'a> {
    fn drop(&mut self) {}
}
fn main() {
    let mut x = 10;
    let h = Holder { r: &x };
    x = 20;
    let _ = h.r;
}
"""
        res2 = self.driver.check(bad_dropck)
        self.assertTrue(res2.diagnostics.has_errors)


if __name__ == "__main__":
    unittest.main()
