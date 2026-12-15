import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from py_rust.compiler.driver import CompilerDriver
from _native_test_utils import sanitizer_flags


class TestStdlibV3(unittest.TestCase):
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

        # Also compile and run with -Wall -Wextra -fsanitize=address,undefined
        with tempfile.TemporaryDirectory() as td:
            c_file = Path(td) / "prog.c"
            bin_file = Path(td) / "prog"
            c_file.write_text(res_c.c_source)
            g = subprocess.run(
                ["gcc", "-std=c99", "-Wall", "-Wextra", *sanitizer_flags(), str(c_file), "-lm", "-o", str(bin_file)],
                capture_output=True, text=True,
            )
            self.assertEqual(g.returncode, 0, g.stderr)
            self.assertEqual(g.stderr.strip(), "", f"Unexpected C warnings: {g.stderr}")
            r = subprocess.run([str(bin_file)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout, expected_out)

    def test_rc_and_arc_reference_counting(self) -> None:
        src = """
use std::rc::Rc;
use std::sync::Arc;

struct Node { val: i32 }

fn main() {
    let r1 = Rc::new(Node { val: 42 });
    let r2 = Rc::clone(&r1);
    let r3 = r1.clone();
    let a1 = Arc::new(99);
    let a2 = Arc::clone(&a1);
    println!("rc={} val={} arc={} aval={}", Rc::strong_count(&r1), r2.val, Arc::strong_count(&a1), *a2);
}
"""
        self._assert_both_and_sanitized_c(src, "rc=3 val=42 arc=2 aval=99\n")

    def test_rc_immutability_and_move_rejection(self) -> None:
        bad_mut = """
use std::rc::Rc;
fn main() {
    let r = Rc::new(10);
    *r = 20;
}
"""
        res = self.driver.check(bad_mut)
        self.assertTrue(res.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0594" for d in res.diagnostics.diagnostics))

        bad_move = """
use std::rc::Rc;
fn main() {
    let r = Rc::new(String::from("hi"));
    let _s = *r;
}
"""
        res2 = self.driver.check(bad_move)
        self.assertTrue(res2.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0507" for d in res2.diagnostics.diagnostics))

    def test_box_struct_autoderef(self) -> None:
        src = """
struct Pair { x: i32, y: i32 }
impl Pair {
    fn sum(&self) -> i32 { self.x + self.y }
}
fn main() {
    let b = Box::new(Pair { x: 15, y: 27 });
    println!("x={} sum={}", b.x, b.sum());
}
"""
        self._assert_both_and_sanitized_c(src, "x=15 sum=42\n")

    def test_string_keyed_hashmap_and_hashset(self) -> None:
        src = """
use std::collections::{HashMap, HashSet};
fn main() {
    let mut m: HashMap<String, i32> = HashMap::new();
    m.insert(String::from("alpha"), 10);
    m.insert(String::from("beta"), 20);
    let has_a = m.contains_key("alpha");
    let v = m.get("beta").unwrap_or(0);
    let mut s: HashSet<String> = HashSet::new();
    s.insert(String::from("one"));
    s.insert(String::from("one"));
    println!("has_a={} v={} slen={}", has_a, v, s.len());
}
"""
        self._assert_both_and_sanitized_c(src, "has_a=true v=20 slen=1\n")


if __name__ == "__main__":
    unittest.main()
