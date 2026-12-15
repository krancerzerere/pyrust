import subprocess
import tempfile
import unittest
from pathlib import Path

from py_rust.compiler.driver import CompilerDriver
from _native_test_utils import sanitizer_flags


class TestStressV4(unittest.TestCase):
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
            c_file = Path(td) / "stress.c"
            bin_file = Path(td) / "stress"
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

    def test_stress_repeated_alloc_and_drop_loops(self) -> None:
        src = """
use std::rc::Rc;
use std::sync::Arc;
use std::collections::{HashMap, HashSet};

struct Counter { val: i32 }
impl Drop for Counter {
    fn drop(&mut self) {}
}

fn main() {
    let mut total = 0;
    let mut i = 0;
    while i < 1500 {
        let s = format!("item_{}", i);
        let b = Box::new(Counter { val: i });
        let r1 = Rc::new(s);
        let r2 = Rc::clone(&r1);
        let a1 = Arc::new(i);
        let _a2 = a1.clone();
        if r2.len() > 0 {
            total += b.val;
        }
        i += 1;
    }

    let mut v: Vec<String> = Vec::new();
    let mut j = 0;
    while j < 500 {
        v.push(format!("v_{}", j));
        j += 1;
    }
    let vlen1 = v.len();
    v.clear();
    v.push(String::from("after_clear"));

    let mut m: HashMap<String, i32> = HashMap::new();
    let mut hs: HashSet<String> = HashSet::new();
    let mut k = 0;
    while k < 200 {
        m.insert(format!("k_{}", k % 50), k);
        hs.insert(format!("s_{}", k % 40));
        k += 1;
    }
    println!("total={} vlen1={} vlen2={} mlen={} hslen={}", total, vlen1, v.len(), m.len(), hs.len());
}
"""
        expected_total = sum(range(1500))
        self._assert_both_and_sanitized_c(
            src,
            f"total={expected_total} vlen1=500 vlen2=1 mlen=50 hslen=40\n",
        )

    def test_stress_deeply_nested_structs_and_recursion(self) -> None:
        src = """
struct L5 { s: String }
struct L4 { inner: L5, b: Box<String> }
struct L3 { inner: L4 }
struct L2 { inner: L3 }
struct L1 { inner: L2 }

fn recurse_drop(n: i32) -> i32 {
    let _g = format!("depth_{}", n);
    if n <= 0 {
        return 1;
    }
    let sub = L1 {
        inner: L2 {
            inner: L3 {
                inner: L4 {
                    inner: L5 { s: String::from("deep") },
                    b: Box::new(String::from("boxed")),
                }
            }
        }
    };
    let res = n + recurse_drop(n - 1);
    if n % 2 == 0 {
        let _moved = sub.inner.inner.inner.b;
        return res;
    }
    res
}

fn main() {
    println!("rec={}", recurse_drop(40));
}
"""
        expected = 1 + sum(range(1, 41))
        self._assert_both_and_sanitized_c(src, f"rec={expected}\n")

    def test_stress_many_rc_arc_clones_and_early_returns(self) -> None:
        src = """
use std::rc::Rc;
use std::sync::Arc;

fn helper(flag: bool, a: Arc<String>) -> i32 {
    let b = a.clone();
    let c = b.clone();
    if flag {
        return Arc::strong_count(&c) as i32;
    }
    0
}

fn main() {
    let r = Rc::new(String::from("shared_rc"));
    let mut sum = 0;
    let mut i = 0;
    while i < 300 {
        let c1 = Rc::clone(&r);
        let c2 = Rc::clone(&c1);
        sum += Rc::strong_count(&c2) as i32;
        i += 1;
    }
    let a = Arc::new(String::from("shared_arc"));
    let h = helper(true, a.clone());
    println!("sum={} h={} rc_final={} arc_final={}", sum, h, Rc::strong_count(&r), Arc::strong_count(&a));
}
"""
        self._assert_both_and_sanitized_c(src, "sum=900 h=4 rc_final=1 arc_final=1\n")


if __name__ == "__main__":
    unittest.main()
