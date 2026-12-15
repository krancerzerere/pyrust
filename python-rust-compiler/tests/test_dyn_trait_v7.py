import subprocess
import tempfile
import unittest
from pathlib import Path
from py_rust.compiler.driver import CompilerDriver
from _native_test_utils import sanitizer_flags


class TestDynTraitV7(unittest.TestCase):
    """Tests for PyRust 0.7.0 Dynamic Trait Objects & Vtables."""

    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def _assert_both_and_sanitized_c(self, src: str, expected_out: str) -> None:
        res_vm, out_vm, rc_vm = self.driver.run_interp(src)
        self.assertFalse(res_vm.diagnostics.has_errors, f"VM compile error:\n{res_vm.diagnostics.format_all()}")
        self.assertEqual(rc_vm, 0)
        self.assertEqual(out_vm, expected_out)

        comp = self.driver.compile(src)
        self.assertTrue(comp.success, f"C99 compile error:\n{comp.diagnostics.format_all()}")
        self.assertIsNotNone(comp.c_source)
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "out.c"
            bin_path = Path(td) / "out"
            c_path.write_text(comp.c_source)
            gcc = subprocess.run(
                [
                    "gcc",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror=incompatible-pointer-types",
                    *sanitizer_flags(),
                    str(c_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(gcc.returncode, 0, f"GCC failed:\n{gcc.stderr}")
            run = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"Binary failed:\n{run.stderr}")
            self.assertEqual(run.stdout, expected_out)

    def _assert_rejects(self, src: str, expected_code: str) -> None:
        res = self.driver.check(src)
        self.assertTrue(res.diagnostics.has_errors, f"Expected error {expected_code}, but code compiled:\n{src}")
        codes = [d.code for d in res.diagnostics.diagnostics if d.code]
        self.assertIn(expected_code, codes, f"Expected {expected_code}, got {codes}:\n{res.diagnostics.format_all()}")

    def test_ref_mut_ref_and_box_dyn_dispatch(self) -> None:
        src = """
trait Counter {
    fn get(&self) -> i32;
    fn add(&mut self, n: i32);
}

struct A { v: i32 }
struct B { v: i32 }

impl Counter for A {
    fn get(&self) -> i32 { self.v }
    fn add(&mut self, n: i32) { self.v += n; }
}

impl Counter for B {
    fn get(&self) -> i32 { self.v * 10 }
    fn add(&mut self, n: i32) { self.v += n * 2; }
}

fn read_it(c: &dyn Counter) -> i32 {
    c.get()
}

fn bump_it(c: &mut dyn Counter, n: i32) {
    c.add(n);
}

fn make_counter(use_a: bool, init: i32) -> Box<dyn Counter> {
    if use_a {
        Box::new(A { v: init })
    } else {
        Box::new(B { v: init })
    }
}

fn main() {
    let mut a = A { v: 5 };
    let mut b = B { v: 2 };
    bump_it(&mut a, 3);
    bump_it(&mut b, 3);
    println!("refs {} {}", read_it(&a), read_it(&b));

    let mut b1 = make_counter(true, 10);
    let mut b2 = make_counter(false, 4);
    b1.add(5);
    b2.add(1);
    println!("boxes {} {}", b1.get(), b2.get());
}
"""
        self._assert_both_and_sanitized_c(src, "refs 8 80\nboxes 15 60\n")

    def test_vec_box_dyn_and_drop_order(self) -> None:
        src = """
trait Speak {
    fn speak(&self) -> i32;
}

struct Dog { id: i32 }
struct Cat { id: i32 }

impl Speak for Dog {
    fn speak(&self) -> i32 { self.id * 2 }
}

impl Speak for Cat {
    fn speak(&self) -> i32 { self.id + 100 }
}

impl Drop for Dog {
    fn drop(&mut self) { println!("drop Dog {}", self.id); }
}

impl Drop for Cat {
    fn drop(&mut self) { println!("drop Cat {}", self.id); }
}

fn main() {
    let mut v: Vec<Box<dyn Speak>> = Vec::new();
    v.push(Box::new(Dog { id: 1 }));
    v.push(Box::new(Cat { id: 2 }));
    v.push(Box::new(Dog { id: 3 }));
    println!("{} {} {}", v[0].speak(), v[1].speak(), v[2].speak());
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "2 102 6\ndrop Dog 1\ndrop Cat 2\ndrop Dog 3\n",
        )

    def test_rc_arc_weak_dyn_and_drop(self) -> None:
        src = """
use std::rc::Rc;
use std::sync::Arc;

trait Tag {
    fn tag(&self) -> i32;
}

struct Item { id: i32 }

impl Tag for Item {
    fn tag(&self) -> i32 { self.id }
}

impl Drop for Item {
    fn drop(&mut self) { println!("drop Item {}", self.id); }
}

fn main() {
    let r1: Rc<dyn Tag> = Rc::new(Item { id: 7 });
    let r2 = r1.clone();
    let w = Rc::downgrade(&r1);
    println!("rc {} {} {}", r1.tag(), Rc::strong_count(&r1), Rc::weak_count(&r1));
    match w.upgrade() {
        Some(u) => println!("up {}", u.tag()),
        None => println!("none"),
    }
    drop(r2);
    drop(r1);
    match w.upgrade() {
        Some(_) => println!("still"),
        None => println!("gone"),
    }

    let a1: Arc<dyn Tag + Send + Sync> = Arc::new(Item { id: 9 });
    let a2 = a1.clone();
    println!("arc {} {}", a1.tag(), a2.tag());
}
"""
        self._assert_both_and_sanitized_c(
            src,
            "rc 7 2 1\nup 7\ndrop Item 7\ngone\narc 9 9\ndrop Item 9\n",
        )

    def test_supertraits_default_methods_sized_exclusion_and_assoc_types(self) -> None:
        src = """
trait Base {
    fn base_val(&self) -> i32;
}

trait Worker: Base {
    fn work(&mut self, d: i32) -> i32;
    fn twice(&self) -> i32 {
        self.base_val() * 2
    }
    fn only_sized(&self) -> i32 where Self: Sized {
        12345
    }
}

trait Container {
    type Item;
    fn get(&self) -> Self::Item;
}

struct Bot { id: i32, acc: i32 }

impl Base for Bot {
    fn base_val(&self) -> i32 { self.id }
}

impl Worker for Bot {
    fn work(&mut self, d: i32) -> i32 {
        self.acc += d;
        self.acc
    }
}

impl Container for Bot {
    type Item = i32;
    fn get(&self) -> i32 { self.id + self.acc }
}

fn read_c(c: &dyn Container<Item = i32>) -> i32 {
    c.get()
}

fn main() {
    let mut b = Bot { id: 10, acc: 2 };
    {
        let w: &mut dyn Worker = &mut b;
        println!("w={} twice={}", w.work(4), w.twice());
    }
    println!("c={}", read_c(&b));
}
"""
        self._assert_both_and_sanitized_c(src, "w=6 twice=20\nc=16\n")

    def test_lifetime_bound_on_dyn_trait(self) -> None:
        src = """
trait Show {
    fn show(&self) -> i32;
}

struct Num { x: i32 }

impl Show for Num {
    fn show(&self) -> i32 { self.x }
}

fn take_lt<'a>(s: &'a dyn Show) -> i32 {
    s.show()
}

fn main() {
    let n = Num { x: 42 };
    let b: Box<dyn Show + 'static> = Box::new(Num { x: 99 });
    println!("{} {}", take_lt(&n), b.show());
}
"""
        self._assert_both_and_sanitized_c(src, "42 99\n")

    def test_panic_unwind_drops_box_dyn(self) -> None:
        src = """
use std::panic::catch_unwind;

trait Res {
    fn id(&self) -> i32;
}

struct Guard { id: i32 }

impl Res for Guard {
    fn id(&self) -> i32 { self.id }
}

impl Drop for Guard {
    fn drop(&mut self) { println!("drop Guard {}", self.id); }
}

fn main() {
    let r = catch_unwind(|| {
        let g: Box<dyn Res> = Box::new(Guard { id: 55 });
        println!("id={}", g.id());
        panic!("boom");
    });
    if r.is_err() {
        println!("caught");
    }
}
"""
        self._assert_both_and_sanitized_c(src, "id=55\ndrop Guard 55\ncaught\n")

    def test_dyn_incompatibility_e0038_generic_method(self) -> None:
        src = """
trait Bad {
    fn foo<T>(&self, x: T);
}
fn f(_: &dyn Bad) {}
fn main() {}
"""
        self._assert_rejects(src, "E0038")

    def test_dyn_incompatibility_e0038_returns_self(self) -> None:
        src = """
trait Bad {
    fn make(&self) -> Self;
}
fn f(_: &dyn Bad) {}
fn main() {}
"""
        self._assert_rejects(src, "E0038")

    def test_dyn_incompatibility_e0038_takes_self_arg(self) -> None:
        src = """
trait Bad {
    fn eq_other(&self, other: Self) -> bool;
}
fn f(_: &dyn Bad) {}
fn main() {}
"""
        self._assert_rejects(src, "E0038")

    def test_dyn_incompatibility_e0038_assoc_const(self) -> None:
        src = """
trait Bad {
    const N: i32;
    fn get(&self) -> i32;
}
fn f(_: &dyn Bad) {}
fn main() {}
"""
        self._assert_rejects(src, "E0038")

    def test_dyn_incompatibility_e0038_sized_supertrait(self) -> None:
        src = """
trait Bad: Sized {
    fn get(&self) -> i32;
}
fn f(_: &dyn Bad) {}
fn main() {}
"""
        self._assert_rejects(src, "E0038")

    def test_dyn_incompatibility_e0038_gat(self) -> None:
        src = """
trait Bad {
    type Item<T>;
    fn get(&self) -> i32;
}
fn f(_: &dyn Bad) {}
fn main() {}
"""
        self._assert_rejects(src, "E0038")

    def test_missing_assoc_type_e0191(self) -> None:
        src = """
trait IterLike {
    type Item;
    fn next_val(&self) -> i32;
}
fn f(_: &dyn IterLike) {}
fn main() {}
"""
        self._assert_rejects(src, "E0191")

    def test_send_sync_bound_e0277_for_rc(self) -> None:
        src = """
use std::rc::Rc;
trait T { fn f(&self) -> i32; }
struct S { r: Rc<i32> }
impl T for S { fn f(&self) -> i32 { 1 } }
fn main() {
    let s = S { r: Rc::new(1) };
    let _b: Box<dyn T + Send> = Box::new(s);
}
"""
        self._assert_rejects(src, "E0277")

    def test_mut_method_on_shared_dyn_e0596(self) -> None:
        src = """
trait Mut { fn inc(&mut self); }
struct C { v: i32 }
impl Mut for C { fn inc(&mut self) { self.v += 1; } }
fn f(x: &dyn Mut) {
    x.inc();
}
fn main() {}
"""
        self._assert_rejects(src, "E0596")

    def test_mut_method_on_immut_box_dyn_e0596(self) -> None:
        src = """
trait Mut { fn inc(&mut self); }
struct C { v: i32 }
impl Mut for C { fn inc(&mut self) { self.v += 1; } }
fn main() {
    let b: Box<dyn Mut> = Box::new(C { v: 0 });
    b.inc();
}
"""
        self._assert_rejects(src, "E0596")


if __name__ == "__main__":
    unittest.main()
