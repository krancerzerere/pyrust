import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from py_rust.compiler.driver import CompilerDriver

RUSTC_BIN = shutil.which("rustc")


@unittest.skipIf(RUSTC_BIN is None, "rustc is not installed in this environment")
class TestRustcDifferential(unittest.TestCase):
    """3-way differential testing: PyRust IR VM vs PyRust C99 vs actual rustc."""

    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def _run_rustc(self, src: str) -> tuple[bool, str, int, str]:
        with tempfile.TemporaryDirectory() as td:
            rs_file = Path(td) / "main.rs"
            bin_file = Path(td) / "main"
            rs_file.write_text(src)
            comp = subprocess.run([RUSTC_BIN, "--edition", "2021", str(rs_file), "-o", str(bin_file)], capture_output=True, text=True)
            if comp.returncode != 0:
                return False, "", comp.returncode, comp.stderr
            run = subprocess.run([str(bin_file)], capture_output=True, text=True)
            return True, run.stdout, run.returncode, ""

    def _assert_3way_valid(
        self,
        src: str,
        unordered_lines: bool = False,
        expected_output: str | None = None,
    ) -> None:
        # 1. PyRust IR VM
        res_vm, out_vm, rc_vm = self.driver.run_interp(src)
        self.assertFalse(res_vm.diagnostics.has_errors, f"PyRust VM compile error: {res_vm.diagnostics.format_all()}")
        # 2. PyRust C99
        res_c, out_c, rc_c = self.driver.run_native(src)
        self.assertFalse(res_c.diagnostics.has_errors, f"PyRust C99 compile error: {res_c.diagnostics.format_all()}")
        # 3. Actual rustc
        ok_rs, out_rs, rc_rs, err_rs = self._run_rustc(src)
        self.assertTrue(ok_rs, f"rustc failed to compile valid program:\n{err_rs}")

        self.assertEqual(rc_vm, rc_rs)
        self.assertEqual(rc_c, rc_rs)
        if unordered_lines:
            self.assertEqual(sorted(out_vm.splitlines()), sorted(out_rs.splitlines()))
            self.assertEqual(sorted(out_c.splitlines()), sorted(out_rs.splitlines()))
        else:
            self.assertEqual(out_vm, out_rs)
            self.assertEqual(out_c, out_rs)
        if expected_output is not None:
            self.assertEqual(out_vm, expected_output)

    def _assert_both_reject(self, src: str, expected_code_prefix: str = "E") -> None:
        res = self.driver.check(src)
        self.assertTrue(res.diagnostics.has_errors, f"PyRust unexpectedly accepted invalid code:\n{src}")
        self.assertTrue(any(d.code and d.code.startswith(expected_code_prefix) for d in res.diagnostics.diagnostics))
        ok_rs, _, _, _ = self._run_rustc(src)
        self.assertFalse(ok_rs, f"rustc unexpectedly accepted code that PyRust rejected:\n{src}")

    def test_valid_control_flow_and_recursion(self) -> None:
        src = """
fn fib(n: i32) -> i32 {
    if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}
fn main() {
    let mut sum = 0;
    for i in 0..8 {
        sum += fib(i);
    }
    println!("sum={}", sum);
}
"""
        self._assert_3way_valid(src)

    def test_valid_structs_enums_and_match(self) -> None:
        src = """
enum Shape {
    Circle(i32),
    Rect(i32, i32),
}
impl Shape {
    fn area_approx(&self) -> i32 {
        match self {
            Shape::Circle(r) => 3 * r * r,
            Shape::Rect(w, h) => w * h,
        }
    }
}
fn main() {
    let c = Shape::Circle(5);
    let r = Shape::Rect(4, 6);
    println!("c={} r={}", c.area_approx(), r.area_approx());
}
"""
        self._assert_3way_valid(src)

    def test_valid_vec_option_result_try(self) -> None:
        src = """
fn safe_div(a: i32, b: i32) -> Result<i32, i32> {
    if b == 0 { Err(-1) } else { Ok(a / b) }
}
fn calc(a: i32, b: i32) -> Result<i32, i32> {
    let q = safe_div(a, b)?;
    Ok(q + 10)
}
fn main() {
    let mut v = Vec::new();
    v.push(10);
    v.push(20);
    let x = calc(40, 4).unwrap_or(0);
    let y = calc(40, 0).unwrap_or(-99);
    println!("len={} x={} y={}", v.len(), x, y);
}
"""
        self._assert_3way_valid(src)

    def test_valid_rc_arc_and_box(self) -> None:
        src = """
use std::rc::Rc;
use std::sync::Arc;
fn main() {
    let b = Box::new(12);
    let r1 = Rc::new(34);
    let r2 = Rc::clone(&r1);
    let a1 = Arc::new(56);
    let a2 = Arc::clone(&a1);
    println!("b={} rc={} rval={} arc={} aval={}", *b, Rc::strong_count(&r1), *r2, Arc::strong_count(&a1), *a2);
}
"""
        self._assert_3way_valid(src)

    def test_valid_traits_supertraits_and_default_methods(self) -> None:
        src = """
trait Base {
    fn id(&self) -> i32;
}
trait Extra: Base {
    fn double_id(&self) -> i32 {
        self.id() * 2
    }
}
struct Item { v: i32 }
impl Base for Item {
    fn id(&self) -> i32 { self.v }
}
impl Extra for Item {}
fn main() {
    let it = Item { v: 21 };
    println!("{} {}", it.id(), it.double_id());
}
"""
        self._assert_3way_valid(src)

    def test_valid_hashmap_membership_order_independent(self) -> None:
        src = """
use std::collections::HashMap;
fn main() {
    let mut m = HashMap::new();
    m.insert(1, 100);
    m.insert(2, 200);
    println!("has1={} has3={} len={}", m.contains_key(&1), m.contains_key(&3), m.len());
}
"""
        # Note: PyRust takes key by value or ref; let's check both valid Rust with &1 or 1
        # Wait: in PyRust, contains_key(1) vs rustc contains_key(&1): let's check how PyRust handles &1!
        self._assert_3way_valid(src)

    def test_valid_drop_order_and_control_flow(self) -> None:
        src = """
struct Item { id: i32 }
impl Drop for Item {
    fn drop(&mut self) {
        println!("item {}", self.id);
    }
}
struct BoxPair { a: Item, b: Item }
impl Drop for BoxPair {
    fn drop(&mut self) {
        println!("pair");
    }
}
fn helper(flag: bool) -> i32 {
    let _g1 = Item { id: 10 };
    if flag {
        let _g2 = Item { id: 20 };
        return 7;
    }
    0
}
fn main() {
    let p = BoxPair { a: Item { id: 1 }, b: Item { id: 2 } };
    drop(p);
    println!("r={}", helper(true));
    let mut i = 0;
    while i < 2 {
        let _w = Item { id: 100 + i };
        i += 1;
        if i == 1 { continue; }
        break;
    }
}
"""
        self._assert_3way_valid(src)

    def test_valid_weak_references_and_catch_unwind(self) -> None:
        src = """
use std::rc::Rc;
use std::sync::Arc;
use std::panic::catch_unwind;

struct Tag { id: i32 }
impl Drop for Tag {
    fn drop(&mut self) {
        println!("tag {}", self.id);
    }
}

fn may_fail() -> i32 {
    let _t = Tag { id: 99 };
    panic!("oops");
}

fn main() {
    let r = Rc::new(Tag { id: 1 });
    let w = Rc::downgrade(&r);
    println!("sc={} wc={} up={}", Rc::strong_count(&r), Rc::weak_count(&r), w.upgrade().is_some());
    drop(r);
    println!("after sc={} wc={} up={}", w.strong_count(), w.weak_count(), w.upgrade().is_some());

    let a = Arc::new(Tag { id: 2 });
    let aw = Arc::downgrade(&a);
    println!("arc_up={}", aw.upgrade().is_some());
    drop(a);
    println!("arc_after={}", aw.upgrade().is_some());

    let res = catch_unwind(|| may_fail());
    println!("caught={}", res.is_err());
}
"""
        self._assert_3way_valid(src)

    def test_valid_closures_fn_traits_and_unwind_safe(self) -> None:
        src = """
use std::panic::{catch_unwind, AssertUnwindSafe};

struct Tag {
    id: i32,
}

impl Drop for Tag {
    fn drop(&mut self) {
        println!("drop {}", self.id);
    }
}

fn make_adder(base: i32) -> impl Fn(i32) -> i32 {
    move |x: i32| base + x
}

fn apply<F: Fn(i32) -> i32>(f: F, x: i32) -> i32 {
    f(x)
}

fn run_mut<F: FnMut()>(mut f: F) {
    f();
    f();
}

fn run_once<F: FnOnce() -> i32>(f: F) -> i32 {
    f()
}

fn main() {
    let add10 = make_adder(10);
    println!("add={}", apply(add10, 5));

    let mut acc = 1;
    run_mut(|| {
        acc += 3;
    });
    println!("acc={}", acc);

    let t = Tag { id: 7 };
    let got = run_once(move || { let _x = t; _x.id + 1 });
    println!("once={}", got);

    let mut v = Vec::new();
    v.push(1);
    v.push(2);
    v.push(3);
    let factor = 4;
    let sum = v.into_iter().map(|x: i32| x * factor).fold(0, |a: i32, b: i32| a + b);
    println!("sum={}", sum);

    let mut c = 0;
    let r = catch_unwind(AssertUnwindSafe(|| {
        c += 10;
        c
    }));
    println!("cw={} c={}", r.unwrap(), c);
}
"""
        self._assert_3way_valid(src)


    def test_valid_dyn_trait_objects_and_vtables(self) -> None:
        src = """
use std::rc::Rc;
use std::sync::Arc;

trait Base {
    fn id(&self) -> i32;
}

trait Worker: Base {
    fn work(&mut self, d: i32) -> i32;
    fn twice(&self) -> i32 {
        self.id() * 2
    }
    fn sized_only(&self) -> i32 where Self: Sized {
        99
    }
}

trait Container {
    type Item;
    fn get(&self) -> Self::Item;
}

struct Dog { id: i32, acc: i32 }
struct Cat { id: i32, acc: i32 }

impl Base for Dog {
    fn id(&self) -> i32 { self.id }
}
impl Worker for Dog {
    fn work(&mut self, d: i32) -> i32 { self.acc += d; self.acc }
}
impl Container for Dog {
    type Item = i32;
    fn get(&self) -> i32 { self.id + self.acc }
}
impl Drop for Dog {
    fn drop(&mut self) { println!("drop Dog {}", self.id); }
}

impl Base for Cat {
    fn id(&self) -> i32 { self.id + 100 }
}
impl Worker for Cat {
    fn work(&mut self, d: i32) -> i32 { self.acc += d * 2; self.acc }
}
impl Drop for Cat {
    fn drop(&mut self) { println!("drop Cat {}", self.id); }
}

fn read_c(c: &dyn Container<Item = i32>) -> i32 {
    c.get()
}

fn main() {
    let mut d = Dog { id: 5, acc: 1 };
    {
        let w: &mut dyn Worker = &mut d;
        println!("w={} twice={}", w.work(4), w.twice());
    }
    println!("c={}", read_c(&d));

    let mut v: Vec<Box<dyn Base>> = Vec::new();
    v.push(Box::new(Dog { id: 1, acc: 0 }));
    v.push(Box::new(Cat { id: 2, acc: 0 }));
    println!("v={} {}", v[0].id(), v[1].id());

    let r1: Rc<dyn Base> = Rc::new(Dog { id: 7, acc: 0 });
    let r2 = r1.clone();
    println!("rc={} {}", r1.id(), r2.id());

    let a1: Arc<dyn Base + Send + Sync> = Arc::new(Cat { id: 8, acc: 0 });
    println!("arc={}", a1.id());
}
"""
        self._assert_3way_valid(src)

    def test_valid_partial_move_and_mutable_reborrow_nll(self) -> None:
        src = """
struct Record { name: String, age: i32 }

fn main() {
    let record = Record { name: String::from("Ada"), age: 37 };
    let name = record.name;
    println!("{} {}", name, record.age);

    let mut value = 1;
    let reference = &mut value;
    let reborrow = &mut *reference;
    *reborrow = 2;
    *reference += 1;
    println!("{}", value);
}
"""
        self._assert_3way_valid(src, expected_output="Ada 37\n3\n")

    def test_invalid_partial_move_reads_rejected_by_both(self) -> None:
        cases = [
            "struct Record { name: String, age: i32 } fn main() { let record = Record { name: String::from(\"Ada\"), age: 37 }; let _name = record.name; println!(\"{}\", record.name); }",
            "struct Record { name: String, age: i32 } fn main() { let record = Record { name: String::from(\"Ada\"), age: 37 }; let _name = record.name; let _whole = record; }",
        ]
        for src in cases:
            with self.subTest(src=src):
                self._assert_both_reject(src, "E0382")

    def test_valid_drop_order_on_early_exits(self) -> None:
        src = """
struct Guard { id: i32 }
impl Drop for Guard {
    fn drop(&mut self) { println!("drop {}", self.id); }
}

fn return_early() {
    let _outer = Guard { id: 1 };
    let _inner = Guard { id: 2 };
    return;
}

fn try_exit() -> Result<i32, i32> {
    let _outer = Guard { id: 3 };
    let _inner = Guard { id: 4 };
    let value: Result<i32, i32> = Err(5);
    let result = value?;
    Ok(result)
}

fn main() {
    return_early();
    match try_exit() {
        Ok(_) => println!("unexpected success"),
        Err(value) => println!("err {}", value),
    }

    loop {
        let _loop_guard = Guard { id: 6 };
        break;
    }

    let caught = std::panic::catch_unwind(|| {
        let _outer = Guard { id: 7 };
        let _inner = Guard { id: 8 };
        panic!("expected");
    });
    println!("caught={}", caught.is_err());
}
"""
        self._assert_3way_valid(
            src,
            expected_output=(
                "drop 2\ndrop 1\ndrop 4\ndrop 3\nerr 5\n"
                "drop 6\ndrop 8\ndrop 7\ncaught=true\n"
            ),
        )

    def test_valid_async_reference_survives_await(self) -> None:
        src = """
async fn yield_now() {}

async fn read_after_yield(value: &i32) -> i32 {
    yield_now().await;
    *value
}

fn main() {
    let value = 42;
    let future = read_after_yield(&value);
    drop(future);
    println!("future created");
}
"""
        self._assert_3way_valid(src, expected_output="future created\n")

    def test_optimizer_levels_match_rustc_for_control_flow(self) -> None:
        src = """
fn main() {
    let mut total = 0;
    let mut i = 0;
    loop {
        i += 1;
        if i % 3 == 0 { continue; }
        total += i * 2;
        if total > 80 { break; }
    }
    let result = if total > 0 { total + 1 } else { 0 };
    println!("{} {}", i, result);
}
"""
        ok_rs, out_rs, rc_rs, err_rs = self._run_rustc(src)
        self.assertTrue(ok_rs, f"rustc failed to compile valid program:\n{err_rs}")

        for level in (0, 2):
            with self.subTest(opt_level=level):
                driver = CompilerDriver(opt_level=level)
                res_vm, out_vm, rc_vm = driver.run_interp(src)
                res_c, out_c, rc_c = driver.run_native(src)
                self.assertFalse(res_vm.diagnostics.has_errors, res_vm.diagnostics.format_all())
                self.assertFalse(res_c.diagnostics.has_errors, res_c.diagnostics.format_all())
                self.assertEqual((out_vm, rc_vm), (out_rs, rc_rs))
                self.assertEqual((out_c, rc_c), (out_rs, rc_rs))

    def test_invalid_programs_rejected_by_both(self) -> None:
        cases = [
            # Type mismatch
            ("fn main() { let x: i32 = true; }", "E0308"),
            # Use after move
            ("fn take(s: String) {} fn main() { let s = String::from(\"a\"); take(s); take(s); }", "E0382"),
            # Double mutable borrow
            ("fn main() { let mut x = 1; let r1 = &mut x; let r2 = &mut x; *r1 = 2; *r2 = 3; }", "E0499"),
            # Mut + immut borrow
            ("fn main() { let mut x = 1; let r1 = &x; let r2 = &mut x; *r2 = 2; let y = *r1; println!(\"{}\", y); }", "E0502"),
            # Dangling ref return
            ("fn bad<'a>() -> &'a i32 { let x = 5; &x } fn main() {}", "E0515"),
            # Move out of ref
            ("fn main() { let s = String::from(\"a\"); let r = &s; let _x = *r; }", "E0507"),
            # Missing trait method
            ("trait T { fn f(&self) -> i32; } struct S; impl T for S {} fn main() {}", "E0046"),
            # Unsatisfied trait bound
            ("trait T { fn f(&self); } fn g<X: T>(x: X) {} struct S; fn main() { g(S); }", "E0277"),
            # Conflicting trait impl
            ("trait T { fn f(&self); } struct S; impl T for S { fn f(&self) {} } impl T for S { fn f(&self) {} } fn main() {}", "E0119"),
            # Non-exhaustive match
            ("enum E { A, B } fn main() { let e = E::A; match e { E::A => {} } }", "E0004"),
            # Move out of Drop type
            ("struct W { s: String } impl Drop for W { fn drop(&mut self) {} } fn main() { let w = W { s: String::from(\"a\") }; let _s = w.s; }", "E0509"),
            # Rc is not Send
            ("use std::rc::Rc; fn req<T: Send>(_x: T) {} fn main() { let r = Rc::new(1); req(r); }", "E0277"),
            # FnOnce called twice
            ("struct S { v: String } fn take(s: S) {} fn main() { let s = S { v: String::from(\"a\") }; let f = move || take(s); f(); f(); }", "E0382"),
            # FnMut called without mut binding
            ("fn main() { let mut x = 0; let f = || { x += 1; }; f(); }", "E0596"),
            # Returning non-move closure borrowing local
            ("fn bad() -> impl Fn() -> i32 { let x = 5; || x } fn main() {}", "E0373"),
            # Mutable ref capture in catch_unwind without AssertUnwindSafe
            ("use std::panic::catch_unwind; fn main() { let mut x = 0; let _ = catch_unwind(|| { x += 1; }); }", "E0277"),
            # Dyn incompatibility: generic method
            ("trait Bad { fn f<T>(&self, x: T); } fn g(_: &dyn Bad) {} fn main() {}", "E0038"),
            # Dyn incompatibility: returns Self
            ("trait Bad { fn make(&self) -> Self; } fn g(_: &dyn Bad) {} fn main() {}", "E0038"),
            # Missing associated type binding on dyn Trait
            ("trait T { type Item; fn f(&self) -> i32; } fn g(_: &dyn T) {} fn main() {}", "E0191"),
            # Non-Send Rc in dyn Trait + Send
            ("use std::rc::Rc; trait T { fn f(&self); } struct S { r: Rc<i32> } impl T for S { fn f(&self) {} } fn main() { let s = S { r: Rc::new(1) }; let _b: Box<dyn T + Send> = Box::new(s); }", "E0277"),
            # Mutating method on &dyn Trait
            ("trait T { fn inc(&mut self); } fn g(x: &dyn T) { x.inc(); } fn main() {}", "E0596"),
        ]
        for src, code in cases:
            with self.subTest(code=code):
                self._assert_both_reject(src, code)



    def test_v10_differential_features_against_rustc(self) -> None:
        cases = [
            # if let & while let
            """
            fn main() {
                let x = Some(10);
                if let Some(v) = x { println!("iflet={}", v); }
                let mut v = Vec::new();
                v.push(1);
                v.push(2);
                while let Some(item) = v.pop() {
                    println!("whilelet={}", item);
                }
            }
            """,
            # Box<dyn Trait> dynamic dispatch & Drop order
            """
            trait Greeter { fn greet(&self) -> i32; }
            struct A { v: i32 }
            impl Greeter for A { fn greet(&self) -> i32 { self.v + 1 } }
            impl Drop for A { fn drop(&mut self) { println!("drop A {}", self.v); } }
            fn main() {
                let g: Box<dyn Greeter> = Box::new(A { v: 41 });
                println!("greet={}", g.greet());
            }
            """,
            # Rc + Weak + downgrade/upgrade
            """
            use std::rc::{Rc, Weak};
            fn main() {
                let r = Rc::new(77);
                let w: Weak<i32> = Rc::downgrade(&r);
                println!("{} {}", Rc::strong_count(&r), Rc::weak_count(&r));
                if let Some(u) = w.upgrade() {
                    println!("up={}", *u);
                }
                drop(r);
                println!("after_drop={}", w.upgrade().is_none());
            }
            """,
            # Closure captures & FnMut
            """
            fn main() {
                let mut acc = 0;
                let mut add = |x: i32| { acc += x; acc };
                println!("{} {}", add(3), add(4));
                println!("{}", acc);
            }
            """,
        ]
        for idx, code in enumerate(cases):
            with self.subTest(case=idx):
                self._assert_3way_valid(code)


if __name__ == "__main__":
    unittest.main()
