import unittest
from py_rust.compiler.driver import CompilerDriver


class TestTraitsV3(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def test_supertrait_required_and_satisfied(self) -> None:
        bad_src = """
trait Base {
    fn base_val(&self) -> i32;
}
trait Child: Base {
    fn child_val(&self) -> i32;
}
struct Item { x: i32 }
impl Child for Item {
    fn child_val(&self) -> i32 { self.x + 1 }
}
fn main() {}
"""
        res_bad = self.driver.check(bad_src)
        self.assertTrue(res_bad.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0277" for d in res_bad.diagnostics.diagnostics))

        good_src = """
trait Base {
    fn base_val(&self) -> i32;
}
trait Child: Base {
    fn child_val(&self) -> i32;
}
struct Item { x: i32 }
impl Base for Item {
    fn base_val(&self) -> i32 { self.x }
}
impl Child for Item {
    fn child_val(&self) -> i32 { self.x + 1 }
}
fn main() {
    let it = Item { x: 10 };
    println!("{} {}", it.base_val(), it.child_val());
}
"""
        _, out_vm, rc_vm = self.driver.run_interp(good_src)
        _, out_c, rc_c = self.driver.run_native(good_src)
        self.assertEqual(rc_vm, 0)
        self.assertEqual(rc_c, 0)
        self.assertEqual(out_vm, "10 11\n")
        self.assertEqual(out_c, "10 11\n")

    def test_multiple_bounds_and_where_clause(self) -> None:
        src = """
trait A { fn a(&self) -> i32; }
trait B { fn b(&self) -> i32; }
struct S { v: i32 }
impl A for S { fn a(&self) -> i32 { self.v } }
impl B for S { fn b(&self) -> i32 { self.v * 2 } }
struct OnlyA { v: i32 }
impl A for OnlyA { fn a(&self) -> i32 { self.v } }

fn accept<T>(x: T) -> i32 where T: A + B {
    1
}

fn main() {
    let s = S { v: 3 };
    let oa = OnlyA { v: 4 };
    let _ = accept(s);
    let _ = accept(oa);
}
"""
        res = self.driver.check(src)
        self.assertTrue(res.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0277" and "OnlyA: B" in d.message for d in res.diagnostics.diagnostics))

    def test_default_trait_method_execution(self) -> None:
        src = """
trait Greet {
    fn code(&self) -> i32;
    fn doubled(&self) -> i32 {
        21 * 2
    }
}
struct Bot { id: i32 }
impl Greet for Bot {
    fn code(&self) -> i32 { self.id }
}
fn main() {
    let b = Bot { id: 7 };
    println!("{} {}", b.code(), b.doubled());
}
"""
        _, out_vm, rc_vm = self.driver.run_interp(src)
        _, out_c, rc_c = self.driver.run_native(src)
        self.assertEqual((rc_vm, rc_c), (0, 0))
        self.assertEqual(out_vm, "7 42\n")
        self.assertEqual(out_c, "7 42\n")

    def test_generic_trait_impl_and_conflict(self) -> None:
        src = """
trait Marker {}
struct Wrapper<T> { val: T }
impl<T: Copy> Marker for Wrapper<T> {}
fn need_marker<M: Marker>(m: M) -> i32 { 1 }
fn main() {
    let w1 = Wrapper { val: 5 };
    let w2 = Wrapper { val: String::from("hi") };
    let _ = need_marker(w1);
    let _ = need_marker(w2);
}
"""
        res = self.driver.check(src)
        self.assertTrue(res.diagnostics.has_errors)
        self.assertEqual(len([d for d in res.diagnostics.diagnostics if d.code == "E0277"]), 1)

        conflict_src = """
trait T1 { fn f(&self) -> i32; }
struct Foo { x: i32 }
impl T1 for Foo { fn f(&self) -> i32 { 1 } }
impl T1 for Foo { fn f(&self) -> i32 { 2 } }
fn main() {}
"""
        res_c = self.driver.check(conflict_src)
        self.assertTrue(res_c.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0119" for d in res_c.diagnostics.diagnostics))


if __name__ == "__main__":
    unittest.main()
