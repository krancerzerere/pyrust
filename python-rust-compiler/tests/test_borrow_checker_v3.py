import unittest
from py_rust.compiler.driver import CompilerDriver


class TestBorrowCheckerV3(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def test_nested_struct_partial_move(self) -> None:
        ok_src = """
struct Inner { a: String, b: String }
struct Outer { inner: Inner, tag: String }
fn take(s: String) {}
fn main() {
    let o = Outer {
        inner: Inner { a: String::from("x"), b: String::from("y") },
        tag: String::from("t"),
    };
    take(o.inner.a);
    take(o.inner.b);
    take(o.tag);
}
"""
        res_ok = self.driver.check(ok_src)
        self.assertFalse(res_ok.diagnostics.has_errors, res_ok.diagnostics.format_all())

        bad_src = """
struct Inner { a: String, b: String }
struct Outer { inner: Inner, tag: String }
fn take(s: String) {}
fn take_inner(i: Inner) {}
fn main() {
    let o = Outer {
        inner: Inner { a: String::from("x"), b: String::from("y") },
        tag: String::from("t"),
    };
    take(o.inner.a);
    take_inner(o.inner);
}
"""
        res_bad = self.driver.check(bad_src)
        self.assertTrue(res_bad.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0382" for d in res_bad.diagnostics.diagnostics))

    def test_mutable_reborrowing_and_nll(self) -> None:
        ok_src = """
fn main() {
    let mut x = 10;
    let r1 = &mut x;
    let r2 = &mut *r1;
    *r2 = 20;
    *r1 = 30;
}
"""
        res_ok = self.driver.check(ok_src)
        self.assertFalse(res_ok.diagnostics.has_errors, res_ok.diagnostics.format_all())

        bad_src = """
fn main() {
    let mut x = 10;
    let r1 = &mut x;
    let r2 = &mut *r1;
    *r1 = 30;
    let _ = *r2;
}
"""
        res_bad = self.driver.check(bad_src)
        self.assertTrue(res_bad.diagnostics.has_errors)
        self.assertTrue(any(d.code in ("E0503", "E0499", "E0506") for d in res_bad.diagnostics.diagnostics))

    def test_borrow_through_fn_param_and_return(self) -> None:
        bad_src = """
fn pick<'a>(x: &'a mut i32) -> &'a mut i32 { x }
fn main() {
    let mut v = 1;
    let r = pick(&mut v);
    v = 2;
    let _ = *r;
}
"""
        res = self.driver.check(bad_src)
        self.assertTrue(res.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0506" for d in res.diagnostics.diagnostics))

    def test_closure_move_and_borrow_captures(self) -> None:
        move_bad = """
fn main() {
    let s = String::from("hello");
    let c = move || { let _ = s; };
    let _ = s;
}
"""
        res_m = self.driver.check(move_bad)
        self.assertTrue(res_m.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0382" for d in res_m.diagnostics.diagnostics))

        mut_borrow_bad = """
fn main() {
    let mut x = 10;
    let c = || { x = x + 1; };
    let _ = x;
    c();
}
"""
        res_b = self.driver.check(mut_borrow_bad)
        self.assertTrue(res_b.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0503" for d in res_b.diagnostics.diagnostics))

    def test_nested_reference_lifetimes_and_provenance(self) -> None:
        nested_bad = """
struct Holder<'a> {
    r: &'a &'b i32,
}
fn main() {}
"""
        res_n = self.driver.check(nested_bad)
        self.assertTrue(res_n.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0261" for d in res_n.diagnostics.diagnostics))

        prov_bad = """
fn bad<'a, 'b>(x: &'a i32, y: &'b i32) -> &'a i32 {
    y
}
fn main() {}
"""
        res_p = self.driver.check(prov_bad)
        self.assertTrue(res_p.diagnostics.has_errors)
        self.assertTrue(any(d.code == "E0623" for d in res_p.diagnostics.diagnostics))

        prov_ok = """
fn ok<'a, 'b>(x: &'a i32, y: &'b i32) -> &'a i32 where 'b: 'a {
    y
}
fn main() {}
"""
        res_ok = self.driver.check(prov_ok)
        self.assertFalse(res_ok.diagnostics.has_errors, res_ok.diagnostics.format_all())


if __name__ == "__main__":
    unittest.main()
