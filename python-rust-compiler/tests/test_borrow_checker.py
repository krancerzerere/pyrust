import unittest

from py_rust.compiler.driver import CompilerDriver


class TestBorrowChecker(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def test_use_after_move_detected(self):
        src = """
        fn take(s: String) {}
        fn main() {
            let s = String::from("hello");
            take(s);
            let _s2 = s;
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0382", res.format_diagnostics())

    def test_copy_type_allows_reuse(self):
        src = """
        fn take_i32(x: i32) {}
        fn main() {
            let x = 5;
            take_i32(x);
            let _y = x + 1;
        }
        """
        res = self.driver.check(src)
        self.assertTrue(res.success, res.format_diagnostics())

    def test_double_mutable_borrow_detected(self):
        src = """
        fn main() {
            let mut x = 10;
            let r1 = &mut x;
            let r2 = &mut x;
            *r1 = 20;
            *r2 = 30;
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0499", res.format_diagnostics())

    def test_mut_and_immut_borrow_conflict(self):
        src = """
        fn main() {
            let mut x = 10;
            let r1 = &x;
            let r2 = &mut x;
            let _v = *r1;
            *r2 = 20;
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0502", res.format_diagnostics())

    def test_nll_sequential_borrows_allowed(self):
        src = """
        fn main() {
            let mut x = 10;
            let r1 = &mut x;
            *r1 = 20;
            let r2 = &mut x;
            *r2 = 30;
        }
        """
        res = self.driver.check(src)
        self.assertTrue(res.success, res.format_diagnostics())

    def test_dangling_reference_return_detected(self):
        src = """
        fn bad<'a>() -> &'a i32 {
            let x = 5;
            &x
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0515", res.format_diagnostics())

    def test_missing_lifetime_specifier_detected(self):
        src = """
        fn longest(a: &str, b: &str) -> &str {
            a
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0106", res.format_diagnostics())


if __name__ == "__main__":
    unittest.main()
