import unittest

from py_rust.compiler.driver import CompilerDriver


class TestBorrowCheckerV2(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def test_partial_move_allows_other_fields_but_blocks_whole_struct(self):
        src = """
        struct User { name: String, age: i32 }
        fn take_str(s: String) {}
        fn main() {
            let u = User { name: String::from("Ada"), age: 30 };
            take_str(u.name);
            let _a = u.age;
        }
        """
        res = self.driver.check(src)
        self.assertTrue(res.success, res.format_diagnostics())

        bad_src = """
        struct User { name: String, age: i32 }
        fn take_str(s: String) {}
        fn take_user(u: User) {}
        fn main() {
            let u = User { name: String::from("Ada"), age: 30 };
            take_str(u.name);
            take_user(u);
        }
        """
        res_bad = self.driver.check(bad_src)
        self.assertFalse(res_bad.success)
        self.assertIn("E0382", res_bad.format_diagnostics())

    def test_disjoint_struct_field_mut_borrows_allowed(self):
        src = """
        struct Pair { a: i32, b: i32 }
        fn main() {
            let mut p = Pair { a: 1, b: 2 };
            let ra = &mut p.a;
            let rb = &mut p.b;
            *ra = 10;
            *rb = 20;
        }
        """
        res = self.driver.check(src)
        self.assertTrue(res.success, res.format_diagnostics())

    def test_same_struct_field_mut_borrow_rejected(self):
        src = """
        struct Pair { a: i32, b: i32 }
        fn main() {
            let mut p = Pair { a: 1, b: 2 };
            let ra1 = &mut p.a;
            let ra2 = &mut p.a;
            *ra1 = 10;
            *ra2 = 20;
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0499", res.format_diagnostics())

    def test_move_out_of_borrowed_content_rejected(self):
        src = """
        fn main() {
            let s = String::from("hi");
            let r = &s;
            let _owned = *r;
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0507", res.format_diagnostics())

    def test_reference_invalidation_on_vec_push(self):
        src = """
        fn main() {
            let mut v = vec![1, 2, 3];
            let r = &v[0];
            v.push(4);
            println!("{}", *r);
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0502", res.format_diagnostics())

    def test_move_in_if_branch_prevents_use_after(self):
        src = """
        fn take(s: String) {}
        fn main() {
            let s = String::from("branch");
            let cond = true;
            if cond {
                take(s);
            }
            println!("{}", s);
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0382", res.format_diagnostics())

    def test_move_inside_loop_rejected(self):
        src = """
        fn take(s: String) {}
        fn main() {
            let s = String::from("loop");
            for i in 0..3 {
                take(s);
            }
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0382", res.format_diagnostics())

    def test_undeclared_lifetime_bound_rejected(self):
        src = """
        fn foo<'a: 'missing>(x: &'a i32) -> &'a i32 { x }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0261", res.format_diagnostics())


if __name__ == "__main__":
    unittest.main()
