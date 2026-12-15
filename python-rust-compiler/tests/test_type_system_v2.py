import unittest

from py_rust.compiler.driver import CompilerDriver


class TestTypeSystemV2(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def test_trait_bound_satisfied_and_violated(self):
        ok_src = """
        fn dup<T: Copy>(x: T) -> T { x }
        fn main() {
            let _a = dup(42);
        }
        """
        self.assertTrue(self.driver.check(ok_src).success)

        bad_src = """
        fn dup<T: Copy>(x: T) -> T { x }
        fn main() {
            let s = String::from("not copy");
            let _a = dup(s);
        }
        """
        res = self.driver.check(bad_src)
        self.assertFalse(res.success)
        self.assertIn("E0277", res.format_diagnostics())

    def test_associated_types_in_trait_and_impl(self):
        src = """
        trait Container {
            type Item;
            fn first(&self) -> Self::Item;
        }
        struct Bag { val: i32 }
        impl Container for Bag {
            type Item = i32;
            fn first(&self) -> Self::Item {
                self.val
            }
        }
        fn main() {
            let b = Bag { val: 99 };
            let _v: i32 = b.first();
        }
        """
        res = self.driver.check(src)
        self.assertTrue(res.success, res.format_diagnostics())

    def test_try_operator_return_type_mismatch(self):
        src = """
        fn get_opt() -> Option<i32> { Some(1) }
        fn bad() -> i32 {
            let x = get_opt()?;
            x
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0277", res.format_diagnostics())

    def test_box_hashmap_hashset_type_checking(self):
        src = """
        fn main() {
            let b = Box::new(123);
            let _v: i32 = *b;

            let mut map: HashMap<i32, i32> = HashMap::new();
            map.insert(1, 100);
            let _g: Option<i32> = map.get(1);

            let mut set: HashSet<i32> = HashSet::new();
            let _added: bool = set.insert(5);
        }
        """
        res = self.driver.check(src)
        self.assertTrue(res.success, res.format_diagnostics())


if __name__ == "__main__":
    unittest.main()
