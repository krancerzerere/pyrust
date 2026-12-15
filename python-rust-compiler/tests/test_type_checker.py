import unittest

from py_rust.compiler.driver import CompilerDriver


class TestTypeChecker(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def test_type_inference_and_generics(self):
        src = """
        fn id<T>(x: T) -> T { x }
        fn main() {
            let a = 10;
            let b: i32 = id(a);
            let c = id(true);
            let t = (b, c);
            let _x: i32 = t.0;
        }
        """
        res = self.driver.check(src)
        self.assertTrue(res.success, res.format_diagnostics())

    def test_type_mismatch_detected(self):
        src = """
        fn main() {
            let x: i32 = "hello";
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0308", res.format_diagnostics())

    def test_non_exhaustive_match_detected(self):
        src = """
        enum Color { Red, Green, Blue }
        fn main() {
            let c = Color::Red;
            let _x = match c {
                Color::Red => 1,
                Color::Green => 2,
            };
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0004", res.format_diagnostics())

    def test_trait_impl_completeness(self):
        src = """
        trait Greeter {
            fn greet(&self) -> i32;
        }
        struct Person { age: i32 }
        impl Greeter for Person {
        }
        """
        res = self.driver.check(src)
        self.assertFalse(res.success)
        self.assertIn("E0046", res.format_diagnostics())


if __name__ == "__main__":
    unittest.main()
