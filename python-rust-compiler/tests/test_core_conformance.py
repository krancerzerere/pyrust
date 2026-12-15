import unittest

from py_rust.compiler.driver import CompilerDriver


class TestCoreConformance(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver()

    def assert_valid_on_both_backends(self, source: str, expected_output: str) -> None:
        res_vm, output_vm, code_vm = self.driver.run_interp(source)
        self.assertTrue(res_vm.success, res_vm.format_diagnostics())
        self.assertEqual(code_vm, 0)
        self.assertEqual(output_vm, expected_output)

        res_native, output_native, code_native = self.driver.run_native(source)
        self.assertTrue(res_native.success, res_native.format_diagnostics())
        self.assertEqual(code_native, 0, output_native)
        self.assertEqual(output_native, expected_output)

    def test_shadowing_and_copy_types(self) -> None:
        self.assert_valid_on_both_backends(
            """
            fn main() {
                let x = 5;
                let x = x + 1;
                let a = 5;
                let b = a;
                let flag = true;
                let copied_flag = flag;
                println!("{} {} {} {}", x, a, b, copied_flag);
            }
            """,
            "6 5 5 true\n",
        )

    def test_multiple_shared_borrows(self) -> None:
        self.assert_valid_on_both_backends(
            """
            fn main() {
                let x = 7;
                let first = &x;
                let second = &x;
                println!("{} {}", *first, *second);
            }
            """,
            "7 7\n",
        )

    def test_mutable_borrow_ends_before_read(self) -> None:
        self.assert_valid_on_both_backends(
            """
            fn main() {
                let mut x = 3;
                {
                    let value = &mut x;
                    *value += 4;
                }
                println!("{}", x);
            }
            """,
            "7\n",
        )

    def test_struct_methods_and_enum_match(self) -> None:
        self.assert_valid_on_both_backends(
            """
            struct Counter { value: i32 }
            impl Counter {
                fn get(&self) -> i32 { self.value }
                fn add(&mut self, amount: i32) { self.value += amount; }
            }
            enum Message { Number(i32), Stop }
            fn main() {
                let mut counter = Counter { value: 10 };
                counter.add(2);
                let message = Message::Number(counter.get());
                let result = match message {
                    Message::Number(value) => value,
                    Message::Stop => 0,
                };
                println!("{}", result);
            }
            """,
            "12\n",
        )

    def test_if_else_and_loop_break_values(self) -> None:
        self.assert_valid_on_both_backends(
            """
            fn main() {
                let branch = if true { 1 } else { 0 };
                let value = loop { break 42; };
                println!("{} {}", branch, value);
            }
            """,
            "1 42\n",
        )

    def test_generic_function_and_trait_implementation(self) -> None:
        self.assert_valid_on_both_backends(
            """
            trait Value {
                fn value(&self) -> i32;
            }
            struct Item { amount: i32 }
            impl Value for Item {
                fn value(&self) -> i32 { self.amount }
            }
            fn identity<T>(item: T) -> T { item }
            fn read_value(item: Item) -> i32 { item.value() }
            fn main() {
                let number = identity(42);
                let item = Item { amount: 10 };
                println!("{} {}", number, read_value(item));
            }
            """,
            "42 10\n",
        )

    def test_invalid_programs_are_rejected(self) -> None:
        cases = [
            (
                "immutable reassignment",
                "E0384",
                "fn main() { let x = 10; x = 20; }",
            ),
            (
                "String use after move",
                "E0382",
                'fn main() { let first = String::from("moved"); let second = first; println!("{}", first); }',
            ),
            (
                "Vec use after move",
                "E0382",
                "fn main() { let first = vec![1, 2]; let second = first; println!(\"{}\", first.len()); }",
            ),
            (
                "move into function",
                "E0382",
                'fn take(value: String) {} fn main() { let first = String::from("moved"); take(first); println!("{}", first); }',
            ),
            (
                "two active mutable borrows",
                "E0499",
                "fn main() { let mut x = 1; let first = &mut x; let second = &mut x; *first = 2; *second = 3; }",
            ),
            (
                "shared and mutable borrows overlap",
                "E0502",
                "fn main() { let mut x = 1; let shared = &x; let mutable = &mut x; *mutable = 2; println!(\"{}\", *shared); }",
            ),
            (
                "assignment while immutably borrowed",
                "E0506",
                "fn main() { let mut x = 1; let shared = &x; x = 10; println!(\"{}\", *shared); }",
            ),
            (
                "dangling reference",
                "E0515",
                "fn dangling<'a>() -> &'a i32 { let local = 1; &local } fn main() {}",
            ),
            (
                "non-exhaustive enum match",
                "E0004",
                "enum Choice { First, Second } fn main() { let item = Choice::First; match item { Choice::First => 1 } }",
            ),
            (
                "implicit integer-width mismatch",
                "E0308",
                "fn main() { let narrow: i32 = 1; let wide: i64 = 2; let _sum = narrow + wide; }",
            ),
        ]
        for description, code, source in cases:
            with self.subTest(case=description):
                result = self.driver.check(source)
                self.assertFalse(result.success, f"Unexpectedly accepted {description}")
                self.assertIn(code, result.format_diagnostics())


if __name__ == "__main__":
    unittest.main()
