import unittest

from py_rust.compiler.driver import CompilerDriver


class TestCodegenAndExecution(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = CompilerDriver(opt_level=2)

    def _assert_runs_both(self, src: str, expected_out: str) -> None:
        res_i, out_i, code_i = self.driver.run_interp(src)
        self.assertTrue(res_i.success, res_i.format_diagnostics())
        self.assertEqual(code_i, 0, out_i)
        self.assertEqual(out_i, expected_out)

        res_n, out_n, code_n = self.driver.run_native(src)
        self.assertTrue(res_n.success, res_n.format_diagnostics())
        self.assertEqual(code_n, 0, out_n)
        self.assertEqual(out_n, expected_out)

    def test_fibonacci_and_loops(self):
        src = """
        fn fib(n: i32) -> i32 {
            if n <= 1 { return n; }
            fib(n - 1) + fib(n - 2)
        }
        fn main() {
            let mut sum = 0;
            for i in 0..=6 {
                sum += fib(i);
            }
            println!("sum={}", sum);
        }
        """
        self._assert_runs_both(src, "sum=20\n")

    def test_structs_methods_and_enums(self):
        src = """
        struct Rect { w: i32, h: i32 }
        impl Rect {
            fn area(&self) -> i32 { self.w * self.h }
        }
        enum Op { Add(i32, i32), Mul(i32, i32) }
        fn eval(op: Op) -> i32 {
            match op {
                Op::Add(a, b) => a + b,
                Op::Mul(a, b) => a * b,
            }
        }
        fn main() {
            let r = Rect { w: 4, h: 5 };
            let v1 = eval(Op::Add(2, 3));
            let v2 = eval(Op::Mul(3, 4));
            println!("area={} v1={} v2={}", r.area(), v1, v2);
        }
        """
        self._assert_runs_both(src, "area=20 v1=5 v2=12\n")

    def test_result_try_operator_and_vec(self):
        src = """
        fn safe_div(a: i32, b: i32) -> Result<i32, i32> {
            if b == 0 { Err(-1) } else { Ok(a / b) }
        }
        fn calc(a: i32, b: i32) -> Result<i32, i32> {
            let x = safe_div(a, b)?;
            Ok(x * 2)
        }
        fn main() {
            let mut v = Vec::new();
            v.push(10);
            v.push(20);
            let r = match calc(12, 3) {
                Ok(val) => val,
                Err(_) => 0,
            };
            println!("len={} v0={} r={}", v.len(), v[0], r);
        }
        """
        self._assert_runs_both(src, "len=2 v0=10 r=8\n")

    def test_closures_and_iterators_in_vm(self):
        src = """
        fn main() {
            let nums = vec![1, 2, 3, 4, 5];
            let total: i32 = nums.iter().map(|x: i32| x * 2).sum();
            println!("total={}", total);
        }
        """
        res, out, code = self.driver.run_interp(src)
        self.assertTrue(res.success, res.format_diagnostics())
        self.assertEqual(code, 0)
        self.assertEqual(out, "total=30\n")

    def test_optimizer_folds_constants(self):
        src = """
        fn main() {
            let x = 2 + 3 * 4;
            println!("{}", x);
        }
        """
        res = self.driver.compile(src)
        self.assertTrue(res.success)
        self.assertIsNotNone(res.opt_stats)
        self.assertGreater(res.opt_stats.constants_folded, 0)


if __name__ == "__main__":
    unittest.main()
