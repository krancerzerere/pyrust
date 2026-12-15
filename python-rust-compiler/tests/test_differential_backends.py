import unittest

from py_rust.compiler.driver import CompilerDriver


class TestDifferentialBackends(unittest.TestCase):
    """Runs identical Rust programs on both Python IR VM and C99 Native Backend."""

    def setUp(self) -> None:
        self.driver = CompilerDriver(opt_level=2)

    def _assert_parity(self, src: str, expected_out: str) -> None:
        res_vm, out_vm, code_vm = self.driver.run_interp(src)
        self.assertTrue(res_vm.success, res_vm.format_diagnostics())

        res_c, out_c, code_c = self.driver.run_native(src)
        self.assertTrue(res_c.success, res_c.format_diagnostics())

        self.assertEqual(code_vm, code_c)
        self.assertEqual(out_vm, expected_out)
        self.assertEqual(out_c, expected_out)

    def test_box_deref_parity(self):
        src = """
        fn main() {
            let b = Box::new(42);
            let v = *b + 8;
            println!("box={}", v);
        }
        """
        self._assert_parity(src, "box=50\n")

    def test_hashmap_and_hashset_parity(self):
        src = """
        fn main() {
            let mut m = HashMap::new();
            m.insert(1, 10);
            m.insert(2, 20);
            let has2 = m.contains_key(2);
            let v1 = m.get(1).unwrap_or(0);
            m.remove(1);

            let mut s = HashSet::new();
            let a1 = s.insert(7);
            let a2 = s.insert(7);
            let has7 = s.contains(7);
            println!("has2={} v1={} mlen={} a1={} a2={} has7={}", has2, v1, m.len(), a1, a2, has7);
        }
        """
        self._assert_parity(src, "has2=true v1=10 mlen=1 a1=true a2=false has7=true\n")

    def test_hashmap_borrowed_key_lookup_parity(self):
        src = """
        fn main() {
            let mut values: HashMap<i32, i32> = HashMap::new();
            values.insert(7, 42);
            let key = 7;
            println!("found={}", values.contains_key(&key));
        }
        """
        self._assert_parity(src, "found=true\n")

    def test_hashmap_string_key_remove_and_reinsert_parity(self):
        src = """
        fn main() {
            let mut values: HashMap<String, i32> = HashMap::new();
            values.insert(String::from("first"), 1);
            values.insert(String::from("second"), 2);
            values.remove("first");
            values.insert(String::from("first"), 3);
            println!("len={} first={} second={}", values.len(), values.get("first").unwrap_or(0), values.get("second").unwrap_or(0));
        }
        """
        self._assert_parity(src, "len=2 first=3 second=2\n")

    def test_float_display_precision_parity(self):
        src = """
        fn main() {
            let left: f64 = 0.1;
            let right: f64 = 0.2;
            println!("{}", left + right);
        }
        """
        self._assert_parity(src, "0.30000000000000004\n")

    def test_iterator_chains_parity(self):
        src = """
        fn main() {
            let nums = vec![1, 2, 3, 4, 5];
            let doubled_sum = nums.iter().map(|x: i32| x * 2).sum();
            let evens_count = nums.iter().filter(|x: i32| x % 2 == 0).count();
            let has_five = nums.iter().any(|x: i32| x == 5);
            let all_pos = nums.iter().all(|x: i32| x > 0);
            let folded = nums.iter().fold(10, |acc: i32, x: i32| acc + x);
            println!("sum={} evens={} any={} all={} fold={}", doubled_sum, evens_count, has_five, all_pos, folded);
        }
        """
        self._assert_parity(src, "sum=30 evens=2 any=true all=true fold=25\n")

    def test_string_operations_and_format_parity(self):
        src = """
        fn main() {
            let raw = String::from("  Rust  ");
            let t = raw.trim();
            let u = t.to_uppercase();
            let l = t.to_lowercase();
            let c = t.contains("us");
            let sw = t.starts_with("Ru");
            let ew = t.ends_with("st");
            let msg = format!("{}-{}-{}", u, l, t == "Rust");
            println!("{} c={} sw={} ew={}", msg, c, sw, ew);
        }
        """
        self._assert_parity(src, "RUST-rust-true c=true sw=true ew=true\n")

    def test_loop_break_value_and_while_parity(self):
        src = """
        fn main() {
            let mut i = 0;
            let res = loop {
                i += 1;
                if i == 5 {
                    break i * 10;
                }
            };
            let mut w = 1;
            while w < 8 {
                w *= 2;
            }
            println!("res={} w={}", res, w);
        }
        """
        self._assert_parity(src, "res=50 w=8\n")


if __name__ == "__main__":
    unittest.main()
