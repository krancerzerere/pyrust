import unittest

from py_rust.playground.server import compile_payload


class TestPlayground(unittest.TestCase):
    def test_playground_run(self):
        res = compile_payload('fn main() { println!("hi {}", 42); }', action="run")
        self.assertTrue(res["success"])
        self.assertEqual(res["output"], "hi 42\n")

    def test_playground_check_error(self):
        res = compile_payload("fn main() { let x: i32 = true; }", action="check")
        self.assertFalse(res["success"])
        self.assertIn("E0308", res["output"])

    def test_playground_emit_ir_and_c(self):
        src = "fn main() { let x = 2 + 3; println!(\"{}\", x); }"
        ir_res = compile_payload(src, action="ir")
        self.assertTrue(ir_res["success"])
        self.assertIn("fn main()", ir_res["output"])

        c_res = compile_payload(src, action="c")
        self.assertTrue(c_res["success"])
        self.assertIn("int main(void)", c_res["output"])


if __name__ == "__main__":
    unittest.main()
