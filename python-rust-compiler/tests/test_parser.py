import unittest

from py_rust.compiler.ast_nodes import (
    EnumDef,
    FnDef,
    ImplBlock,
    MatchExpr,
    ModDef,
    StructDef,
    TraitDef,
)
from py_rust.compiler.diagnostics import DiagnosticBag
from py_rust.compiler.lexer import Lexer
from py_rust.compiler.parser import Parser


class TestParser(unittest.TestCase):
    def _parse(self, src: str):
        diags = DiagnosticBag()
        tokens = Lexer(src, diagnostics=diags).tokenize()
        crate = Parser(tokens, diagnostics=diags).parse_crate()
        return crate, diags

    def test_struct_enum_trait_impl(self):
        src = """
        struct Pair<T> { a: T, b: T }
        enum Opt<T> { Some(T), None }
        trait Summarizable {
            fn summary(&self) -> i32;
        }
        impl Summarizable for Pair<i32> {
            fn summary(&self) -> i32 {
                self.a + self.b
            }
        }
        """
        crate, diags = self._parse(src)
        self.assertFalse(diags.has_errors, diags.format_all())
        self.assertIsInstance(crate.items[0], StructDef)
        self.assertIsInstance(crate.items[1], EnumDef)
        self.assertIsInstance(crate.items[2], TraitDef)
        self.assertIsInstance(crate.items[3], ImplBlock)

    def test_match_closures_and_modules(self):
        src = """
        mod math {
            pub fn apply(x: i32) -> i32 {
                let f = |n: i32| n * 2;
                match x {
                    0 => 0,
                    1..=10 => f(x),
                    _ => -1,
                }
            }
        }
        """
        crate, diags = self._parse(src)
        self.assertFalse(diags.has_errors, diags.format_all())
        mod = crate.items[0]
        self.assertIsInstance(mod, ModDef)
        fn = mod.items[0]
        self.assertIsInstance(fn, FnDef)
        self.assertIsInstance(fn.body.tail_expr, MatchExpr)


if __name__ == "__main__":
    unittest.main()
