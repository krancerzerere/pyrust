import unittest

from py_rust.compiler.diagnostics import DiagnosticBag
from py_rust.compiler.lexer import Lexer, TokenKind


class TestLexer(unittest.TestCase):
    def test_keywords_and_identifiers(self):
        src = "fn main() { let mut x = 42; r#type }"
        tokens = Lexer(src).tokenize()
        kinds = [t.kind for t in tokens[:-1]]
        self.assertEqual(
            kinds,
            [
                TokenKind.KW_FN,
                TokenKind.IDENT,
                TokenKind.LPAREN,
                TokenKind.RPAREN,
                TokenKind.LBRACE,
                TokenKind.KW_LET,
                TokenKind.KW_MUT,
                TokenKind.IDENT,
                TokenKind.EQ,
                TokenKind.INT_LIT,
                TokenKind.SEMI,
                TokenKind.IDENT,
                TokenKind.RBRACE,
            ],
        )
        self.assertEqual(tokens[11].value, "type")

    def test_numeric_literals(self):
        src = "1_000 0xff 0b1010 0o77 3.14f64 10u32 1e5"
        tokens = Lexer(src).tokenize()[:-1]
        self.assertEqual([t.value for t in tokens], [1000, 255, 10, 63, 3.14, 10, 100000.0])
        self.assertEqual(tokens[4].suffix, "f64")
        self.assertEqual(tokens[5].suffix, "u32")

    def test_strings_raw_strings_and_chars(self):
        src = r'''"hello\nworld" r#"raw "quoted" str"# 'a' '\n' '''
        tokens = Lexer(src).tokenize()[:-1]
        self.assertEqual(tokens[0].value, "hello\nworld")
        self.assertEqual(tokens[1].value, 'raw "quoted" str')
        self.assertEqual(tokens[2].value, "a")
        self.assertEqual(tokens[3].value, "\n")

    def test_lifetimes_and_nested_comments(self):
        src = "/* outer /* inner */ outer */ fn foo<'a>(x: &'a i32) -> &'static str"
        diags = DiagnosticBag()
        tokens = Lexer(src, diagnostics=diags).tokenize()
        self.assertFalse(diags.has_errors)
        lifetimes = [t.lexeme for t in tokens if t.kind == TokenKind.LIFETIME]
        self.assertEqual(lifetimes, ["'a", "'a", "'static"])

    def test_unterminated_string_error(self):
        diags = DiagnosticBag()
        Lexer('"unterminated', diagnostics=diags).tokenize()
        self.assertTrue(diags.has_errors)


if __name__ == "__main__":
    unittest.main()
