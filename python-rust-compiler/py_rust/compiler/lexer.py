"""Lexer and tokenizer for the Rust programming language."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

from .diagnostics import DiagnosticBag, Span


class TokenKind(Enum):
    # Literals & identifiers
    IDENT = auto()
    INT_LIT = auto()
    FLOAT_LIT = auto()
    CHAR_LIT = auto()
    STRING_LIT = auto()
    BYTE_STRING_LIT = auto()
    LIFETIME = auto()

    # Keywords
    KW_AS = auto()
    KW_BREAK = auto()
    KW_CONST = auto()
    KW_CONTINUE = auto()
    KW_CRATE = auto()
    KW_ELSE = auto()
    KW_ENUM = auto()
    KW_FALSE = auto()
    KW_FN = auto()
    KW_FOR = auto()
    KW_IF = auto()
    KW_IMPL = auto()
    KW_IN = auto()
    KW_LET = auto()
    KW_LOOP = auto()
    KW_MATCH = auto()
    KW_MOD = auto()
    KW_MOVE = auto()
    KW_ASYNC = auto()
    KW_AWAIT = auto()
    KW_MUT = auto()
    KW_PUB = auto()
    KW_REF = auto()
    KW_RETURN = auto()
    KW_SELF_LOWER = auto()
    KW_SELF_UPPER = auto()
    KW_STATIC = auto()
    KW_STRUCT = auto()
    KW_SUPER = auto()
    KW_TRAIT = auto()
    KW_TRUE = auto()
    KW_TYPE = auto()
    KW_UNSAFE = auto()
    KW_USE = auto()
    KW_WHERE = auto()
    KW_WHILE = auto()

    # Punctuation & operators
    PLUS = auto()          # +
    MINUS = auto()         # -
    STAR = auto()          # *
    SLASH = auto()         # /
    PERCENT = auto()       # %
    CARET = auto()         # ^
    NOT = auto()           # !
    AND = auto()           # &
    OR = auto()            # |
    AND_AND = auto()       # &&
    OR_OR = auto()         # ||
    SHL = auto()           # <<
    SHR = auto()           # >>
    PLUS_EQ = auto()       # +=
    MINUS_EQ = auto()      # -=
    STAR_EQ = auto()       # *=
    SLASH_EQ = auto()      # /=
    PERCENT_EQ = auto()    # %=
    CARET_EQ = auto()      # ^=
    AND_EQ = auto()        # &=
    OR_EQ = auto()         # |=
    SHL_EQ = auto()        # <<=
    SHR_EQ = auto()        # >>=
    EQ = auto()            # =
    EQ_EQ = auto()         # ==
    NE = auto()            # !=
    GT = auto()            # >
    LT = auto()            # <
    GE = auto()            # >=
    LE = auto()            # <=
    AT = auto()            # @
    UNDERSCORE = auto()    # _
    DOT = auto()           # .
    DOT_DOT = auto()       # ..
    DOT_DOT_EQ = auto()    # ..=
    COMMA = auto()         # ,
    SEMI = auto()          # ;
    COLON = auto()         # :
    COLON_COLON = auto()   # ::
    ARROW = auto()         # ->
    FAT_ARROW = auto()     # =>
    POUND = auto()         # #
    DOLLAR = auto()        # $
    QUESTION = auto()      # ?

    # Delimiters
    LPAREN = auto()        # (
    RPAREN = auto()        # )
    LBRACE = auto()        # {
    RBRACE = auto()        # }
    LBRACKET = auto()      # [
    RBRACKET = auto()      # ]

    EOF = auto()


KEYWORDS: Dict[str, TokenKind] = {
    "as": TokenKind.KW_AS,
    "break": TokenKind.KW_BREAK,
    "const": TokenKind.KW_CONST,
    "continue": TokenKind.KW_CONTINUE,
    "crate": TokenKind.KW_CRATE,
    "else": TokenKind.KW_ELSE,
    "enum": TokenKind.KW_ENUM,
    "false": TokenKind.KW_FALSE,
    "fn": TokenKind.KW_FN,
    "for": TokenKind.KW_FOR,
    "if": TokenKind.KW_IF,
    "impl": TokenKind.KW_IMPL,
    "in": TokenKind.KW_IN,
    "let": TokenKind.KW_LET,
    "loop": TokenKind.KW_LOOP,
    "match": TokenKind.KW_MATCH,
    "mod": TokenKind.KW_MOD,
    "move": TokenKind.KW_MOVE,
    "async": TokenKind.KW_ASYNC,
    "await": TokenKind.KW_AWAIT,
    "mut": TokenKind.KW_MUT,
    "pub": TokenKind.KW_PUB,
    "ref": TokenKind.KW_REF,
    "return": TokenKind.KW_RETURN,
    "self": TokenKind.KW_SELF_LOWER,
    "Self": TokenKind.KW_SELF_UPPER,
    "static": TokenKind.KW_STATIC,
    "struct": TokenKind.KW_STRUCT,
    "super": TokenKind.KW_SUPER,
    "trait": TokenKind.KW_TRAIT,
    "true": TokenKind.KW_TRUE,
    "type": TokenKind.KW_TYPE,
    "unsafe": TokenKind.KW_UNSAFE,
    "use": TokenKind.KW_USE,
    "where": TokenKind.KW_WHERE,
    "while": TokenKind.KW_WHILE,
}

VALID_INT_SUFFIXES = {
    "i8", "i16", "i32", "i64", "i128", "isize",
    "u8", "u16", "u32", "u64", "u128", "usize",
}
VALID_FLOAT_SUFFIXES = {"f32", "f64"}


@dataclass
class Token:
    kind: TokenKind
    lexeme: str
    span: Span
    value: object = None
    suffix: Optional[str] = None

    def __repr__(self) -> str:
        return f"Token({self.kind.name}, {self.lexeme!r}, {self.span})"


class Lexer:
    """Hand-written Rust lexer supporting full literals, lifetimes, nested comments, and operators."""

    def __init__(self, source: str, filename: str = "<input>", diagnostics: Optional[DiagnosticBag] = None) -> None:
        self.source = source
        self.filename = filename
        self.diagnostics = diagnostics if diagnostics is not None else DiagnosticBag()
        self.pos = 0
        self.line = 1
        self.col = 1
        self.length = len(source)

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        if idx >= self.length:
            return "\0"
        return self.source[idx]

    def _advance(self) -> str:
        ch = self.source[self.pos]
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def _make_span(self, start_line: int, start_col: int, start_off: int) -> Span:
        return Span(
            file=self.filename,
            start_line=start_line,
            start_col=start_col,
            end_line=self.line,
            end_col=self.col,
            start_offset=start_off,
            end_offset=self.pos,
        )

    def _skip_whitespace_and_comments(self) -> None:
        while self.pos < self.length:
            ch = self._peek()
            if ch in (" ", "\t", "\r", "\n"):
                self._advance()
            elif ch == "/" and self._peek(1) == "/":
                # Line comment (including /// doc comments)
                while self.pos < self.length and self._peek() != "\n":
                    self._advance()
            elif ch == "/" and self._peek(1) == "*":
                # Nested block comment
                start_l, start_c, start_o = self.line, self.col, self.pos
                self._advance()
                self._advance()
                depth = 1
                while self.pos < self.length and depth > 0:
                    if self._peek() == "/" and self._peek(1) == "*":
                        self._advance()
                        self._advance()
                        depth += 1
                    elif self._peek() == "*" and self._peek(1) == "/":
                        self._advance()
                        self._advance()
                        depth -= 1
                    else:
                        self._advance()
                if depth > 0:
                    self.diagnostics.error(
                        "unterminated block comment",
                        self._make_span(start_l, start_c, start_o),
                        code="E0758",
                    )
            else:
                break

    def tokenize(self) -> List[Token]:
        tokens: List[Token] = []
        while True:
            self._skip_whitespace_and_comments()
            if self.pos >= self.length:
                eof_span = Span(self.filename, self.line, self.col, self.line, self.col, self.pos, self.pos)
                tokens.append(Token(TokenKind.EOF, "", eof_span))
                break

            start_l, start_c, start_o = self.line, self.col, self.pos
            ch = self._peek()

            # Raw string literal r"..." or r#"..."#
            if ch == "r" and (self._peek(1) == '"' or self._peek(1) == "#"):
                tok = self._lex_raw_string(start_l, start_c, start_o)
                if tok is not None:
                    tokens.append(tok)
                    continue

            # Raw identifier r#ident
            if ch == "r" and self._peek(1) == "#" and (self._peek(2).isalpha() or self._peek(2) == "_"):
                self._advance()  # r
                self._advance()  # #
                ident = self._read_ident()
                tokens.append(Token(TokenKind.IDENT, ident, self._make_span(start_l, start_c, start_o), value=ident))
                continue

            # Byte string b"..."
            if ch == "b" and self._peek(1) == '"':
                self._advance()
                tok = self._lex_string(start_l, start_c, start_o, is_byte=True)
                tokens.append(tok)
                continue

            # Byte char b'...'
            if ch == "b" and self._peek(1) == "'":
                self._advance()
                tok = self._lex_char_or_lifetime(start_l, start_c, start_o, is_byte=True)
                tokens.append(tok)
                continue

            # Identifiers and keywords
            if ch.isalpha() or ch == "_":
                ident = self._read_ident()
                span = self._make_span(start_l, start_c, start_o)
                if ident == "_":
                    tokens.append(Token(TokenKind.UNDERSCORE, "_", span))
                elif ident in KEYWORDS:
                    tokens.append(Token(KEYWORDS[ident], ident, span))
                else:
                    tokens.append(Token(TokenKind.IDENT, ident, span, value=ident))
                continue

            # Numbers
            if ch.isdigit():
                tokens.append(self._lex_number(start_l, start_c, start_o))
                continue

            # Strings
            if ch == '"':
                tokens.append(self._lex_string(start_l, start_c, start_o, is_byte=False))
                continue

            # Char literal or Lifetime
            if ch == "'":
                tokens.append(self._lex_char_or_lifetime(start_l, start_c, start_o, is_byte=False))
                continue

            # Punctuation & operators
            tokens.append(self._lex_punct(start_l, start_c, start_o))

        return tokens

    def _read_ident(self) -> str:
        buf: List[str] = []
        while self.pos < self.length and (self._peek().isalnum() or self._peek() == "_"):
            buf.append(self._advance())
        return "".join(buf)

    def _lex_raw_string(self, start_l: int, start_c: int, start_o: int) -> Optional[Token]:
        # Count '#'
        save = (self.pos, self.line, self.col)
        self._advance()  # 'r'
        hashes = 0
        while self._peek() == "#":
            self._advance()
            hashes += 1
        if self._peek() != '"':
            # Not a raw string
            self.pos, self.line, self.col = save
            return None
        self._advance()  # opening '"'
        buf: List[str] = []
        while self.pos < self.length:
            c = self._advance()
            if c == '"':
                matched = 0
                while matched < hashes and self._peek() == "#":
                    self._advance()
                    matched += 1
                if matched == hashes:
                    span = self._make_span(start_l, start_c, start_o)
                    val = "".join(buf)
                    return Token(TokenKind.STRING_LIT, self.source[start_o:self.pos], span, value=val)
                buf.append('"' + "#" * matched)
            else:
                buf.append(c)
        span = self._make_span(start_l, start_c, start_o)
        self.diagnostics.error("unterminated raw string literal", span, code="E0765")
        return Token(TokenKind.STRING_LIT, self.source[start_o:self.pos], span, value="".join(buf))

    def _read_escape(self) -> str:
        esc = self._advance()
        mapping = {
            "n": "\n",
            "r": "\r",
            "t": "\t",
            "\\": "\\",
            "'": "'",
            '"': '"',
            "0": "\0",
        }
        if esc in mapping:
            return mapping[esc]
        if esc == "x":
            h1 = self._advance()
            h2 = self._advance()
            try:
                return chr(int(h1 + h2, 16))
            except ValueError:
                return "?"
        if esc == "u" and self._peek() == "{":
            self._advance()
            hex_digits: List[str] = []
            while self.pos < self.length and self._peek() != "}":
                hex_digits.append(self._advance())
            if self._peek() == "}":
                self._advance()
            try:
                return chr(int("".join(hex_digits), 16))
            except ValueError:
                return "?"
        return esc

    def _lex_string(self, start_l: int, start_c: int, start_o: int, is_byte: bool) -> Token:
        self._advance()  # opening '"'
        buf: List[str] = []
        while self.pos < self.length:
            c = self._advance()
            if c == '"':
                span = self._make_span(start_l, start_c, start_o)
                kind = TokenKind.BYTE_STRING_LIT if is_byte else TokenKind.STRING_LIT
                return Token(kind, self.source[start_o:self.pos], span, value="".join(buf))
            if c == "\\":
                if self._peek() == "\n":
                    self._advance()
                    while self._peek() in (" ", "\t"):
                        self._advance()
                else:
                    buf.append(self._read_escape())
            else:
                buf.append(c)
        span = self._make_span(start_l, start_c, start_o)
        self.diagnostics.error("unterminated string literal", span, code="E0765")
        kind = TokenKind.BYTE_STRING_LIT if is_byte else TokenKind.STRING_LIT
        return Token(kind, self.source[start_o:self.pos], span, value="".join(buf))

    def _lex_char_or_lifetime(self, start_l: int, start_c: int, start_o: int, is_byte: bool) -> Token:
        self._advance()  # opening '\''
        if not is_byte and (self._peek().isalpha() or self._peek() == "_"):
            # Could be lifetime `'a` or char `'a'`
            save = (self.pos, self.line, self.col)
            ident = self._read_ident()
            if self._peek() == "'":
                # It is a char literal like `'a'`
                if len(ident) == 1:
                    self._advance()
                    span = self._make_span(start_l, start_c, start_o)
                    return Token(TokenKind.CHAR_LIT, self.source[start_o:self.pos], span, value=ident)
            # Otherwise it's a lifetime `'a` or `'static`
            span = self._make_span(start_l, start_c, start_o)
            return Token(TokenKind.LIFETIME, "'" + ident, span, value="'" + ident)

        # Char literal
        val = ""
        if self._peek() == "\\":
            self._advance()
            val = self._read_escape()
        elif self.pos < self.length and self._peek() != "'":
            val = self._advance()
        if self._peek() == "'":
            self._advance()
        else:
            self.diagnostics.error(
                "unterminated character literal",
                self._make_span(start_l, start_c, start_o),
                code="E0762",
            )
        span = self._make_span(start_l, start_c, start_o)
        return Token(TokenKind.CHAR_LIT, self.source[start_o:self.pos], span, value=val)

    def _lex_number(self, start_l: int, start_c: int, start_o: int) -> Token:
        base = 10
        digits: List[str] = []
        is_float = False

        if self._peek() == "0" and self._peek(1) in ("x", "X", "b", "B", "o", "O"):
            self._advance()
            prefix = self._advance().lower()
            base = {"x": 16, "b": 2, "o": 8}[prefix]
            valid_chars = "0123456789abcdefABCDEF_" if base == 16 else ("01_" if base == 2 else "01234567_")
            while self.pos < self.length and self._peek() in valid_chars:
                c = self._advance()
                if c != "_":
                    digits.append(c)
        else:
            while self.pos < self.length and (self._peek().isdigit() or self._peek() == "_"):
                c = self._advance()
                if c != "_":
                    digits.append(c)

            # Float fractional part: '.' followed by digit (not '..' or method call like 1.abs())
            if self._peek() == "." and self._peek(1).isdigit():
                is_float = True
                digits.append(self._advance())  # '.'
                while self.pos < self.length and (self._peek().isdigit() or self._peek() == "_"):
                    c = self._advance()
                    if c != "_":
                        digits.append(c)

            # Exponent part
            if self._peek() in ("e", "E"):
                is_float = True
                digits.append(self._advance())
                if self._peek() in ("+", "-"):
                    digits.append(self._advance())
                while self.pos < self.length and (self._peek().isdigit() or self._peek() == "_"):
                    c = self._advance()
                    if c != "_":
                        digits.append(c)

        # Optional type suffix
        suffix: Optional[str] = None
        if self.pos < self.length and (self._peek().isalpha() or self._peek() == "_"):
            suffix = self._read_ident()
            if suffix in VALID_FLOAT_SUFFIXES:
                is_float = True
            elif suffix not in VALID_INT_SUFFIXES:
                self.diagnostics.error(
                    f"invalid numeric suffix `{suffix}`",
                    self._make_span(start_l, start_c, start_o),
                    code="E0586",
                )

        span = self._make_span(start_l, start_c, start_o)
        lexeme = self.source[start_o:self.pos]
        raw_num = "".join(digits) or "0"
        if is_float:
            try:
                val: object = float(raw_num)
            except ValueError:
                val = 0.0
                self.diagnostics.error(f"invalid float literal `{lexeme}`", span)
            return Token(TokenKind.FLOAT_LIT, lexeme, span, value=val, suffix=suffix)
        else:
            try:
                val = int(raw_num, base)
            except ValueError:
                val = 0
                self.diagnostics.error(f"invalid integer literal `{lexeme}`", span)
            return Token(TokenKind.INT_LIT, lexeme, span, value=val, suffix=suffix)

    def _lex_punct(self, start_l: int, start_c: int, start_o: int) -> Token:
        ch = self._advance()
        nxt = self._peek()
        nxt2 = self._peek(1)

        # Three-char tokens
        if ch == "." and nxt == "." and nxt2 == "=":
            self._advance()
            self._advance()
            return Token(TokenKind.DOT_DOT_EQ, "..=", self._make_span(start_l, start_c, start_o))
        if ch == "<" and nxt == "<" and nxt2 == "=":
            self._advance()
            self._advance()
            return Token(TokenKind.SHL_EQ, "<<=", self._make_span(start_l, start_c, start_o))
        if ch == ">" and nxt == ">" and nxt2 == "=":
            self._advance()
            self._advance()
            return Token(TokenKind.SHR_EQ, ">>=", self._make_span(start_l, start_c, start_o))

        # Two-char tokens
        two = ch + nxt
        two_map: Dict[str, TokenKind] = {
            "&&": TokenKind.AND_AND,
            "||": TokenKind.OR_OR,
            "<<": TokenKind.SHL,
            ">>": TokenKind.SHR,
            "+=": TokenKind.PLUS_EQ,
            "-=": TokenKind.MINUS_EQ,
            "*=": TokenKind.STAR_EQ,
            "/=": TokenKind.SLASH_EQ,
            "%=": TokenKind.PERCENT_EQ,
            "^=": TokenKind.CARET_EQ,
            "&=": TokenKind.AND_EQ,
            "|=": TokenKind.OR_EQ,
            "==": TokenKind.EQ_EQ,
            "!=": TokenKind.NE,
            ">=": TokenKind.GE,
            "<=": TokenKind.LE,
            "..": TokenKind.DOT_DOT,
            "::": TokenKind.COLON_COLON,
            "->": TokenKind.ARROW,
            "=>": TokenKind.FAT_ARROW,
        }
        if two in two_map:
            self._advance()
            return Token(two_map[two], two, self._make_span(start_l, start_c, start_o))

        # Single-char tokens
        one_map: Dict[str, TokenKind] = {
            "+": TokenKind.PLUS,
            "-": TokenKind.MINUS,
            "*": TokenKind.STAR,
            "/": TokenKind.SLASH,
            "%": TokenKind.PERCENT,
            "^": TokenKind.CARET,
            "!": TokenKind.NOT,
            "&": TokenKind.AND,
            "|": TokenKind.OR,
            "=": TokenKind.EQ,
            ">": TokenKind.GT,
            "<": TokenKind.LT,
            "@": TokenKind.AT,
            ".": TokenKind.DOT,
            ",": TokenKind.COMMA,
            ";": TokenKind.SEMI,
            ":": TokenKind.COLON,
            "#": TokenKind.POUND,
            "$": TokenKind.DOLLAR,
            "?": TokenKind.QUESTION,
            "(": TokenKind.LPAREN,
            ")": TokenKind.RPAREN,
            "{": TokenKind.LBRACE,
            "}": TokenKind.RBRACE,
            "[": TokenKind.LBRACKET,
            "]": TokenKind.RBRACKET,
        }
        span = self._make_span(start_l, start_c, start_o)
        if ch in one_map:
            return Token(one_map[ch], ch, span)

        self.diagnostics.error(f"unknown start of token: `{ch}`", span, code="E0762")
        return Token(TokenKind.QUESTION, ch, span)
