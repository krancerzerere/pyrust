"""Recursive descent and Pratt parser for Rust."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .ast_nodes import (
    ArrayExpr,
    ArrayType,
    AssignExpr,
    BinaryExpr,
    BlockExpr,
    BreakExpr,
    CallExpr,
    CastExpr,
    ClosureExpr,
    AsyncBlockExpr,
    AwaitExpr,
    ClosureParam,
    CompoundAssignExpr,
    ConstDef,
    ContinueExpr,
    Crate,
    DerefExpr,
    EnumDef,
    EnumPattern,
    EnumVariant,
    Expr,
    ExprStmt,
    FieldExpr,
    FnDef,
    FnParam,
    FnType,
    FnTraitType,
    DynTraitType,
    ImplTraitType,
    ForExpr,
    GenericParams,
    IdentExpr,
    IdentPattern,
    IfExpr,
    ImplBlock,
    IndexExpr,
    Item,
    ItemStmt,
    LetStmt,
    LifetimeParam,
    LiteralExpr,
    LiteralPattern,
    LoopExpr,
    MacroCallExpr,
    MatchArm,
    MatchExpr,
    MethodCallExpr,
    ModDef,
    NeverType,
    OrPattern,
    PathExpr,
    PathSegment,
    PathType,
    Pattern,
    RangeExpr,
    RangePattern,
    RefExpr,
    RefPattern,
    RefType,
    RepeatArrayExpr,
    ReturnExpr,
    SliceType,
    Stmt,
    StructDef,
    StructField,
    StructInitExpr,
    StructInitField,
    StructPattern,
    StructPatternField,
    TraitDef,
    TryExpr,
    TupleExpr,
    TuplePattern,
    TupleType,
    TypeAlias,
    TypeExpr,
    TypeParam,
    UnaryExpr,
    UnitType,
    WherePredicate,
    UseDecl,
    WhileExpr,
    WildcardPattern,
)
from .diagnostics import DiagnosticBag, Span, SYNTHETIC_SPAN
from .lexer import Token, TokenKind


class ParseError(Exception):
    pass


class Parser:
    """Recursive descent + Pratt parser producing a typed Rust AST."""

    def __init__(self, tokens: List[Token], diagnostics: Optional[DiagnosticBag] = None) -> None:
        self.tokens = tokens
        self.pos = 0
        self.diagnostics = diagnostics if diagnostics is not None else DiagnosticBag()

    def _cur(self) -> Token:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return self.tokens[-1]

    def _peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]

    def _at(self, *kinds: TokenKind) -> bool:
        return self._cur().kind in kinds

    def _advance(self) -> Token:
        tok = self._cur()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _eat(self, kind: TokenKind) -> Optional[Token]:
        if self._cur().kind == kind:
            return self._advance()
        return None

    def _expect(self, kind: TokenKind, msg: Optional[str] = None) -> Token:
        if self._cur().kind == kind:
            return self._advance()
        tok = self._cur()
        expected = msg or kind.name
        self.diagnostics.error(
            f"expected {expected}, found `{tok.lexeme or 'EOF'}`",
            tok.span,
            code="E0400",
        )
        raise ParseError()

    def _skip_attributes(self) -> List[str]:
        attrs: List[str] = []
        while self._at(TokenKind.POUND):
            self._advance()
            if self._eat(TokenKind.NOT):
                pass
            if self._eat(TokenKind.LBRACKET):
                depth = 1
                parts: List[str] = []
                while not self._at(TokenKind.EOF) and depth > 0:
                    t = self._advance()
                    if t.kind == TokenKind.LBRACKET:
                        depth += 1
                    elif t.kind == TokenKind.RBRACKET:
                        depth -= 1
                        if depth == 0:
                            break
                    parts.append(t.lexeme)
                attrs.append(" ".join(parts))
        return attrs

    def _synchronize_item(self) -> None:
        while not self._at(TokenKind.EOF):
            if self._at(
                TokenKind.KW_FN,
                TokenKind.KW_STRUCT,
                TokenKind.KW_ENUM,
                TokenKind.KW_IMPL,
                TokenKind.KW_TRAIT,
                TokenKind.KW_MOD,
                TokenKind.KW_USE,
                TokenKind.KW_CONST,
                TokenKind.KW_TYPE,
                TokenKind.KW_PUB,
            ):
                return
            self._advance()

    # === Top-level Crate & Items ===

    def parse_crate(self) -> Crate:
        start_span = self._cur().span
        items: List[Item] = []
        while not self._at(TokenKind.EOF):
            try:
                item = self._parse_item()
                if item is not None:
                    items.append(item)
            except ParseError:
                self._synchronize_item()
        end_span = self._cur().span
        return Crate(span=start_span.merge(end_span), items=items)

    def _parse_item(self) -> Optional[Item]:
        attrs = self._skip_attributes()
        is_pub = bool(self._eat(TokenKind.KW_PUB))
        if self._at(TokenKind.KW_FN) or self._at(TokenKind.KW_ASYNC):
            return self._parse_fn_def(is_pub=is_pub, attributes=attrs)
        if self._at(TokenKind.KW_STRUCT):
            return self._parse_struct_def(is_pub=is_pub)
        if self._at(TokenKind.KW_ENUM):
            return self._parse_enum_def(is_pub=is_pub)
        if self._at(TokenKind.KW_TRAIT):
            return self._parse_trait_def(is_pub=is_pub)
        if self._at(TokenKind.KW_IMPL):
            return self._parse_impl_block(is_pub=is_pub)
        if self._at(TokenKind.KW_TYPE):
            return self._parse_type_alias(is_pub=is_pub)
        if self._at(TokenKind.KW_CONST):
            return self._parse_const_def(is_pub=is_pub)
        if self._at(TokenKind.KW_MOD):
            return self._parse_mod_def(is_pub=is_pub)
        if self._at(TokenKind.KW_USE):
            return self._parse_use_decl(is_pub=is_pub)

        tok = self._cur()
        self.diagnostics.error(f"expected item, found `{tok.lexeme}`", tok.span, code="E0400")
        self._advance()
        raise ParseError()

    def _parse_generic_params(self) -> Optional[GenericParams]:
        if not self._at(TokenKind.LT):
            return None
        start = self._advance().span
        lifetimes: List[LifetimeParam] = []
        type_params: List[TypeParam] = []
        while not self._at(TokenKind.GT, TokenKind.SHR, TokenKind.EOF):
            if self._at(TokenKind.LIFETIME):
                lt_tok = self._advance()
                bounds: List[str] = []
                if self._eat(TokenKind.COLON):
                    while self._at(TokenKind.LIFETIME):
                        bounds.append(self._advance().lexeme)
                        if not self._eat(TokenKind.PLUS):
                            break
                lifetimes.append(LifetimeParam(span=lt_tok.span, name=lt_tok.lexeme, bounds=bounds))
            elif self._at(TokenKind.IDENT, TokenKind.KW_SELF_UPPER):
                tp_tok = self._advance()
                tp_bounds: List[TypeExpr] = []
                if self._eat(TokenKind.COLON):
                    while True:
                        if self._at(TokenKind.LIFETIME):
                            self._advance()
                        else:
                            tp_bounds.append(self._parse_type())
                        if not self._eat(TokenKind.PLUS):
                            break
                type_params.append(TypeParam(span=tp_tok.span, name=tp_tok.lexeme, bounds=tp_bounds))
            else:
                break
            if not self._eat(TokenKind.COMMA):
                break
        end = self._expect(TokenKind.GT, "'>'").span
        return GenericParams(span=start.merge(end), lifetimes=lifetimes, type_params=type_params)

    def _parse_where_clause(self) -> List[WherePredicate]:
        preds: List[WherePredicate] = []
        if not self._eat(TokenKind.KW_WHERE):
            return preds
        while not self._at(TokenKind.LBRACE, TokenKind.SEMI, TokenKind.EOF):
            if self._at(TokenKind.LIFETIME):
                lt_tok = self._advance()
                lt_bounds: List[str] = []
                if self._eat(TokenKind.COLON):
                    while self._at(TokenKind.LIFETIME):
                        lt_bounds.append(self._advance().lexeme)
                        if not self._eat(TokenKind.PLUS):
                            break
                preds.append(WherePredicate(span=lt_tok.span, is_lifetime=True, subject=lt_tok.lexeme, lifetime_bounds=lt_bounds))
            elif self._at(TokenKind.IDENT, TokenKind.KW_SELF_UPPER):
                subj_tok = self._advance()
                # Handle potential path like T::Item: Bound by skipping ::segments if any
                while self._eat(TokenKind.COLON_COLON) and self._at(TokenKind.IDENT):
                    self._advance()
                t_bounds: List[TypeExpr] = []
                l_bounds: List[str] = []
                if self._eat(TokenKind.COLON):
                    while not self._at(TokenKind.COMMA, TokenKind.LBRACE, TokenKind.SEMI, TokenKind.EOF):
                        if self._at(TokenKind.LIFETIME):
                            l_bounds.append(self._advance().lexeme)
                        else:
                            t_bounds.append(self._parse_type())
                        if not self._eat(TokenKind.PLUS):
                            break
                preds.append(WherePredicate(span=subj_tok.span, is_lifetime=False, subject=subj_tok.lexeme, bounds=t_bounds, lifetime_bounds=l_bounds))
            else:
                break
            if not self._eat(TokenKind.COMMA):
                break
        return preds

    def _parse_fn_def(self, is_pub: bool = False, allow_bodyless: bool = False, attributes: Optional[List[str]] = None) -> FnDef:
        is_async = bool(self._eat(TokenKind.KW_ASYNC))
        start = self._expect(TokenKind.KW_FN).span
        name_tok = self._expect(TokenKind.IDENT, "function name")
        generics = self._parse_generic_params()
        self._expect(TokenKind.LPAREN, "'('")
        params: List[FnParam] = []
        while not self._at(TokenKind.RPAREN, TokenKind.EOF):
            params.append(self._parse_fn_param())
            if not self._eat(TokenKind.COMMA):
                break
        self._expect(TokenKind.RPAREN, "')'")
        ret_type: Optional[TypeExpr] = None
        if self._eat(TokenKind.ARROW):
            ret_type = self._parse_type()
        where_clause = self._parse_where_clause()
        body: Optional[BlockExpr] = None
        if allow_bodyless and self._eat(TokenKind.SEMI):
            end = self.tokens[self.pos - 1].span
        else:
            body = self._parse_block()
            end = body.span
        return FnDef(
            span=start.merge(end),
            is_pub=is_pub,
            name=name_tok.lexeme,
            generics=generics,
            params=params,
            ret_type=ret_type,
            where_clause=where_clause,
            body=body,
            is_async=is_async,
            attributes=attributes or [],
        )

    def _parse_fn_param(self) -> FnParam:
        start = self._cur().span
        # Handle `self`, `&self`, `&mut self`, `mut self`
        if self._at(TokenKind.KW_SELF_LOWER):
            tok = self._advance()
            return FnParam(span=tok.span, pattern=IdentPattern(tok.span, "self"), type_ann=None, is_self=True)
        if self._at(TokenKind.KW_MUT) and self._peek().kind == TokenKind.KW_SELF_LOWER:
            self._advance()
            tok = self._advance()
            return FnParam(
                span=start.merge(tok.span),
                pattern=IdentPattern(tok.span, "self", mutable=True),
                type_ann=None,
                is_self=True,
                is_mut_self=True,
            )
        if self._at(TokenKind.AND) and (
            self._peek().kind == TokenKind.KW_SELF_LOWER
            or (self._peek().kind == TokenKind.KW_MUT and self._peek(2).kind == TokenKind.KW_SELF_LOWER)
        ):
            self._advance()
            is_mut = bool(self._eat(TokenKind.KW_MUT))
            tok = self._advance()
            return FnParam(
                span=start.merge(tok.span),
                pattern=IdentPattern(tok.span, "self", mutable=is_mut),
                type_ann=None,
                is_self=True,
                is_mut_self=is_mut,
                is_ref_self=True,
            )

        pat = self._parse_pattern()
        self._expect(TokenKind.COLON, "':'")
        ty = self._parse_type()
        return FnParam(span=start.merge(ty.span), pattern=pat, type_ann=ty)

    def _parse_struct_def(self, is_pub: bool = False) -> StructDef:
        start = self._expect(TokenKind.KW_STRUCT).span
        name_tok = self._expect(TokenKind.IDENT, "struct name")
        generics = self._parse_generic_params()
        where_clause = self._parse_where_clause()
        if self._eat(TokenKind.SEMI):
            return StructDef(
                span=start.merge(self.tokens[self.pos - 1].span),
                is_pub=is_pub,
                name=name_tok.lexeme,
                generics=generics,
                is_unit_struct=True,
                where_clause=where_clause,
            )
        if self._eat(TokenKind.LPAREN):
            tuple_fields: List[TypeExpr] = []
            while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                self._eat(TokenKind.KW_PUB)
                tuple_fields.append(self._parse_type())
                if not self._eat(TokenKind.COMMA):
                    break
            end = self._expect(TokenKind.RPAREN, "')'").span
            self._eat(TokenKind.SEMI)
            return StructDef(
                span=start.merge(end),
                is_pub=is_pub,
                name=name_tok.lexeme,
                generics=generics,
                tuple_fields=tuple_fields,
                is_tuple_struct=True,
            )
        self._expect(TokenKind.LBRACE, "'{'")
        fields: List[StructField] = []
        while not self._at(TokenKind.RBRACE, TokenKind.EOF):
            f_start = self._cur().span
            f_pub = bool(self._eat(TokenKind.KW_PUB))
            f_name = self._expect(TokenKind.IDENT, "field name")
            self._expect(TokenKind.COLON, "':'")
            f_ty = self._parse_type()
            fields.append(StructField(span=f_start.merge(f_ty.span), name=f_name.lexeme, type_ann=f_ty, is_pub=f_pub))
            if not self._eat(TokenKind.COMMA):
                break
        end = self._expect(TokenKind.RBRACE, "'}'").span
        return StructDef(
            span=start.merge(end),
            is_pub=is_pub,
            name=name_tok.lexeme,
            generics=generics,
            fields=fields,
            where_clause=where_clause,
        )

    def _parse_enum_def(self, is_pub: bool = False) -> EnumDef:
        start = self._expect(TokenKind.KW_ENUM).span
        name_tok = self._expect(TokenKind.IDENT, "enum name")
        generics = self._parse_generic_params()
        where_clause = self._parse_where_clause()
        self._expect(TokenKind.LBRACE, "'{'")
        variants: List[EnumVariant] = []
        while not self._at(TokenKind.RBRACE, TokenKind.EOF):
            v_tok = self._expect(TokenKind.IDENT, "variant name")
            v_start = v_tok.span
            tuple_fields: List[TypeExpr] = []
            struct_fields: List[StructField] = []
            v_end = v_start
            if self._eat(TokenKind.LPAREN):
                while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                    tuple_fields.append(self._parse_type())
                    if not self._eat(TokenKind.COMMA):
                        break
                v_end = self._expect(TokenKind.RPAREN, "')'").span
            elif self._eat(TokenKind.LBRACE):
                while not self._at(TokenKind.RBRACE, TokenKind.EOF):
                    fs = self._cur().span
                    fn = self._expect(TokenKind.IDENT, "field name")
                    self._expect(TokenKind.COLON, "':'")
                    ft = self._parse_type()
                    struct_fields.append(StructField(span=fs.merge(ft.span), name=fn.lexeme, type_ann=ft))
                    if not self._eat(TokenKind.COMMA):
                        break
                v_end = self._expect(TokenKind.RBRACE, "'}'").span
            variants.append(
                EnumVariant(
                    span=v_start.merge(v_end),
                    name=v_tok.lexeme,
                    tuple_fields=tuple_fields,
                    struct_fields=struct_fields,
                )
            )
            if not self._eat(TokenKind.COMMA):
                break
        end = self._expect(TokenKind.RBRACE, "'}'").span
        return EnumDef(
            span=start.merge(end),
            is_pub=is_pub,
            name=name_tok.lexeme,
            generics=generics,
            variants=variants,
            where_clause=where_clause,
        )

    def _parse_trait_def(self, is_pub: bool = False) -> TraitDef:
        start = self._expect(TokenKind.KW_TRAIT).span
        name_tok = self._expect(TokenKind.IDENT, "trait name")
        generics = self._parse_generic_params()
        supertraits: List[TypeExpr] = []
        if self._eat(TokenKind.COLON):
            while not self._at(TokenKind.LBRACE, TokenKind.KW_WHERE, TokenKind.EOF):
                if self._at(TokenKind.LIFETIME):
                    self._advance()
                else:
                    supertraits.append(self._parse_type())
                if not self._eat(TokenKind.PLUS):
                    break
        where_clause = self._parse_where_clause()
        self._expect(TokenKind.LBRACE, "'{'")
        methods: List[FnDef] = []
        assoc_types: List[str] = []
        generic_assoc_types: List[str] = []
        assoc_consts: List[str] = []
        while not self._at(TokenKind.RBRACE, TokenKind.EOF):
            if self._at(TokenKind.KW_FN) or self._at(TokenKind.KW_ASYNC):
                methods.append(self._parse_fn_def(is_pub=True, allow_bodyless=True))
            elif self._eat(TokenKind.KW_TYPE):
                at_name = self._expect(TokenKind.IDENT, "associated type name").lexeme
                at_gen = self._parse_generic_params()
                self._expect(TokenKind.SEMI, "';'")
                assoc_types.append(at_name)
                if at_gen and (at_gen.lifetimes or at_gen.type_params):
                    generic_assoc_types.append(at_name)
            elif self._eat(TokenKind.KW_CONST):
                c_name = self._expect(TokenKind.IDENT, "associated constant name").lexeme
                self._expect(TokenKind.COLON, "':'")
                self._parse_type()
                if self._eat(TokenKind.EQ):
                    self._parse_expr()
                self._expect(TokenKind.SEMI, "';'")
                assoc_consts.append(c_name)
            else:
                self._advance()
        end = self._expect(TokenKind.RBRACE, "'}'").span
        return TraitDef(
            span=start.merge(end),
            is_pub=is_pub,
            name=name_tok.lexeme,
            generics=generics,
            supertraits=supertraits,
            where_clause=where_clause,
            methods=methods,
            associated_types=assoc_types,
            generic_associated_types=generic_assoc_types,
            associated_consts=assoc_consts,
        )

    def _parse_impl_block(self, is_pub: bool = False) -> ImplBlock:
        start = self._expect(TokenKind.KW_IMPL).span
        generics = self._parse_generic_params()
        first_ty = self._parse_type()
        trait_path: Optional[PathType] = None
        target_ty: TypeExpr = first_ty
        if self._eat(TokenKind.KW_FOR):
            if isinstance(first_ty, PathType):
                trait_path = first_ty
            target_ty = self._parse_type()
        where_clause = self._parse_where_clause()
        self._expect(TokenKind.LBRACE, "'{'")
        items: List[FnDef] = []
        assoc_types: Dict[str, TypeExpr] = {}
        while not self._at(TokenKind.RBRACE, TokenKind.EOF):
            self._skip_attributes()
            m_pub = bool(self._eat(TokenKind.KW_PUB))
            if self._at(TokenKind.KW_FN) or self._at(TokenKind.KW_ASYNC):
                items.append(self._parse_fn_def(is_pub=m_pub))
            elif self._eat(TokenKind.KW_TYPE):
                at_name = self._expect(TokenKind.IDENT, "associated type name").lexeme
                self._expect(TokenKind.EQ, "'='")
                at_ty = self._parse_type()
                self._expect(TokenKind.SEMI, "';'")
                assoc_types[at_name] = at_ty
            else:
                tok = self._cur()
                self.diagnostics.error(f"expected `fn` or `type` in impl block, found `{tok.lexeme}`", tok.span)
                self._advance()
        end = self._expect(TokenKind.RBRACE, "'}'").span
        return ImplBlock(
            span=start.merge(end),
            is_pub=is_pub,
            generics=generics,
            trait_path=trait_path,
            target_type=target_ty,
            where_clause=where_clause,
            items=items,
            associated_types=assoc_types,
        )

    def _parse_type_alias(self, is_pub: bool = False) -> TypeAlias:
        start = self._expect(TokenKind.KW_TYPE).span
        name_tok = self._expect(TokenKind.IDENT, "type alias name")
        generics = self._parse_generic_params()
        self._expect(TokenKind.EQ, "'='")
        target = self._parse_type()
        end = self._expect(TokenKind.SEMI, "';'").span
        return TypeAlias(span=start.merge(end), is_pub=is_pub, name=name_tok.lexeme, generics=generics, target=target)

    def _parse_const_def(self, is_pub: bool = False) -> ConstDef:
        start = self._expect(TokenKind.KW_CONST).span
        name_tok = self._expect(TokenKind.IDENT, "const name")
        self._expect(TokenKind.COLON, "':'")
        ty = self._parse_type()
        self._expect(TokenKind.EQ, "'='")
        val = self._parse_expr()
        end = self._expect(TokenKind.SEMI, "';'").span
        return ConstDef(span=start.merge(end), is_pub=is_pub, name=name_tok.lexeme, type_ann=ty, value=val)

    def _parse_mod_def(self, is_pub: bool = False) -> ModDef:
        start = self._expect(TokenKind.KW_MOD).span
        name_tok = self._expect(TokenKind.IDENT, "module name")
        if self._eat(TokenKind.SEMI):
            return ModDef(span=start.merge(self.tokens[self.pos - 1].span), is_pub=is_pub, name=name_tok.lexeme, items=None)
        self._expect(TokenKind.LBRACE, "'{'")
        items: List[Item] = []
        while not self._at(TokenKind.RBRACE, TokenKind.EOF):
            try:
                it = self._parse_item()
                if it is not None:
                    items.append(it)
            except ParseError:
                self._synchronize_item()
                if self._at(TokenKind.RBRACE):
                    break
        end = self._expect(TokenKind.RBRACE, "'}'").span
        return ModDef(span=start.merge(end), is_pub=is_pub, name=name_tok.lexeme, items=items)

    def _parse_use_decl(self, is_pub: bool = False) -> UseDecl:
        start = self._expect(TokenKind.KW_USE).span
        path: List[str] = []
        alias: Optional[str] = None
        glob = False
        group: List[str] = []

        while True:
            if self._at(TokenKind.IDENT, TokenKind.KW_SELF_LOWER, TokenKind.KW_SUPER, TokenKind.KW_CRATE):
                path.append(self._advance().lexeme)
            elif self._eat(TokenKind.STAR):
                glob = True
                break
            elif self._eat(TokenKind.LBRACE):
                while not self._at(TokenKind.RBRACE, TokenKind.EOF):
                    if self._at(TokenKind.IDENT, TokenKind.KW_SELF_LOWER):
                        group.append(self._advance().lexeme)
                    if not self._eat(TokenKind.COMMA):
                        break
                self._expect(TokenKind.RBRACE, "'}'")
                break
            else:
                break
            if not self._eat(TokenKind.COLON_COLON):
                break

        if self._eat(TokenKind.KW_AS):
            alias = self._expect(TokenKind.IDENT, "alias").lexeme
        end = self._expect(TokenKind.SEMI, "';'").span
        return UseDecl(span=start.merge(end), is_pub=is_pub, path=path, alias=alias, glob=glob, group=group)

    # === Types ===

    def _parse_type(self) -> TypeExpr:
        tok = self._cur()
        if self._eat(TokenKind.NOT):
            return NeverType(span=tok.span)
        if self._eat(TokenKind.AND):
            lt: Optional[str] = None
            if self._at(TokenKind.LIFETIME):
                lt = self._advance().lexeme
            mutable = bool(self._eat(TokenKind.KW_MUT))
            inner = self._parse_type()
            return RefType(span=tok.span.merge(inner.span), mutable=mutable, inner=inner, lifetime=lt)
        if self._eat(TokenKind.LPAREN):
            if self._eat(TokenKind.RPAREN):
                return UnitType(span=tok.span.merge(self.tokens[self.pos - 1].span))
            first = self._parse_type()
            if self._eat(TokenKind.COMMA):
                elems = [first]
                while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                    elems.append(self._parse_type())
                    if not self._eat(TokenKind.COMMA):
                        break
                end = self._expect(TokenKind.RPAREN, "')'").span
                return TupleType(span=tok.span.merge(end), elements=elems)
            self._expect(TokenKind.RPAREN, "')'")
            return first
        if self._eat(TokenKind.LBRACKET):
            elem = self._parse_type()
            if self._eat(TokenKind.SEMI):
                len_tok = self._expect(TokenKind.INT_LIT, "array length")
                end = self._expect(TokenKind.RBRACKET, "']'").span
                return ArrayType(span=tok.span.merge(end), element=elem, length=int(len_tok.value))  # type: ignore
            end = self._expect(TokenKind.RBRACKET, "']'").span
            return SliceType(span=tok.span.merge(end), element=elem)
        if self._at(TokenKind.IDENT) and self._cur().lexeme == "dyn":
            dyn_tok = self._advance()
            d_bounds: List[TypeExpr] = []
            d_lts: List[str] = []
            end_span = dyn_tok.span
            while True:
                if self._at(TokenKind.LIFETIME):
                    lt_tok = self._advance()
                    d_lts.append(lt_tok.lexeme)
                    end_span = lt_tok.span
                else:
                    b_ty = self._parse_type()
                    d_bounds.append(b_ty)
                    end_span = b_ty.span
                if not self._eat(TokenKind.PLUS):
                    break
            return DynTraitType(span=dyn_tok.span.merge(end_span), bounds=d_bounds, lifetimes=d_lts)
        if self._eat(TokenKind.KW_IMPL):
            bounds: List[TypeExpr] = []
            while True:
                if self._at(TokenKind.LIFETIME):
                    self._advance()
                else:
                    bounds.append(self._parse_type())
                if not self._eat(TokenKind.PLUS):
                    break
            end_span = bounds[-1].span if bounds else tok.span
            return ImplTraitType(span=tok.span.merge(end_span), bounds=bounds)
        if self._eat(TokenKind.KW_FN):
            self._expect(TokenKind.LPAREN, "'('")
            params: List[TypeExpr] = []
            while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                params.append(self._parse_type())
                if not self._eat(TokenKind.COMMA):
                    break
            end = self._expect(TokenKind.RPAREN, "')'").span
            ret: Optional[TypeExpr] = None
            if self._eat(TokenKind.ARROW):
                ret = self._parse_type()
                end = ret.span
            return FnType(span=tok.span.merge(end), params=params, ret_type=ret)

        # Path type: `i32`, `Vec<i32>`, `std::option::Option<T>`, `Self`, `Fn(A) -> B`
        segments: List[PathSegment] = []
        while True:
            if self._at(TokenKind.IDENT, TokenKind.KW_SELF_UPPER, TokenKind.KW_SELF_LOWER, TokenKind.KW_SUPER, TokenKind.KW_CRATE):
                seg_tok = self._advance()
                if seg_tok.lexeme in ("Fn", "FnMut", "FnOnce") and self._at(TokenKind.LPAREN):
                    self._advance()
                    fparams: List[TypeExpr] = []
                    while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                        fparams.append(self._parse_type())
                        if not self._eat(TokenKind.COMMA):
                            break
                    end = self._expect(TokenKind.RPAREN, "')'").span
                    fret: Optional[TypeExpr] = None
                    if self._eat(TokenKind.ARROW):
                        fret = self._parse_type()
                        end = fret.span
                    return FnTraitType(span=seg_tok.span.merge(end), trait_name=seg_tok.lexeme, params=fparams, ret_type=fret)
                g_args, lt_args, assoc_b = self._parse_type_generic_args()
                segments.append(PathSegment(span=seg_tok.span, name=seg_tok.lexeme, generic_args=g_args, lifetime_args=lt_args, assoc_bindings=assoc_b))
            else:
                self.diagnostics.error(f"expected type, found `{self._cur().lexeme}`", self._cur().span, code="E0412")
                raise ParseError()
            if not self._eat(TokenKind.COLON_COLON):
                break
        return PathType(span=segments[0].span.merge(segments[-1].span), segments=segments)

    def _parse_type_generic_args(self) -> Tuple[List[TypeExpr], List[str], List[Tuple[str, TypeExpr]]]:
        if not self._at(TokenKind.LT):
            return [], [], []
        self._advance()
        g_args: List[TypeExpr] = []
        lt_args: List[str] = []
        assoc_bindings: List[Tuple[str, TypeExpr]] = []
        while not self._at(TokenKind.GT, TokenKind.EOF):
            if self._at(TokenKind.LIFETIME):
                lt_args.append(self._advance().lexeme)
            elif self._at(TokenKind.IDENT) and self._peek(1).kind == TokenKind.EQ:
                aname = self._advance().lexeme
                self._advance()  # '='
                aty = self._parse_type()
                assoc_bindings.append((aname, aty))
            else:
                g_args.append(self._parse_type())
            if not self._eat(TokenKind.COMMA):
                break
        if self._at(TokenKind.SHR):
            tok = self._cur()
            self.tokens[self.pos] = Token(TokenKind.GT, ">", tok.span)
        else:
            self._expect(TokenKind.GT, "'>'")
        return g_args, lt_args, assoc_bindings

    # === Patterns ===

    def _parse_pattern(self) -> Pattern:
        first = self._parse_single_pattern()
        if self._at(TokenKind.OR):
            pats = [first]
            while self._eat(TokenKind.OR):
                pats.append(self._parse_single_pattern())
            return OrPattern(span=first.span.merge(pats[-1].span), patterns=pats)
        return first

    def _parse_single_pattern(self) -> Pattern:
        tok = self._cur()
        if self._eat(TokenKind.UNDERSCORE):
            return WildcardPattern(span=tok.span)
        if self._eat(TokenKind.AND):
            mutable = bool(self._eat(TokenKind.KW_MUT))
            inner = self._parse_single_pattern()
            return RefPattern(span=tok.span.merge(inner.span), mutable=mutable, inner=inner)
        if self._eat(TokenKind.LPAREN):
            if self._eat(TokenKind.RPAREN):
                return TuplePattern(span=tok.span.merge(self.tokens[self.pos - 1].span), elements=[])
            elems: List[Pattern] = []
            while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                elems.append(self._parse_pattern())
                if not self._eat(TokenKind.COMMA):
                    break
            end = self._expect(TokenKind.RPAREN, "')'").span
            return TuplePattern(span=tok.span.merge(end), elements=elems)

        # Literal or range pattern
        neg = False
        if self._at(TokenKind.MINUS) and self._peek().kind in (TokenKind.INT_LIT, TokenKind.FLOAT_LIT):
            self._advance()
            neg = True
        if self._at(TokenKind.INT_LIT, TokenKind.FLOAT_LIT, TokenKind.CHAR_LIT, TokenKind.STRING_LIT, TokenKind.KW_TRUE, TokenKind.KW_FALSE):
            lit = self._parse_literal_pattern(neg)
            if self._at(TokenKind.DOT_DOT, TokenKind.DOT_DOT_EQ):
                incl = bool(self._eat(TokenKind.DOT_DOT_EQ))
                if not incl:
                    self._eat(TokenKind.DOT_DOT)
                end_neg = bool(self._eat(TokenKind.MINUS))
                end_lit = self._parse_literal_pattern(end_neg)
                return RangePattern(span=lit.span.merge(end_lit.span), start=lit, end=end_lit, inclusive=incl)
            return lit

        # `mut x` or `ref x` or `x` or `Path::Variant(...)` or `Struct { ... }`
        by_ref = bool(self._eat(TokenKind.KW_REF))
        mutable = bool(self._eat(TokenKind.KW_MUT))
        if self._at(TokenKind.IDENT, TokenKind.KW_SELF_UPPER):
            first_id = self._advance()
            path = [first_id.lexeme]
            while self._eat(TokenKind.COLON_COLON):
                path.append(self._expect(TokenKind.IDENT, "identifier").lexeme)
            if self._eat(TokenKind.LPAREN):
                args: List[Pattern] = []
                while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                    args.append(self._parse_pattern())
                    if not self._eat(TokenKind.COMMA):
                        break
                end = self._expect(TokenKind.RPAREN, "')'").span
                return EnumPattern(span=tok.span.merge(end), path=path, args=args)
            if self._eat(TokenKind.LBRACE):
                s_fields: List[StructPatternField] = []
                has_rest = False
                while not self._at(TokenKind.RBRACE, TokenKind.EOF):
                    if self._eat(TokenKind.DOT_DOT):
                        has_rest = True
                        break
                    fn_tok = self._expect(TokenKind.IDENT, "field name")
                    f_pat: Optional[Pattern] = None
                    f_end = fn_tok.span
                    if self._eat(TokenKind.COLON):
                        f_pat = self._parse_pattern()
                        f_end = f_pat.span
                    s_fields.append(StructPatternField(span=fn_tok.span.merge(f_end), name=fn_tok.lexeme, pattern=f_pat))
                    if not self._eat(TokenKind.COMMA):
                        break
                end = self._expect(TokenKind.RBRACE, "'}'").span
                return StructPattern(span=tok.span.merge(end), path=path, fields=s_fields, has_rest=has_rest)
            if len(path) > 1:
                return EnumPattern(span=tok.span.merge(self.tokens[self.pos - 1].span), path=path, args=[])
            return IdentPattern(span=tok.span.merge(first_id.span), name=first_id.lexeme, mutable=mutable, by_ref=by_ref)

        self.diagnostics.error(f"expected pattern, found `{tok.lexeme}`", tok.span, code="E0400")
        raise ParseError()

    def _parse_literal_pattern(self, negated: bool = False) -> LiteralPattern:
        tok = self._advance()
        if tok.kind == TokenKind.INT_LIT:
            val = -int(tok.value) if negated else int(tok.value)  # type: ignore
            return LiteralPattern(span=tok.span, value=val, kind="int", negated=negated)
        if tok.kind == TokenKind.FLOAT_LIT:
            val_f = -float(tok.value) if negated else float(tok.value)  # type: ignore
            return LiteralPattern(span=tok.span, value=val_f, kind="float", negated=negated)
        if tok.kind == TokenKind.CHAR_LIT:
            return LiteralPattern(span=tok.span, value=tok.value, kind="char")
        if tok.kind == TokenKind.STRING_LIT:
            return LiteralPattern(span=tok.span, value=tok.value, kind="str")
        if tok.kind == TokenKind.KW_TRUE:
            return LiteralPattern(span=tok.span, value=True, kind="bool")
        if tok.kind == TokenKind.KW_FALSE:
            return LiteralPattern(span=tok.span, value=False, kind="bool")
        self.diagnostics.error(f"expected literal in pattern, found `{tok.lexeme}`", tok.span)
        raise ParseError()

    # === Blocks & Statements ===

    def _parse_block(self) -> BlockExpr:
        start = self._expect(TokenKind.LBRACE, "'{'").span
        stmts: List[Stmt] = []
        tail_expr: Optional[Expr] = None

        while not self._at(TokenKind.RBRACE, TokenKind.EOF):
            if self._at(TokenKind.SEMI):
                self._advance()
                continue
            if self._at(TokenKind.KW_LET):
                stmts.append(self._parse_let_stmt())
                continue
            if self._at(
                TokenKind.KW_FN,
                TokenKind.KW_STRUCT,
                TokenKind.KW_ENUM,
                TokenKind.KW_IMPL,
                TokenKind.KW_TRAIT,
                TokenKind.KW_TYPE,
                TokenKind.KW_CONST,
                TokenKind.KW_MOD,
                TokenKind.KW_USE,
            ):
                it = self._parse_item()
                if it is not None:
                    stmts.append(ItemStmt(span=it.span, item=it))
                continue

            expr = self._parse_expr(allow_struct_lit=True)
            if self._eat(TokenKind.SEMI):
                stmts.append(ExprStmt(span=expr.span, expr=expr, has_semi=True))
            elif self._at(TokenKind.RBRACE):
                tail_expr = expr
                break
            elif self._expr_ends_with_block(expr):
                # Control-flow block expressions like `if`, `while`, `for`, `loop`, `match`, `{ ... }`
                # don't require a trailing semicolon when used as statements.
                stmts.append(ExprStmt(span=expr.span, expr=expr, has_semi=False))
            else:
                self.diagnostics.error("expected `;` or `}`", self._cur().span, code="E0400")
                raise ParseError()

        end = self._expect(TokenKind.RBRACE, "'}'").span
        return BlockExpr(span=start.merge(end), stmts=stmts, tail_expr=tail_expr)

    @staticmethod
    def _expr_ends_with_block(expr: Expr) -> bool:
        return isinstance(expr, (BlockExpr, IfExpr, MatchExpr, LoopExpr, WhileExpr, ForExpr))

    def _parse_let_stmt(self) -> LetStmt:
        start = self._expect(TokenKind.KW_LET).span
        pat = self._parse_pattern()
        ty: Optional[TypeExpr] = None
        if self._eat(TokenKind.COLON):
            ty = self._parse_type()
        init: Optional[Expr] = None
        if self._eat(TokenKind.EQ):
            init = self._parse_expr(allow_struct_lit=True)
        end = self._expect(TokenKind.SEMI, "';'").span
        return LetStmt(span=start.merge(end), pattern=pat, type_ann=ty, init=init)

    # === Expressions (Pratt Parser) ===

    def _parse_expr(self, min_prec: int = 0, allow_struct_lit: bool = True) -> Expr:
        left = self._parse_prefix_expr(allow_struct_lit=allow_struct_lit)

        while True:
            tok = self._cur()
            # Postfix / infix operators
            if tok.kind == TokenKind.KW_AS and min_prec <= 11:
                self._advance()
                ty = self._parse_type()
                left = CastExpr(span=left.span.merge(ty.span), expr=left, target_type=ty)
                continue

            prec, right_assoc = self._infix_precedence(tok.kind)
            if prec < 0 or prec < min_prec:
                break

            op_tok = self._advance()
            # Range operators `..` and `..=` can be open-ended on the right (e.g. `1..`)
            if op_tok.kind in (TokenKind.DOT_DOT, TokenKind.DOT_DOT_EQ):
                incl = op_tok.kind == TokenKind.DOT_DOT_EQ
                if self._at(TokenKind.RBRACE, TokenKind.RPAREN, TokenKind.RBRACKET, TokenKind.COMMA, TokenKind.SEMI, TokenKind.LBRACE):
                    left = RangeExpr(span=left.span.merge(op_tok.span), start=left, end=None, inclusive=incl)
                else:
                    right = self._parse_expr(prec + 1, allow_struct_lit=allow_struct_lit)
                    left = RangeExpr(span=left.span.merge(right.span), start=left, end=right, inclusive=incl)
                continue

            next_min = prec if right_assoc else prec + 1
            right = self._parse_expr(next_min, allow_struct_lit=allow_struct_lit)

            if op_tok.kind == TokenKind.EQ:
                left = AssignExpr(span=left.span.merge(right.span), target=left, value=right)
            elif op_tok.kind in (
                TokenKind.PLUS_EQ,
                TokenKind.MINUS_EQ,
                TokenKind.STAR_EQ,
                TokenKind.SLASH_EQ,
                TokenKind.PERCENT_EQ,
                TokenKind.CARET_EQ,
                TokenKind.AND_EQ,
                TokenKind.OR_EQ,
                TokenKind.SHL_EQ,
                TokenKind.SHR_EQ,
            ):
                left = CompoundAssignExpr(span=left.span.merge(right.span), op=op_tok.lexeme, target=left, value=right)
            else:
                left = BinaryExpr(span=left.span.merge(right.span), op=op_tok.lexeme, left=left, right=right)

        return left

    @staticmethod
    def _infix_precedence(kind: TokenKind) -> Tuple[int, bool]:
        # Returns (precedence, right_associative)
        if kind in (
            TokenKind.EQ,
            TokenKind.PLUS_EQ,
            TokenKind.MINUS_EQ,
            TokenKind.STAR_EQ,
            TokenKind.SLASH_EQ,
            TokenKind.PERCENT_EQ,
            TokenKind.CARET_EQ,
            TokenKind.AND_EQ,
            TokenKind.OR_EQ,
            TokenKind.SHL_EQ,
            TokenKind.SHR_EQ,
        ):
            return (1, True)
        if kind in (TokenKind.DOT_DOT, TokenKind.DOT_DOT_EQ):
            return (2, False)
        if kind == TokenKind.OR_OR:
            return (3, False)
        if kind == TokenKind.AND_AND:
            return (4, False)
        if kind in (TokenKind.EQ_EQ, TokenKind.NE, TokenKind.LT, TokenKind.GT, TokenKind.LE, TokenKind.GE):
            return (5, False)
        if kind == TokenKind.OR:
            return (6, False)
        if kind == TokenKind.CARET:
            return (7, False)
        if kind == TokenKind.AND:
            return (8, False)
        if kind in (TokenKind.SHL, TokenKind.SHR):
            return (9, False)
        if kind in (TokenKind.PLUS, TokenKind.MINUS):
            return (10, False)
        if kind in (TokenKind.STAR, TokenKind.SLASH, TokenKind.PERCENT):
            return (11, False)
        return (-1, False)

    def _parse_prefix_expr(self, allow_struct_lit: bool = True) -> Expr:
        tok = self._cur()
        if self._eat(TokenKind.MINUS):
            operand = self._parse_prefix_expr(allow_struct_lit=allow_struct_lit)
            return UnaryExpr(span=tok.span.merge(operand.span), op="-", operand=operand)
        if self._eat(TokenKind.NOT):
            operand = self._parse_prefix_expr(allow_struct_lit=allow_struct_lit)
            return UnaryExpr(span=tok.span.merge(operand.span), op="!", operand=operand)
        if self._eat(TokenKind.STAR):
            operand = self._parse_prefix_expr(allow_struct_lit=allow_struct_lit)
            return DerefExpr(span=tok.span.merge(operand.span), operand=operand)
        if self._eat(TokenKind.AND):
            mutable = bool(self._eat(TokenKind.KW_MUT))
            operand = self._parse_prefix_expr(allow_struct_lit=allow_struct_lit)
            return RefExpr(span=tok.span.merge(operand.span), mutable=mutable, operand=operand)
        if self._eat(TokenKind.DOT_DOT):
            if self._at(TokenKind.RBRACE, TokenKind.RPAREN, TokenKind.RBRACKET, TokenKind.COMMA, TokenKind.SEMI):
                return RangeExpr(span=tok.span, start=None, end=None, inclusive=False)
            end_expr = self._parse_expr(3, allow_struct_lit=allow_struct_lit)
            return RangeExpr(span=tok.span.merge(end_expr.span), start=None, end=end_expr, inclusive=False)

        expr = self._parse_primary_expr(allow_struct_lit=allow_struct_lit)
        return self._parse_postfix_expr(expr)

    def _parse_postfix_expr(self, expr: Expr) -> Expr:
        while True:
            if self._eat(TokenKind.LPAREN):
                args: List[Expr] = []
                while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                    args.append(self._parse_expr(allow_struct_lit=True))
                    if not self._eat(TokenKind.COMMA):
                        break
                end = self._expect(TokenKind.RPAREN, "')'").span
                expr = CallExpr(span=expr.span.merge(end), callee=expr, args=args)
            elif self._eat(TokenKind.DOT):
                if self._eat(TokenKind.KW_AWAIT):
                    expr = AwaitExpr(span=expr.span.merge(self.tokens[self.pos - 1].span), expr=expr)
                elif self._at(TokenKind.INT_LIT):
                    idx_tok = self._advance()
                    expr = FieldExpr(span=expr.span.merge(idx_tok.span), receiver=expr, field_name=idx_tok.lexeme)
                else:
                    name_tok = self._expect(TokenKind.IDENT, "field or method name")
                    turbofish: List[TypeExpr] = []
                    if self._at(TokenKind.COLON_COLON) and self._peek().kind == TokenKind.LT:
                        self._advance()  # ::
                        turbofish, _ = self._parse_type_generic_args()
                    if self._eat(TokenKind.LPAREN):
                        args = []
                        while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                            args.append(self._parse_expr(allow_struct_lit=True))
                            if not self._eat(TokenKind.COMMA):
                                break
                        end = self._expect(TokenKind.RPAREN, "')'").span
                        expr = MethodCallExpr(
                            span=expr.span.merge(end),
                            receiver=expr,
                            method=name_tok.lexeme,
                            turbofish=turbofish,
                            args=args,
                        )
                    else:
                        expr = FieldExpr(span=expr.span.merge(name_tok.span), receiver=expr, field_name=name_tok.lexeme)
            elif self._eat(TokenKind.LBRACKET):
                index_expr = self._parse_expr(allow_struct_lit=True)
                end = self._expect(TokenKind.RBRACKET, "']'").span
                expr = IndexExpr(span=expr.span.merge(end), receiver=expr, index=index_expr)
            elif self._eat(TokenKind.QUESTION):
                expr = TryExpr(span=expr.span.merge(self.tokens[self.pos - 1].span), expr=expr)
            else:
                break
        return expr

    def _parse_primary_expr(self, allow_struct_lit: bool = True) -> Expr:
        tok = self._cur()

        # Literals
        if self._eat(TokenKind.INT_LIT):
            return LiteralExpr(span=tok.span, value=tok.value, kind="int", suffix=tok.suffix)
        if self._eat(TokenKind.FLOAT_LIT):
            return LiteralExpr(span=tok.span, value=tok.value, kind="float", suffix=tok.suffix)
        if self._eat(TokenKind.CHAR_LIT):
            return LiteralExpr(span=tok.span, value=tok.value, kind="char")
        if self._eat(TokenKind.STRING_LIT):
            return LiteralExpr(span=tok.span, value=tok.value, kind="str")
        if self._eat(TokenKind.BYTE_STRING_LIT):
            return LiteralExpr(span=tok.span, value=tok.value, kind="byte_str")
        if self._eat(TokenKind.KW_TRUE):
            return LiteralExpr(span=tok.span, value=True, kind="bool")
        if self._eat(TokenKind.KW_FALSE):
            return LiteralExpr(span=tok.span, value=False, kind="bool")

        # Async block
        if self._eat(TokenKind.KW_ASYNC):
            is_move = bool(self._eat(TokenKind.KW_MOVE))
            blk = self._parse_block()
            return AsyncBlockExpr(span=tok.span.merge(blk.span), body=blk, is_move=is_move)

        # Control flow
        if self._at(TokenKind.LBRACE):
            return self._parse_block()
        if self._at(TokenKind.KW_IF):
            return self._parse_if_expr()
        if self._at(TokenKind.KW_MATCH):
            return self._parse_match_expr()
        if self._at(TokenKind.KW_LOOP):
            return self._parse_loop_expr()
        if self._at(TokenKind.KW_WHILE):
            return self._parse_while_expr()
        if self._at(TokenKind.KW_FOR):
            return self._parse_for_expr()
        if self._eat(TokenKind.KW_BREAK):
            val: Optional[Expr] = None
            if not self._at(TokenKind.SEMI, TokenKind.RBRACE, TokenKind.COMMA):
                val = self._parse_expr(allow_struct_lit=allow_struct_lit)
            end = val.span if val else tok.span
            return BreakExpr(span=tok.span.merge(end), value=val)
        if self._eat(TokenKind.KW_CONTINUE):
            return ContinueExpr(span=tok.span)
        if self._eat(TokenKind.KW_RETURN):
            val_r: Optional[Expr] = None
            if not self._at(TokenKind.SEMI, TokenKind.RBRACE, TokenKind.COMMA, TokenKind.RPAREN):
                val_r = self._parse_expr(allow_struct_lit=allow_struct_lit)
            end = val_r.span if val_r else tok.span
            return ReturnExpr(span=tok.span.merge(end), value=val_r)

        # Closures: `|a, b| ...`, `|| ...`, `move |a| ...`
        if self._at(TokenKind.OR, TokenKind.OR_OR, TokenKind.KW_MOVE):
            return self._parse_closure_expr(allow_struct_lit=allow_struct_lit)

        # Parenthesized or Tuple
        if self._eat(TokenKind.LPAREN):
            if self._eat(TokenKind.RPAREN):
                return TupleExpr(span=tok.span.merge(self.tokens[self.pos - 1].span), elements=[])
            first = self._parse_expr(allow_struct_lit=True)
            if self._eat(TokenKind.COMMA):
                elems = [first]
                while not self._at(TokenKind.RPAREN, TokenKind.EOF):
                    elems.append(self._parse_expr(allow_struct_lit=True))
                    if not self._eat(TokenKind.COMMA):
                        break
                end = self._expect(TokenKind.RPAREN, "')'").span
                return TupleExpr(span=tok.span.merge(end), elements=elems)
            self._expect(TokenKind.RPAREN, "')'")
            return first

        # Array literal `[1, 2, 3]` or `[0; 10]`
        if self._eat(TokenKind.LBRACKET):
            if self._eat(TokenKind.RBRACKET):
                return ArrayExpr(span=tok.span.merge(self.tokens[self.pos - 1].span), elements=[])
            first = self._parse_expr(allow_struct_lit=True)
            if self._eat(TokenKind.SEMI):
                count = self._parse_expr(allow_struct_lit=True)
                end = self._expect(TokenKind.RBRACKET, "']'").span
                return RepeatArrayExpr(span=tok.span.merge(end), value=first, count=count)
            elems_a = [first]
            while self._eat(TokenKind.COMMA):
                if self._at(TokenKind.RBRACKET):
                    break
                elems_a.append(self._parse_expr(allow_struct_lit=True))
            end = self._expect(TokenKind.RBRACKET, "']'").span
            return ArrayExpr(span=tok.span.merge(end), elements=elems_a)

        # Identifiers, Paths, Macros, Struct literals
        if self._at(
            TokenKind.IDENT,
            TokenKind.KW_SELF_LOWER,
            TokenKind.KW_SELF_UPPER,
            TokenKind.KW_SUPER,
            TokenKind.KW_CRATE,
        ):
            first_tok = self._advance()
            # Check macro call `name!(...)` or `name![...]`
            if self._at(TokenKind.NOT) and self._peek().kind in (TokenKind.LPAREN, TokenKind.LBRACKET, TokenKind.LBRACE):
                return self._parse_macro_call(first_tok)

            segments = [PathSegment(span=first_tok.span, name=first_tok.lexeme)]
            while self._at(TokenKind.COLON_COLON):
                self._advance()
                if self._at(TokenKind.LT):
                    g_args, lt_args = self._parse_type_generic_args()
                    segments[-1].generic_args = g_args
                    segments[-1].lifetime_args = lt_args
                    break
                seg_tok = self._expect(TokenKind.IDENT, "path segment")
                g_args = []
                lt_args = []
                if self._at(TokenKind.COLON_COLON) and self._peek().kind == TokenKind.LT:
                    self._advance()
                    g_args, lt_args = self._parse_type_generic_args()
                segments.append(PathSegment(span=seg_tok.span, name=seg_tok.lexeme, generic_args=g_args, lifetime_args=lt_args))

            # Struct literal `Point { x: 1, y: 2 }`
            if allow_struct_lit and self._at(TokenKind.LBRACE):
                return self._parse_struct_init([s.name for s in segments], first_tok.span)

            if len(segments) == 1 and not segments[0].generic_args:
                return IdentExpr(span=first_tok.span, name=first_tok.lexeme)
            return PathExpr(span=first_tok.span.merge(segments[-1].span), segments=segments)

        self.diagnostics.error(f"expected expression, found `{tok.lexeme or 'EOF'}`", tok.span, code="E0400")
        raise ParseError()

    def _parse_macro_call(self, name_tok: Token) -> MacroCallExpr:
        self._advance()  # '!'
        open_tok = self._advance()
        close_kind = {
            TokenKind.LPAREN: TokenKind.RPAREN,
            TokenKind.LBRACKET: TokenKind.RBRACKET,
            TokenKind.LBRACE: TokenKind.RBRACE,
        }[open_tok.kind]
        args: List[Expr] = []
        while not self._at(close_kind, TokenKind.EOF):
            args.append(self._parse_expr(allow_struct_lit=True))
            if not self._eat(TokenKind.COMMA):
                break
        end = self._expect(close_kind).span
        return MacroCallExpr(span=name_tok.span.merge(end), name=name_tok.lexeme, args=args)

    def _parse_struct_init(self, path: List[str], start_span: Span) -> StructInitExpr:
        self._expect(TokenKind.LBRACE, "'{'")
        fields: List[StructInitField] = []
        rest: Optional[Expr] = None
        while not self._at(TokenKind.RBRACE, TokenKind.EOF):
            if self._eat(TokenKind.DOT_DOT):
                rest = self._parse_expr(allow_struct_lit=True)
                break
            f_tok = self._expect(TokenKind.IDENT, "field name")
            val: Optional[Expr] = None
            f_end = f_tok.span
            if self._eat(TokenKind.COLON):
                val = self._parse_expr(allow_struct_lit=True)
                f_end = val.span
            fields.append(StructInitField(span=f_tok.span.merge(f_end), name=f_tok.lexeme, value=val))
            if not self._eat(TokenKind.COMMA):
                break
        end = self._expect(TokenKind.RBRACE, "'}'").span
        return StructInitExpr(span=start_span.merge(end), path=path, fields=fields, rest=rest)

    def _parse_if_expr(self) -> Expr:
        start = self._expect(TokenKind.KW_IF).span
        if self._eat(TokenKind.KW_LET):
            pat = self._parse_pattern()
            self._expect(TokenKind.EQ, "'='")
            scrut = self._parse_expr(allow_struct_lit=False)
            then_blk = self._parse_block()
            end = then_blk.span
            else_arm_body: Expr = BlockExpr(span=then_blk.span, stmts=[], tail_expr=None)
            if self._eat(TokenKind.KW_ELSE):
                if self._at(TokenKind.KW_IF):
                    else_arm_body = self._parse_if_expr()
                else:
                    else_arm_body = self._parse_block()
                end = else_arm_body.span
            arms = [
                MatchArm(span=pat.span.merge(then_blk.span), pattern=pat, guard=None, body=then_blk),
                MatchArm(span=end, pattern=WildcardPattern(span=end), guard=None, body=else_arm_body),
            ]
            return MatchExpr(span=start.merge(end), scrutinee=scrut, arms=arms)
        cond = self._parse_expr(allow_struct_lit=False)
        then_blk = self._parse_block()
        else_br: Optional[BlockExpr | IfExpr] = None
        end = then_blk.span
        if self._eat(TokenKind.KW_ELSE):
            if self._at(TokenKind.KW_IF):
                else_br = self._parse_if_expr()
            else:
                else_br = self._parse_block()
            end = else_br.span
        return IfExpr(span=start.merge(end), condition=cond, then_block=then_blk, else_branch=else_br)

    def _parse_match_expr(self) -> MatchExpr:
        start = self._expect(TokenKind.KW_MATCH).span
        scrutinee = self._parse_expr(allow_struct_lit=False)
        self._expect(TokenKind.LBRACE, "'{'")
        arms: List[MatchArm] = []
        while not self._at(TokenKind.RBRACE, TokenKind.EOF):
            pat = self._parse_pattern()
            guard: Optional[Expr] = None
            if self._eat(TokenKind.KW_IF):
                guard = self._parse_expr(allow_struct_lit=True)
            self._expect(TokenKind.FAT_ARROW, "'=>'")
            body = self._parse_expr(allow_struct_lit=True)
            arms.append(MatchArm(span=pat.span.merge(body.span), pattern=pat, guard=guard, body=body))
            if self._eat(TokenKind.COMMA):
                continue
            if not self._expr_ends_with_block(body) and not self._at(TokenKind.RBRACE):
                self._expect(TokenKind.COMMA, "','")
        end = self._expect(TokenKind.RBRACE, "'}'").span
        return MatchExpr(span=start.merge(end), scrutinee=scrutinee, arms=arms)

    def _parse_loop_expr(self) -> LoopExpr:
        start = self._expect(TokenKind.KW_LOOP).span
        body = self._parse_block()
        return LoopExpr(span=start.merge(body.span), body=body)

    def _parse_while_expr(self) -> Expr:
        start = self._expect(TokenKind.KW_WHILE).span
        if self._eat(TokenKind.KW_LET):
            pat = self._parse_pattern()
            self._expect(TokenKind.EQ, "'='")
            scrut = self._parse_expr(allow_struct_lit=False)
            body = self._parse_block()
            brk = BreakExpr(span=body.span, value=None)
            arms = [
                MatchArm(span=pat.span.merge(body.span), pattern=pat, guard=None, body=body),
                MatchArm(span=body.span, pattern=WildcardPattern(span=body.span), guard=None, body=brk),
            ]
            m_expr = MatchExpr(span=start.merge(body.span), scrutinee=scrut, arms=arms)
            loop_blk = BlockExpr(span=m_expr.span, stmts=[], tail_expr=m_expr)
            return LoopExpr(span=start.merge(body.span), body=loop_blk)
        cond = self._parse_expr(allow_struct_lit=False)
        body = self._parse_block()
        return WhileExpr(span=start.merge(body.span), condition=cond, body=body)

    def _parse_for_expr(self) -> ForExpr:
        start = self._expect(TokenKind.KW_FOR).span
        pat = self._parse_pattern()
        self._expect(TokenKind.KW_IN, "'in'")
        iterable = self._parse_expr(allow_struct_lit=False)
        body = self._parse_block()
        return ForExpr(span=start.merge(body.span), pattern=pat, iterable=iterable, body=body)

    def _parse_closure_expr(self, allow_struct_lit: bool = True) -> ClosureExpr:
        start = self._cur().span
        is_move = bool(self._eat(TokenKind.KW_MOVE))
        params: List[ClosureParam] = []
        if self._eat(TokenKind.OR_OR):
            pass
        else:
            self._expect(TokenKind.OR, "'|'")
            while not self._at(TokenKind.OR, TokenKind.EOF):
                p_pat = self._parse_single_pattern()
                p_ty: Optional[TypeExpr] = None
                p_end = p_pat.span
                if self._eat(TokenKind.COLON):
                    p_ty = self._parse_type()
                    p_end = p_ty.span
                params.append(ClosureParam(span=p_pat.span.merge(p_end), pattern=p_pat, type_ann=p_ty))
                if not self._eat(TokenKind.COMMA):
                    break
            self._expect(TokenKind.OR, "'|'")
        ret_ty: Optional[TypeExpr] = None
        if self._eat(TokenKind.ARROW):
            ret_ty = self._parse_type()
        body = self._parse_expr(allow_struct_lit=allow_struct_lit)
        return ClosureExpr(
            span=start.merge(body.span),
            params=params,
            ret_type=ret_ty,
            body=body,
            is_move=is_move,
        )
