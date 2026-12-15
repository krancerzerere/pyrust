"""Abstract Syntax Tree (AST) node definitions for py-rust."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

from .diagnostics import Span


# === Base ===

@dataclass
class ASTNode:
    span: Span


# === Generics & Lifetimes ===

@dataclass
class LifetimeParam(ASTNode):
    name: str  # e.g. "'a"
    bounds: List[str] = field(default_factory=list)


@dataclass
class TypeParam(ASTNode):
    name: str
    bounds: List["TypeExpr"] = field(default_factory=list)


@dataclass
class WherePredicate(ASTNode):
    is_lifetime: bool
    subject: str
    bounds: List["TypeExpr"] = field(default_factory=list)
    lifetime_bounds: List[str] = field(default_factory=list)


@dataclass
class GenericParams(ASTNode):
    lifetimes: List[LifetimeParam] = field(default_factory=list)
    type_params: List[TypeParam] = field(default_factory=list)


# === Type Expressions ===

@dataclass
class TypeExpr(ASTNode):
    pass


@dataclass
class PathSegment(ASTNode):
    name: str
    generic_args: List[TypeExpr] = field(default_factory=list)
    lifetime_args: List[str] = field(default_factory=list)
    assoc_bindings: List[Tuple[str, TypeExpr]] = field(default_factory=list)


@dataclass
class PathType(TypeExpr):
    segments: List[PathSegment] = field(default_factory=list)


@dataclass
class RefType(TypeExpr):
    mutable: bool
    inner: TypeExpr
    lifetime: Optional[str] = None


@dataclass
class TupleType(TypeExpr):
    elements: List[TypeExpr] = field(default_factory=list)


@dataclass
class ArrayType(TypeExpr):
    element: TypeExpr
    length: int


@dataclass
class SliceType(TypeExpr):
    element: TypeExpr


@dataclass
class FnType(TypeExpr):
    params: List[TypeExpr] = field(default_factory=list)
    ret_type: Optional[TypeExpr] = None


@dataclass
class FnTraitType(TypeExpr):
    trait_name: str  # "Fn", "FnMut", "FnOnce"
    params: List[TypeExpr] = field(default_factory=list)
    ret_type: Optional[TypeExpr] = None


@dataclass
class ImplTraitType(TypeExpr):
    bounds: List[TypeExpr] = field(default_factory=list)


@dataclass
class DynTraitType(TypeExpr):
    bounds: List[TypeExpr] = field(default_factory=list)
    lifetimes: List[str] = field(default_factory=list)


@dataclass
class UnitType(TypeExpr):
    pass


@dataclass
class NeverType(TypeExpr):
    pass


# === Patterns ===

@dataclass
class Pattern(ASTNode):
    pass


@dataclass
class WildcardPattern(Pattern):
    pass


@dataclass
class IdentPattern(Pattern):
    name: str
    mutable: bool = False
    by_ref: bool = False


@dataclass
class LiteralPattern(Pattern):
    value: object
    kind: str  # "int", "float", "bool", "char", "str"
    negated: bool = False


@dataclass
class TuplePattern(Pattern):
    elements: List[Pattern] = field(default_factory=list)


@dataclass
class StructPatternField(ASTNode):
    name: str
    pattern: Optional[Pattern] = None  # None means shorthand `x`


@dataclass
class StructPattern(Pattern):
    path: List[str]
    fields: List[StructPatternField] = field(default_factory=list)
    has_rest: bool = False


@dataclass
class EnumPattern(Pattern):
    path: List[str]
    args: List[Pattern] = field(default_factory=list)


@dataclass
class RefPattern(Pattern):
    mutable: bool
    inner: Pattern


@dataclass
class RangePattern(Pattern):
    start: Optional[LiteralPattern]
    end: Optional[LiteralPattern]
    inclusive: bool = False


@dataclass
class OrPattern(Pattern):
    patterns: List[Pattern] = field(default_factory=list)


# === Expressions ===

@dataclass
class Expr(ASTNode):
    pass


@dataclass
class LiteralExpr(Expr):
    value: object
    kind: str  # "int", "float", "bool", "char", "str", "byte_str"
    suffix: Optional[str] = None


@dataclass
class IdentExpr(Expr):
    name: str


@dataclass
class PathExpr(Expr):
    segments: List[PathSegment] = field(default_factory=list)


@dataclass
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass
class UnaryExpr(Expr):
    op: str  # "-", "!"
    operand: Expr


@dataclass
class RefExpr(Expr):
    mutable: bool
    operand: Expr


@dataclass
class DerefExpr(Expr):
    operand: Expr


@dataclass
class AssignExpr(Expr):
    target: Expr
    value: Expr


@dataclass
class CompoundAssignExpr(Expr):
    op: str  # "+=", "-=", etc.
    target: Expr
    value: Expr


@dataclass
class CastExpr(Expr):
    expr: Expr
    target_type: TypeExpr


@dataclass
class BlockExpr(Expr):
    stmts: List["Stmt"] = field(default_factory=list)
    tail_expr: Optional[Expr] = None


@dataclass
class IfExpr(Expr):
    condition: Expr
    then_block: BlockExpr
    else_branch: Optional[Union[BlockExpr, "IfExpr"]] = None


@dataclass
class MatchArm(ASTNode):
    pattern: Pattern
    guard: Optional[Expr]
    body: Expr


@dataclass
class MatchExpr(Expr):
    scrutinee: Expr
    arms: List[MatchArm] = field(default_factory=list)


@dataclass
class LoopExpr(Expr):
    body: BlockExpr


@dataclass
class WhileExpr(Expr):
    condition: Expr
    body: BlockExpr


@dataclass
class ForExpr(Expr):
    pattern: Pattern
    iterable: Expr
    body: BlockExpr


@dataclass
class BreakExpr(Expr):
    value: Optional[Expr] = None


@dataclass
class ContinueExpr(Expr):
    pass


@dataclass
class ReturnExpr(Expr):
    value: Optional[Expr] = None


@dataclass
class CallExpr(Expr):
    callee: Expr
    args: List[Expr] = field(default_factory=list)


@dataclass
class MethodCallExpr(Expr):
    receiver: Expr
    method: str
    turbofish: List[TypeExpr] = field(default_factory=list)
    args: List[Expr] = field(default_factory=list)


@dataclass
class FieldExpr(Expr):
    receiver: Expr
    field_name: str  # can be "0" for tuple index


@dataclass
class IndexExpr(Expr):
    receiver: Expr
    index: Expr


@dataclass
class TupleExpr(Expr):
    elements: List[Expr] = field(default_factory=list)


@dataclass
class ArrayExpr(Expr):
    elements: List[Expr] = field(default_factory=list)


@dataclass
class RepeatArrayExpr(Expr):
    value: Expr
    count: Expr


@dataclass
class StructInitField(ASTNode):
    name: str
    value: Optional[Expr] = None  # None means shorthand `x`


@dataclass
class StructInitExpr(Expr):
    path: List[str]
    fields: List[StructInitField] = field(default_factory=list)
    rest: Optional[Expr] = None


@dataclass
class RangeExpr(Expr):
    start: Optional[Expr]
    end: Optional[Expr]
    inclusive: bool = False


@dataclass
class ClosureParam(ASTNode):
    pattern: Pattern
    type_ann: Optional[TypeExpr] = None


@dataclass
class ClosureExpr(Expr):
    params: List[ClosureParam] = field(default_factory=list)
    ret_type: Optional[TypeExpr] = None
    body: Expr = field(default=None)  # type: ignore
    is_move: bool = False



@dataclass
class AsyncBlockExpr(Expr):
    body: BlockExpr = field(default_factory=lambda: BlockExpr(span=Span.dummy()))
    is_move: bool = False


@dataclass
class AwaitExpr(Expr):
    expr: Expr = field(default_factory=lambda: LiteralExpr(span=Span.dummy(), value=None, kind="unit"))

@dataclass
class TryExpr(Expr):
    expr: Expr


@dataclass
class MacroCallExpr(Expr):
    name: str
    args: List[Expr] = field(default_factory=list)
    raw_tokens: List[str] = field(default_factory=list)


# === Statements ===

@dataclass
class Stmt(ASTNode):
    pass


@dataclass
class LetStmt(Stmt):
    pattern: Pattern
    type_ann: Optional[TypeExpr] = None
    init: Optional[Expr] = None


@dataclass
class ExprStmt(Stmt):
    expr: Expr
    has_semi: bool = True


@dataclass
class ItemStmt(Stmt):
    item: "Item"


# === Items ===

@dataclass
class Item(ASTNode):
    is_pub: bool = False


@dataclass
class FnParam(ASTNode):
    pattern: Pattern
    type_ann: Optional[TypeExpr]  # None only for self/&self/&mut self
    is_self: bool = False
    is_mut_self: bool = False
    is_ref_self: bool = False


@dataclass
class FnDef(Item):
    name: str = ""
    generics: Optional[GenericParams] = None
    params: List[FnParam] = field(default_factory=list)
    ret_type: Optional[TypeExpr] = None
    where_clause: List[WherePredicate] = field(default_factory=list)
    body: Optional[BlockExpr] = None  # None for trait method signatures without default
    is_async: bool = False
    attributes: List[str] = field(default_factory=list)


@dataclass
class StructField(ASTNode):
    name: str
    type_ann: TypeExpr
    is_pub: bool = False


@dataclass
class StructDef(Item):
    name: str = ""
    generics: Optional[GenericParams] = None
    fields: List[StructField] = field(default_factory=list)
    tuple_fields: List[TypeExpr] = field(default_factory=list)
    is_tuple_struct: bool = False
    is_unit_struct: bool = False
    where_clause: List[WherePredicate] = field(default_factory=list)


@dataclass
class EnumVariant(ASTNode):
    name: str
    tuple_fields: List[TypeExpr] = field(default_factory=list)
    struct_fields: List[StructField] = field(default_factory=list)


@dataclass
class EnumDef(Item):
    name: str = ""
    generics: Optional[GenericParams] = None
    variants: List[EnumVariant] = field(default_factory=list)
    where_clause: List[WherePredicate] = field(default_factory=list)


@dataclass
class TraitDef(Item):
    name: str = ""
    generics: Optional[GenericParams] = None
    supertraits: List[TypeExpr] = field(default_factory=list)
    where_clause: List[WherePredicate] = field(default_factory=list)
    methods: List[FnDef] = field(default_factory=list)
    associated_types: List[str] = field(default_factory=list)
    generic_associated_types: List[str] = field(default_factory=list)
    associated_consts: List[str] = field(default_factory=list)


@dataclass
class ImplBlock(Item):
    generics: Optional[GenericParams] = None
    trait_path: Optional[PathType] = None
    target_type: TypeExpr = field(default=None)  # type: ignore
    where_clause: List[WherePredicate] = field(default_factory=list)
    items: List[FnDef] = field(default_factory=list)
    associated_types: Dict[str, TypeExpr] = field(default_factory=dict)


@dataclass
class TypeAlias(Item):
    name: str = ""
    generics: Optional[GenericParams] = None
    target: TypeExpr = field(default=None)  # type: ignore


@dataclass
class ConstDef(Item):
    name: str = ""
    type_ann: TypeExpr = field(default=None)  # type: ignore
    value: Expr = field(default=None)  # type: ignore


@dataclass
class ModDef(Item):
    name: str = ""
    items: Optional[List[Item]] = None  # None if external `mod foo;`


@dataclass
class UseDecl(Item):
    path: List[str] = field(default_factory=list)
    alias: Optional[str] = None
    glob: bool = False
    group: List[str] = field(default_factory=list)


@dataclass
class Crate(ASTNode):
    items: List[Item] = field(default_factory=list)
