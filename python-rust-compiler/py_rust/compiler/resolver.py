"""Name resolution and semantic analysis for py-rust."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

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
    CompoundAssignExpr,
    ConstDef,
    ContinueExpr,
    Crate,
    DerefExpr,
    EnumDef,
    EnumPattern,
    Expr,
    ExprStmt,
    FieldExpr,
    FnDef,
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
    LoopExpr,
    MacroCallExpr,
    MatchExpr,
    MethodCallExpr,
    ModDef,
    OrPattern,
    PathExpr,
    PathType,
    Pattern,
    RangeExpr,
    RefExpr,
    RefPattern,
    RefType,
    RepeatArrayExpr,
    ReturnExpr,
    SliceType,
    StructDef,
    StructInitExpr,
    StructPattern,
    TraitDef,
    TryExpr,
    TupleExpr,
    TuplePattern,
    TupleType,
    TypeAlias,
    TypeExpr,
    UnaryExpr,
    UseDecl,
    WhileExpr,
)
from .diagnostics import SYNTHETIC_SPAN, DiagnosticBag, Span
from .types import PRIMITIVE_MAP


@dataclass
class Symbol:
    name: str
    kind: str  # "fn", "struct", "enum", "trait", "const", "type", "mod", "var", "type_param", "lifetime"
    span: Span
    node: object = None
    is_pub: bool = False
    mutable: bool = False
    module_path: Tuple[str, ...] = ()


class Scope:
    def __init__(self, parent: Optional[Scope] = None, kind: str = "block", name: str = "") -> None:
        self.parent = parent
        self.kind = kind  # "mod", "fn", "block", "loop", "impl"
        self.name = name
        self.values: Dict[str, Symbol] = {}
        self.types: Dict[str, Symbol] = {}
        self.lifetimes: Set[str] = {"'static"}
        self.submodules: Dict[str, Scope] = {}

    def define_value(self, sym: Symbol) -> Optional[Symbol]:
        prev = self.values.get(sym.name)
        self.values[sym.name] = sym
        return prev

    def define_type(self, sym: Symbol) -> Optional[Symbol]:
        prev = self.types.get(sym.name)
        self.types[sym.name] = sym
        return prev

    def lookup_value(self, name: str) -> Optional[Symbol]:
        if name in self.values:
            return self.values[name]
        if self.parent is not None:
            return self.parent.lookup_value(name)
        return None

    def lookup_type(self, name: str) -> Optional[Symbol]:
        if name in self.types:
            return self.types[name]
        if self.parent is not None:
            return self.parent.lookup_type(name)
        return None

    def lookup_lifetime(self, name: str) -> bool:
        if name in self.lifetimes:
            return True
        if self.parent is not None:
            return self.parent.lookup_lifetime(name)
        return False


class NameResolver:
    """Two-pass name resolver and semantic validator."""

    BUILTIN_TYPES = set(PRIMITIVE_MAP.keys()) | {"Vec", "Option", "Result", "Box", "Rc", "Arc", "HashMap", "HashSet", "Self", "Drop", "Weak", "Send", "Sync", "Sized", "Fn", "FnMut", "FnOnce", "UnwindSafe", "RefUnwindSafe", "AssertUnwindSafe", "Poll", "Future", "Context", "Waker", "Pin"}
    BUILTIN_VALUES = {"Some", "None", "Ok", "Err", "drop", "catch_unwind", "AssertUnwindSafe", "Ready", "Pending", "block_on", "yield_now", "ready"}
    BUILTIN_MACROS = {"println", "print", "eprintln", "format", "vec", "assert", "assert_eq", "assert_ne", "panic", "dbg"}

    def __init__(self, diagnostics: Optional[DiagnosticBag] = None) -> None:
        self.diagnostics = diagnostics if diagnostics is not None else DiagnosticBag()
        self.root_scope = Scope(kind="mod", name="crate")
        self.resolutions: Dict[int, Symbol] = {}  # id(ast_node) -> Symbol
        self.module_scopes: Dict[str, Scope] = {"crate": self.root_scope}
        self.traits: Dict[str, TraitDef] = {}
        self.structs: Dict[str, StructDef] = {}
        self.enums: Dict[str, EnumDef] = {}
        self.functions: Dict[str, FnDef] = {}
        self.impls: List[ImplBlock] = []
        self.external_crate_roots: Set[Tuple[str, ...]] = set()
        self._loop_depth = 0
        self._fn_depth = 0
        self.sync_weak_imported = False

    def resolve(self, crate: Crate) -> Scope:
        # Pass 1: Collect top-level items & modules
        self._collect_items(crate.items, self.root_scope, ("crate",))
        # Pass 2: Resolve `use` declarations
        self._resolve_uses(crate.items, self.root_scope)
        # Pass 3: Resolve bodies, types, trait impls, and control-flow validity
        for item in crate.items:
            self._resolve_item(item, self.root_scope)
        return self.root_scope

    def _collect_items(self, items: List[Item], scope: Scope, mod_path: Tuple[str, ...]) -> None:
        for item in items:
            if isinstance(item, FnDef):
                sym = Symbol(item.name, "fn", item.span, item, item.is_pub, module_path=mod_path)
                if item.name in scope.values:
                    self.diagnostics.error(
                        f"the name `{item.name}` is defined multiple times",
                        item.span,
                        code="E0428",
                    )
                scope.define_value(sym)
                if mod_path == ("crate",):
                    self.functions[item.name] = item
            elif isinstance(item, StructDef):
                sym = Symbol(item.name, "struct", item.span, item, item.is_pub, module_path=mod_path)
                if item.name in scope.types:
                    self.diagnostics.error(
                        f"the name `{item.name}` is defined multiple times",
                        item.span,
                        code="E0428",
                    )
                scope.define_type(sym)
                scope.define_value(sym)
                self.structs[item.name] = item
            elif isinstance(item, EnumDef):
                sym = Symbol(item.name, "enum", item.span, item, item.is_pub, module_path=mod_path)
                if item.name in scope.types:
                    self.diagnostics.error(
                        f"the name `{item.name}` is defined multiple times",
                        item.span,
                        code="E0428",
                    )
                scope.define_type(sym)
                self.enums[item.name] = item
            elif isinstance(item, TraitDef):
                sym = Symbol(item.name, "trait", item.span, item, item.is_pub, module_path=mod_path)
                scope.define_type(sym)
                self.traits[item.name] = item
            elif isinstance(item, TypeAlias):
                sym = Symbol(item.name, "type", item.span, item, item.is_pub, module_path=mod_path)
                scope.define_type(sym)
            elif isinstance(item, ConstDef):
                sym = Symbol(item.name, "const", item.span, item, item.is_pub, module_path=mod_path)
                scope.define_value(sym)
            elif isinstance(item, ModDef):
                sub_scope = Scope(parent=scope, kind="mod", name=item.name)
                scope.submodules[item.name] = sub_scope
                sym = Symbol(item.name, "mod", item.span, item, item.is_pub, module_path=mod_path)
                scope.define_type(sym)
                scope.define_value(sym)
                if item.span == SYNTHETIC_SPAN:
                    self.external_crate_roots.add(mod_path + (item.name,))
                if item.items is not None:
                    self._collect_items(item.items, sub_scope, mod_path + (item.name,))
            elif isinstance(item, ImplBlock):
                self.impls.append(item)

    def _resolve_uses(self, items: List[Item], scope: Scope) -> None:
        for item in items:
            if isinstance(item, UseDecl):
                self._apply_use(item, scope)
            elif isinstance(item, ModDef) and item.items is not None:
                sub = scope.submodules.get(item.name)
                if sub:
                    self._resolve_uses(item.items, sub)

    def _apply_use(self, use_decl: UseDecl, scope: Scope) -> None:
        if not use_decl.path:
            return
        # Walk module path
        cur_scope: Optional[Scope] = scope
        start_idx = 0
        if use_decl.path[0] == "crate":
            cur_scope = self.root_scope
            start_idx = 1
        elif use_decl.path[0] == "self":
            start_idx = 1
        elif use_decl.path[0] == "super" and scope.parent is not None:
            cur_scope = scope.parent
            start_idx = 1

        # Built-in std paths are accepted gracefully
        if use_decl.path[0] == "std":
            if use_decl.path == ["std", "sync", "Weak"] or (
                use_decl.path == ["std", "sync"] and use_decl.group and "Weak" in use_decl.group
            ):
                self.sync_weak_imported = True
            return

        if use_decl.glob:
            for seg in use_decl.path[start_idx:]:
                if cur_scope is None:
                    break
                cur_scope = cur_scope.submodules.get(seg)
            if cur_scope is not None:
                for k, v in cur_scope.values.items():
                    scope.values.setdefault(k, v)
                for k, v in cur_scope.types.items():
                    scope.types.setdefault(k, v)
            return

        if use_decl.group:
            for seg in use_decl.path[start_idx:]:
                if cur_scope is None:
                    break
                cur_scope = cur_scope.submodules.get(seg)
            if cur_scope is not None:
                for name in use_decl.group:
                    if name in cur_scope.values:
                        scope.values[name] = cur_scope.values[name]
                    if name in cur_scope.types:
                        scope.types[name] = cur_scope.types[name]
            return

        # Single item import `use a::b::c;`
        for seg in use_decl.path[start_idx:-1]:
            if cur_scope is None:
                break
            cur_scope = cur_scope.submodules.get(seg)
        target_name = use_decl.path[-1]
        alias = use_decl.alias or target_name
        if cur_scope is not None:
            found = False
            if target_name in cur_scope.values:
                scope.values[alias] = cur_scope.values[target_name]
                found = True
            if target_name in cur_scope.types:
                scope.types[alias] = cur_scope.types[target_name]
                found = True
            if target_name in cur_scope.submodules:
                scope.submodules[alias] = cur_scope.submodules[target_name]
                found = True
            if not found:
                self.diagnostics.error(
                    f"unresolved import `{'::'.join(use_decl.path)}`",
                    use_decl.span,
                    code="E0432",
                )

    def _bind_generics(self, generics: Optional[GenericParams], scope: Scope) -> None:
        if generics is None:
            return
        for lt in generics.lifetimes:
            scope.lifetimes.add(lt.name)
        for tp in generics.type_params:
            scope.define_type(Symbol(tp.name, "type_param", tp.span, tp))

    def _resolve_where_clause(self, where_clause, scope: Scope) -> None:
        for pred in where_clause:
            if pred.is_lifetime:
                if not scope.lookup_lifetime(pred.subject):
                    self.diagnostics.error(
                        f"use of undeclared lifetime name `{pred.subject}`",
                        pred.span,
                        code="E0261",
                    )
                for lb in pred.lifetime_bounds:
                    if not scope.lookup_lifetime(lb):
                        self.diagnostics.error(
                            f"use of undeclared lifetime name `{lb}`",
                            pred.span,
                            code="E0261",
                        )
            else:
                for b in pred.bounds:
                    self._resolve_type(b, scope)
                for lb in pred.lifetime_bounds:
                    if not scope.lookup_lifetime(lb):
                        self.diagnostics.error(
                            f"use of undeclared lifetime name `{lb}`",
                            pred.span,
                            code="E0261",
                        )

    def _resolve_item(self, item: Item, scope: Scope) -> None:
        if isinstance(item, FnDef):
            fn_scope = Scope(parent=scope, kind="fn", name=item.name)
            self._bind_generics(item.generics, fn_scope)
            self._resolve_where_clause(getattr(item, "where_clause", []), fn_scope)
            for p in item.params:
                if p.type_ann:
                    self._resolve_type(p.type_ann, fn_scope)
                self._bind_pattern(p.pattern, fn_scope)
            if item.ret_type:
                self._resolve_type(item.ret_type, fn_scope)
            if item.body:
                self._fn_depth += 1
                self._resolve_block(item.body, fn_scope)
                self._fn_depth -= 1
        elif isinstance(item, StructDef):
            s_scope = Scope(parent=scope, kind="block", name=item.name)
            self._bind_generics(item.generics, s_scope)
            for f in item.fields:
                self._resolve_type(f.type_ann, s_scope)
            for tf in item.tuple_fields:
                self._resolve_type(tf, s_scope)
        elif isinstance(item, EnumDef):
            e_scope = Scope(parent=scope, kind="block", name=item.name)
            self._bind_generics(item.generics, e_scope)
            for v in item.variants:
                for tf in v.tuple_fields:
                    self._resolve_type(tf, e_scope)
                for sf in v.struct_fields:
                    self._resolve_type(sf.type_ann, e_scope)
        elif isinstance(item, TraitDef):
            t_scope = Scope(parent=scope, kind="block", name=item.name)
            self._bind_generics(item.generics, t_scope)
            self._resolve_where_clause(getattr(item, "where_clause", []), t_scope)
            builtin_traits = {"Clone", "Copy", "Sized", "Debug", "Display", "PartialEq", "Eq", "Default", "Drop", "Iterator", "PartialOrd", "Ord", "Hash"}
            for st in getattr(item, "supertraits", []):
                if isinstance(st, PathType) and st.segments:
                    st_name = st.segments[-1].name
                    if st_name not in self.traits and st_name not in builtin_traits:
                        self.diagnostics.error(
                            f"cannot find trait `{st_name}` in this scope",
                            st.span,
                            code="E0405",
                        )
            for m in item.methods:
                self._resolve_item(m, t_scope)
        elif isinstance(item, ImplBlock):
            imp_scope = Scope(parent=scope, kind="impl", name="impl")
            self._bind_generics(item.generics, imp_scope)
            self._resolve_where_clause(getattr(item, "where_clause", []), imp_scope)
            self._resolve_type(item.target_type, imp_scope)
            if item.trait_path:
                self._resolve_type(item.trait_path, imp_scope)
                trait_name = item.trait_path.segments[-1].name
                trait_def = self.traits.get(trait_name)
                if trait_def is None:
                    if trait_name not in ("Clone", "Copy", "Debug", "Display", "PartialEq", "Eq", "Default", "Drop", "Iterator"):
                        self.diagnostics.error(
                            f"cannot find trait `{trait_name}` in this scope",
                            item.trait_path.span,
                            code="E0405",
                        )
                else:
                    impl_method_names = {m.name for m in item.items}
                    for req in trait_def.methods:
                        if req.body is None and req.name not in impl_method_names:
                            self.diagnostics.error(
                                f"not all trait items implemented, missing: `{req.name}`",
                                item.span,
                                code="E0046",
                            )
                    trait_method_names = {m.name for m in trait_def.methods}
                    for m in item.items:
                        if m.name not in trait_method_names:
                            self.diagnostics.error(
                                f"method `{m.name}` is not a member of trait `{trait_name}`",
                                m.span,
                                code="E0407",
                            )
            for m in item.items:
                self._resolve_item(m, imp_scope)
        elif isinstance(item, ConstDef):
            self._resolve_type(item.type_ann, scope)
            self._resolve_expr(item.value, scope)
        elif isinstance(item, TypeAlias):
            t_scope = Scope(parent=scope, kind="block", name=item.name)
            self._bind_generics(item.generics, t_scope)
            self._resolve_type(item.target, t_scope)
        elif isinstance(item, ModDef) and item.items is not None:
            sub = scope.submodules.get(item.name, scope)
            for sub_item in item.items:
                self._resolve_item(sub_item, sub)

    def _resolve_type(self, ty: TypeExpr, scope: Scope) -> None:
        if isinstance(ty, PathType):
            first = ty.segments[0].name
            if first not in self.BUILTIN_TYPES and len(ty.segments) == 1:
                sym = scope.lookup_type(first)
                if sym is None:
                    self.diagnostics.error(
                        f"cannot find type `{first}` in this scope",
                        ty.span,
                        code="E0412",
                    )
                else:
                    self.resolutions[id(ty)] = sym
            for seg in ty.segments:
                for ga in seg.generic_args:
                    self._resolve_type(ga, scope)
                for _, ab_ty in getattr(seg, "assoc_bindings", []):
                    self._resolve_type(ab_ty, scope)
        elif isinstance(ty, RefType):
            if ty.lifetime and not scope.lookup_lifetime(ty.lifetime):
                self.diagnostics.error(
                    f"use of undeclared lifetime name `{ty.lifetime}`",
                    ty.span,
                    code="E0261",
                )
            self._resolve_type(ty.inner, scope)
        elif isinstance(ty, TupleType):
            for el in ty.elements:
                self._resolve_type(el, scope)
        elif isinstance(ty, (ArrayType, SliceType)):
            self._resolve_type(ty.element, scope)
        elif isinstance(ty, (FnType, FnTraitType)):
            for p in ty.params:
                self._resolve_type(p, scope)
            if ty.ret_type:
                self._resolve_type(ty.ret_type, scope)
        elif isinstance(ty, (ImplTraitType, DynTraitType)):
            for b in ty.bounds:
                self._resolve_type(b, scope)

    def _bind_pattern(self, pat: Pattern, scope: Scope) -> None:
        if isinstance(pat, IdentPattern):
            sym = Symbol(pat.name, "var", pat.span, pat, mutable=pat.mutable)
            scope.define_value(sym)
            self.resolutions[id(pat)] = sym
        elif isinstance(pat, TuplePattern):
            for el in pat.elements:
                self._bind_pattern(el, scope)
        elif isinstance(pat, RefPattern):
            self._bind_pattern(pat.inner, scope)
        elif isinstance(pat, StructPattern):
            for f in pat.fields:
                if f.pattern is not None:
                    self._bind_pattern(f.pattern, scope)
                else:
                    sym = Symbol(f.name, "var", f.span, f, mutable=False)
                    scope.define_value(sym)
                    self.resolutions[id(f)] = sym
        elif isinstance(pat, EnumPattern):
            for a in pat.args:
                self._bind_pattern(a, scope)
        elif isinstance(pat, OrPattern):
            for p in pat.patterns:
                self._bind_pattern(p, scope)

    def _resolve_block(self, block: BlockExpr, scope: Scope) -> None:
        blk_scope = Scope(parent=scope, kind="block")
        for stmt in block.stmts:
            if isinstance(stmt, LetStmt):
                if stmt.init:
                    self._resolve_expr(stmt.init, blk_scope)
                if stmt.type_ann:
                    self._resolve_type(stmt.type_ann, blk_scope)
                self._bind_pattern(stmt.pattern, blk_scope)
            elif isinstance(stmt, ExprStmt):
                self._resolve_expr(stmt.expr, blk_scope)
            elif isinstance(stmt, ItemStmt):
                self._collect_items([stmt.item], blk_scope, ("local",))
                self._resolve_item(stmt.item, blk_scope)
        if block.tail_expr:
            self._resolve_expr(block.tail_expr, blk_scope)

    def _resolve_expr(self, expr: Expr, scope: Scope) -> None:
        if isinstance(expr, IdentExpr):
            if expr.name in self.BUILTIN_VALUES:
                return
            sym = scope.lookup_value(expr.name)
            if sym is None:
                self.diagnostics.error(
                    f"cannot find value `{expr.name}` in this scope",
                    expr.span,
                    code="E0425",
                )
            else:
                self.resolutions[id(expr)] = sym
        elif isinstance(expr, PathExpr):
            # Could be `Mod::fn`, `Enum::Variant`, `Struct::assoc_fn`, `Vec::new`
            head = expr.segments[0].name
            path_symbol, is_module_path = self._resolve_module_path(
                [segment.name for segment in expr.segments], scope
            )
            if path_symbol is not None:
                self.resolutions[id(expr)] = path_symbol
            elif is_module_path:
                pass
            elif head not in self.BUILTIN_TYPES and head not in self.BUILTIN_VALUES and head != "std":
                # Check module or type or value
                sym = scope.lookup_type(head) or scope.lookup_value(head)
                if sym is None:
                    self.diagnostics.error(
                        f"failed to resolve: use of undeclared type or module `{head}`",
                        expr.span,
                        code="E0433",
                    )
                else:
                    self.resolutions[id(expr)] = sym
            for seg in expr.segments:
                for ga in seg.generic_args:
                    self._resolve_type(ga, scope)
        elif isinstance(expr, BinaryExpr):
            self._resolve_expr(expr.left, scope)
            self._resolve_expr(expr.right, scope)
        elif isinstance(expr, (UnaryExpr, RefExpr, DerefExpr, TryExpr)):
            self._resolve_expr(expr.operand if hasattr(expr, "operand") else expr.expr, scope)  # type: ignore
        elif isinstance(expr, (AssignExpr, CompoundAssignExpr)):
            self._resolve_expr(expr.target, scope)
            self._resolve_expr(expr.value, scope)
        elif isinstance(expr, CastExpr):
            self._resolve_expr(expr.expr, scope)
            self._resolve_type(expr.target_type, scope)
        elif isinstance(expr, BlockExpr):
            self._resolve_block(expr, scope)
        elif isinstance(expr, IfExpr):
            self._resolve_expr(expr.condition, scope)
            self._resolve_block(expr.then_block, scope)
            if expr.else_branch:
                if isinstance(expr.else_branch, BlockExpr):
                    self._resolve_block(expr.else_branch, scope)
                else:
                    self._resolve_expr(expr.else_branch, scope)
        elif isinstance(expr, MatchExpr):
            self._resolve_expr(expr.scrutinee, scope)
            for arm in expr.arms:
                arm_scope = Scope(parent=scope, kind="block")
                self._bind_pattern(arm.pattern, arm_scope)
                if arm.guard:
                    self._resolve_expr(arm.guard, arm_scope)
                self._resolve_expr(arm.body, arm_scope)
        elif isinstance(expr, LoopExpr):
            self._loop_depth += 1
            self._resolve_block(expr.body, scope)
            self._loop_depth -= 1
        elif isinstance(expr, WhileExpr):
            self._resolve_expr(expr.condition, scope)
            self._loop_depth += 1
            self._resolve_block(expr.body, scope)
            self._loop_depth -= 1
        elif isinstance(expr, ForExpr):
            self._resolve_expr(expr.iterable, scope)
            for_scope = Scope(parent=scope, kind="loop")
            self._bind_pattern(expr.pattern, for_scope)
            self._loop_depth += 1
            self._resolve_block(expr.body, for_scope)
            self._loop_depth -= 1
        elif isinstance(expr, BreakExpr):
            if self._loop_depth == 0:
                self.diagnostics.error("`break` outside of a loop", expr.span, code="E0268")
            if expr.value:
                self._resolve_expr(expr.value, scope)
        elif isinstance(expr, ContinueExpr):
            if self._loop_depth == 0:
                self.diagnostics.error("`continue` outside of a loop", expr.span, code="E0268")
        elif isinstance(expr, ReturnExpr):
            if self._fn_depth == 0:
                self.diagnostics.error("return statement outside of function body", expr.span, code="E0572")
            if expr.value:
                self._resolve_expr(expr.value, scope)
        elif isinstance(expr, CallExpr):
            self._resolve_expr(expr.callee, scope)
            for a in expr.args:
                self._resolve_expr(a, scope)
        elif isinstance(expr, MethodCallExpr):
            self._resolve_expr(expr.receiver, scope)
            for tf in expr.turbofish:
                self._resolve_type(tf, scope)
            for a in expr.args:
                self._resolve_expr(a, scope)
        elif isinstance(expr, FieldExpr):
            self._resolve_expr(expr.receiver, scope)
        elif isinstance(expr, IndexExpr):
            self._resolve_expr(expr.receiver, scope)
            self._resolve_expr(expr.index, scope)
        elif isinstance(expr, (TupleExpr, ArrayExpr)):
            for el in expr.elements:
                self._resolve_expr(el, scope)
        elif isinstance(expr, RepeatArrayExpr):
            self._resolve_expr(expr.value, scope)
            self._resolve_expr(expr.count, scope)
        elif isinstance(expr, StructInitExpr):
            head = expr.path[-1]
            sym, is_module_path = self._resolve_module_path(expr.path, scope)
            if sym is None and not is_module_path:
                sym = scope.lookup_type(head)
            if sym is None:
                self.diagnostics.error(
                    f"cannot find struct `{head}` in this scope",
                    expr.span,
                    code="E0422",
                )
            elif sym.kind != "struct":
                self.diagnostics.error(
                    f"`{head}` does not name a struct",
                    expr.span,
                    code="E0422",
                )
            else:
                self.resolutions[id(expr)] = sym
            for f in expr.fields:
                if f.value is not None:
                    self._resolve_expr(f.value, scope)
                else:
                    # Shorthand `Point { x, y }`
                    vsym = scope.lookup_value(f.name)
                    if vsym is None:
                        self.diagnostics.error(
                            f"cannot find value `{f.name}` in this scope",
                            f.span,
                            code="E0425",
                        )
                    else:
                        self.resolutions[id(f)] = vsym
            if expr.rest:
                self._resolve_expr(expr.rest, scope)
        elif isinstance(expr, RangeExpr):
            if expr.start:
                self._resolve_expr(expr.start, scope)
            if expr.end:
                self._resolve_expr(expr.end, scope)
        elif isinstance(expr, AsyncBlockExpr):
            a_scope = Scope(parent=scope, kind="fn")
            self._fn_depth += 1
            self._resolve_expr(expr.body, a_scope)
            self._fn_depth -= 1
        elif isinstance(expr, AwaitExpr):
            self._resolve_expr(expr.expr, scope)

        elif isinstance(expr, ClosureExpr):
            c_scope = Scope(parent=scope, kind="fn")
            for p in expr.params:
                if p.type_ann:
                    self._resolve_type(p.type_ann, c_scope)
                self._bind_pattern(p.pattern, c_scope)
            if expr.ret_type:
                self._resolve_type(expr.ret_type, c_scope)
            self._fn_depth += 1
            self._resolve_expr(expr.body, c_scope)
            self._fn_depth -= 1
        elif isinstance(expr, MacroCallExpr):
            if expr.name not in self.BUILTIN_MACROS:
                self.diagnostics.error(f"cannot find macro `{expr.name}!` in this scope", expr.span)
            for a in expr.args:
                self._resolve_expr(a, scope)

    def _current_module_scope(self, scope: Scope) -> Scope:
        current = scope
        while current.parent is not None and current.kind != "mod":
            current = current.parent
        return current

    def _module_path(self, scope: Scope) -> Tuple[str, ...]:
        parts: List[str] = []
        current: Optional[Scope] = scope
        while current is not None and current.kind == "mod":
            if current.name != "crate":
                parts.append(current.name)
            current = current.parent
        return ("crate", *reversed(parts))

    @staticmethod
    def _symbol_is_accessible(symbol: Symbol, source_path: Tuple[str, ...]) -> bool:
        return symbol.is_pub or source_path[: len(symbol.module_path)] == symbol.module_path

    def _resolve_module_path(
        self,
        names: List[str],
        scope: Scope,
    ) -> Tuple[Optional[Symbol], bool]:
        if not names:
            return None, False

        source_module = self._current_module_scope(scope)
        source_path = self._module_path(source_module)
        head = names[0]
        index = 0
        current: Optional[Scope] = None

        if head == "crate":
            current = self.root_scope
            crate_roots = [
                path for path in self.external_crate_roots if source_path[: len(path)] == path
            ]
            if crate_roots:
                current = self._scope_for_module_path(max(crate_roots, key=len)) or current
            index = 1
        elif head == "self":
            current = source_module
            index = 1
        elif head == "super":
            current = source_module.parent
            index = 1
            if current is None:
                self.diagnostics.error(
                    "`super` can only be used in a module",
                    SYNTHETIC_SPAN,
                    code="E0433",
                )
                return None, True

        else:
            cursor: Optional[Scope] = scope
            while cursor is not None:
                candidate = cursor.submodules.get(head)
                if candidate is not None:
                    current = candidate
                    index = 1
                    module_symbol = cursor.types.get(head) or cursor.values.get(head)
                    if module_symbol is not None and not self._symbol_is_accessible(module_symbol, source_path):
                        self.diagnostics.error(
                            f"module `{head}` is private",
                            module_symbol.span,
                            code="E0603",
                        )
                        return None, True

                    break
                cursor = cursor.parent
            if current is None:
                return None, False

        if index >= len(names):
            return None, True

        for path_index, name in enumerate(names[index:], start=index):
            is_last = path_index == len(names) - 1
            symbol = current.values.get(name) or current.types.get(name)
            child_scope = current.submodules.get(name)

            if is_last:
                if child_scope is not None:
                    symbol = current.types.get(name) or current.values.get(name)
                if symbol is None:
                    self.diagnostics.error(
                        f"cannot find `{name}` in module `{current.name}`",
                        SYNTHETIC_SPAN,
                        code="E0433",
                    )
                    return None, True
                if not self._symbol_is_accessible(symbol, source_path):
                    self.diagnostics.error(
                        f"{symbol.kind} `{name}` is private",
                        symbol.span,
                        code="E0603",
                    )
                    return None, True
                return symbol, True

            if child_scope is None:
                return None, True
            if symbol is not None and not self._symbol_is_accessible(symbol, source_path):
                self.diagnostics.error(
                    f"module `{name}` is private",
                    symbol.span,
                    code="E0603",
                )
                return None, True
            current = child_scope

        return None, True

    def _scope_for_module_path(self, path: Tuple[str, ...]) -> Optional[Scope]:
        current = self.root_scope
        for name in path[1:]:
            current = current.submodules.get(name)
            if current is None:
                return None
        return current
