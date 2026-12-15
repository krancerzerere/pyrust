"""Ownership analysis, borrow checker (with NLL-style liveness), and lifetime checker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .types import ClosureType

from .ast_nodes import (
    ArrayExpr,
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
    Crate,
    DerefExpr,
    Expr,
    ExprStmt,
    FieldExpr,
    FnDef,
    ForExpr,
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
    PathExpr,
    Pattern,
    RangeExpr,
    RefExpr,
    ArrayType as ASTArrayType,
    DynTraitType as ASTDynTraitType,
    PathType as ASTPathType,
    RefType as ASTRefType,
    SliceType as ASTSliceType,
    TupleType as ASTTupleType,
    TypeExpr,
    RepeatArrayExpr,
    ReturnExpr,
    Stmt,
    StructDef,
    StructInitExpr,
    TryExpr,
    TupleExpr,
    UnaryExpr,
    WhileExpr,
)
from .diagnostics import DiagnosticBag, DiagnosticLabel, Span
from .type_checker import TypeChecker
from .types import ArcType, BoxType, ERR_TYPE, EnumType, RcType, RefType, RustType, StructType, TypeVar, UNIT


MUTATING_METHODS = {"push", "pop", "clear", "insert", "remove", "push_str"}


@dataclass
class BorrowRecord:
    holder: Optional[str]  # variable holding the reference (e.g., `r` in `let r = &x;`), or None if temporary
    mutable: bool
    span: Span
    scope_depth: int
    field_name: Optional[str] = None  # None = whole variable borrow, str = struct field borrow


@dataclass
class VarState:
    name: str
    ty: RustType
    mutable: bool
    owned: bool
    scope_depth: int
    decl_span: Span
    moved_at: Optional[Span] = None
    moved_fields: Set[str] = field(default_factory=set)
    shared_borrows: List[BorrowRecord] = field(default_factory=list)
    mut_borrow: Optional[BorrowRecord] = None
    field_shared_borrows: Dict[str, List[BorrowRecord]] = field(default_factory=dict)
    field_mut_borrows: Dict[str, BorrowRecord] = field(default_factory=dict)
    borrowed_from: Optional[str] = None  # if this var is a reference borrowing from another var
    closure_kind: Optional[str] = None
    is_move_closure: bool = False


class BorrowChecker:
    """Tracks ownership, partial moves, field borrows, NLL liveness, loops, branches, and lifetimes."""

    def __init__(self, type_checker: TypeChecker, diagnostics: Optional[DiagnosticBag] = None) -> None:
        self.tc = type_checker
        self.diagnostics = diagnostics if diagnostics is not None else type_checker.diagnostics
        self._scopes: List[Dict[str, VarState]] = []
        self._borrowed_names_by_scope: List[Set[str]] = []
        self._scope_depth = 0

    def check_crate(self, crate: Crate) -> None:
        for item in crate.items:
            self._check_item(item)

    def _check_item(self, item: Item) -> None:
        if isinstance(item, StructDef):
            self._check_struct_lifetimes(item)
        elif isinstance(item, FnDef):
            self._check_fn_lifetimes(item)
            if item.body is not None:
                self._check_fn_body(item)
        elif isinstance(item, ImplBlock):
            for m in item.items:
                self._check_item(m)
        elif isinstance(item, ModDef) and item.items is not None:
            for sub in item.items:
                self._check_item(sub)

    def _check_type_expr_lifetimes(self, ty: Optional[TypeExpr], declared_lts: Set[str], require_explicit: bool = False) -> None:
        if ty is None:
            return
        if isinstance(ty, ASTRefType):
            if ty.lifetime is None:
                if require_explicit:
                    self.diagnostics.error(
                        "missing lifetime specifier",
                        ty.span,
                        code="E0106",
                        help="consider introducing a named lifetime parameter: `<'a>`",
                    )
            elif ty.lifetime != "'static" and ty.lifetime not in declared_lts:
                self.diagnostics.error(
                    f"use of undeclared lifetime name `{ty.lifetime}`",
                    ty.span,
                    code="E0261",
                )
            self._check_type_expr_lifetimes(ty.inner, declared_lts, require_explicit=require_explicit)
        elif isinstance(ty, ASTTupleType):
            for el in ty.elements:
                self._check_type_expr_lifetimes(el, declared_lts, require_explicit=require_explicit)
        elif isinstance(ty, (ASTArrayType, ASTSliceType)):
            self._check_type_expr_lifetimes(ty.element, declared_lts, require_explicit=require_explicit)
        elif isinstance(ty, ASTPathType):
            for seg in ty.segments:
                for ga in seg.generic_args:
                    self._check_type_expr_lifetimes(ga, declared_lts, require_explicit=require_explicit)
                for _, bt in getattr(seg, "assoc_bindings", []):
                    self._check_type_expr_lifetimes(bt, declared_lts, require_explicit=require_explicit)
        elif isinstance(ty, ASTDynTraitType):
            for lt in ty.lifetimes:
                if lt != "'static" and lt not in declared_lts:
                    self.diagnostics.error(
                        f"use of undeclared lifetime name `{lt}`",
                        ty.span,
                        code="E0261",
                    )
            for b in ty.bounds:
                self._check_type_expr_lifetimes(b, declared_lts, require_explicit=require_explicit)

    def _check_struct_lifetimes(self, sdef: StructDef) -> None:
        declared_lts = {"'static"}
        if sdef.generics:
            declared_lts |= {lt.name for lt in sdef.generics.lifetimes}
        for f in sdef.fields:
            self._check_type_expr_lifetimes(f.type_ann, declared_lts, require_explicit=True)

    def _check_fn_lifetimes(self, fn: FnDef) -> None:
        declared_lts = {"'static"}
        outlives: Dict[str, Set[str]] = {}
        if fn.generics:
            for lt in fn.generics.lifetimes:
                declared_lts.add(lt.name)
            for lt in fn.generics.lifetimes:
                for b in lt.bounds:
                    if b not in declared_lts:
                        self.diagnostics.error(
                            f"use of undeclared lifetime name `{b}`",
                            lt.span,
                            code="E0261",
                        )
                    else:
                        outlives.setdefault(lt.name, set()).add(b)
        for pred in getattr(fn, "where_clause", []):
            if pred.is_lifetime:
                if pred.subject not in declared_lts:
                    self.diagnostics.error(f"use of undeclared lifetime name `{pred.subject}`", pred.span, code="E0261")
                for lb in pred.lifetime_bounds:
                    if lb not in declared_lts:
                        self.diagnostics.error(f"use of undeclared lifetime name `{lb}`", pred.span, code="E0261")
                    else:
                        outlives.setdefault(pred.subject, set()).add(lb)
        for p in fn.params:
            self._check_type_expr_lifetimes(p.type_ann, declared_lts, require_explicit=False)
        if fn.ret_type is None:
            return
        self._check_type_expr_lifetimes(fn.ret_type, declared_lts, require_explicit=False)
        if isinstance(fn.ret_type, ASTRefType):
            if fn.ret_type.lifetime is None:
                ref_params = sum(
                    1 for p in fn.params if p.is_ref_self or isinstance(p.type_ann, ASTRefType)
                )
                has_self = any(p.is_self for p in fn.params)
                if ref_params == 0:
                    self.diagnostics.error(
                        "missing lifetime specifier",
                        fn.ret_type.span,
                        code="E0106",
                        help="this function's return type contains a borrowed value, but there is no value for it to be borrowed from",
                    )
                elif ref_params >= 2 and not has_self:
                    self.diagnostics.error(
                        "missing lifetime specifier",
                        fn.ret_type.span,
                        code="E0106",
                        help="this function's return type contains a borrowed value, but the signature does not say whether it is borrowed from one of the parameters",
                    )
            elif fn.body is not None:
                # Input-output lifetime provenance check
                ret_lt = fn.ret_type.lifetime
                param_lts: Dict[str, str] = {}
                for p in fn.params:
                    if isinstance(p.pattern, IdentPattern) and isinstance(p.type_ann, ASTRefType) and p.type_ann.lifetime:
                        param_lts[p.pattern.name] = p.type_ann.lifetime
                tail = fn.body.tail_expr
                ret_var: Optional[str] = None
                if isinstance(tail, IdentExpr):
                    ret_var = tail.name
                elif isinstance(tail, RefExpr) and isinstance(tail.operand, DerefExpr) and isinstance(tail.operand.operand, IdentExpr):
                    ret_var = tail.operand.operand.name
                if ret_var and ret_var in param_lts:
                    src_lt = param_lts[ret_var]
                    if src_lt != ret_lt and src_lt != "'static" and ret_lt not in outlives.get(src_lt, set()):
                        self.diagnostics.error(
                            f"lifetime `{src_lt}` does not outlive `{ret_lt}`",
                            tail.span if tail else fn.ret_type.span,
                            code="E0623",
                            notes=[f"consider adding a lifetime bound: `{src_lt}: {ret_lt}`"],
                        )

    def _push_scope(self) -> None:
        self._scope_depth += 1
        self._scopes.append({})
        self._borrowed_names_by_scope.append(set())

    def _pop_scope(self) -> None:
        ended = self._scopes.pop()
        self._borrowed_names_by_scope.pop()
        for var_name in ended:
            self._release_borrows_held_by(var_name)
        self._scope_depth -= 1

    def _release_borrows_held_by(self, holder_name: str) -> None:
        for scope in self._scopes:
            for st in scope.values():
                st.shared_borrows = [b for b in st.shared_borrows if b.holder != holder_name]
                if st.mut_borrow is not None and st.mut_borrow.holder == holder_name:
                    st.mut_borrow = None
                for fname in list(st.field_shared_borrows.keys()):
                    st.field_shared_borrows[fname] = [
                        b for b in st.field_shared_borrows[fname] if b.holder != holder_name
                    ]
                    if not st.field_shared_borrows[fname]:
                        del st.field_shared_borrows[fname]
                for fname in list(st.field_mut_borrows.keys()):
                    if st.field_mut_borrows[fname].holder == holder_name:
                        del st.field_mut_borrows[fname]

    def _release_temp_borrows(self) -> None:
        for scope in self._scopes:
            for st in scope.values():
                st.shared_borrows = [b for b in st.shared_borrows if b.holder is not None]
                if st.mut_borrow is not None and st.mut_borrow.holder is None:
                    st.mut_borrow = None
                for fname in list(st.field_shared_borrows.keys()):
                    st.field_shared_borrows[fname] = [
                        b for b in st.field_shared_borrows[fname] if b.holder is not None
                    ]
                    if not st.field_shared_borrows[fname]:
                        del st.field_shared_borrows[fname]
                for fname in list(st.field_mut_borrows.keys()):
                    if st.field_mut_borrows[fname].holder is None:
                        del st.field_mut_borrows[fname]

    def _define_var(
        self,
        name: str,
        ty: RustType,
        mutable: bool,
        span: Span,
        owned: bool = True,
        borrowed_from: Optional[str] = None,
    ) -> None:
        if not self._scopes:
            self._push_scope()
        self._scopes[-1][name] = VarState(
            name=name,
            ty=ty,
            mutable=mutable,
            owned=owned,
            scope_depth=self._scope_depth,
            decl_span=span,
            borrowed_from=borrowed_from,
        )
        if borrowed_from is None:
            self._borrowed_names_by_scope[-1].discard(name)
        else:
            self._borrowed_names_by_scope[-1].add(name)

    def _lookup(self, name: str) -> Optional[VarState]:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return None

    def _snapshot_ownership(self) -> List[Dict[str, Tuple[bool, Optional[Span], Set[str]]]]:
        return [
            {k: (v.owned, v.moved_at, set(v.moved_fields)) for k, v in sc.items()}
            for sc in self._scopes
        ]

    def _restore_ownership(self, snap: List[Dict[str, Tuple[bool, Optional[Span], Set[str]]]]) -> None:
        for sc, sc_snap in zip(self._scopes, snap):
            for k, (owned, moved_at, moved_fields) in sc_snap.items():
                if k in sc:
                    sc[k].owned = owned
                    sc[k].moved_at = moved_at
                    sc[k].moved_fields = set(moved_fields)

    def _merge_ownership(
        self,
        branch_snaps: List[List[Dict[str, Tuple[bool, Optional[Span], Set[str]]]]],
    ) -> None:
        # Conservative merge: if a var is unowned in ANY branch, it is unowned after the branch
        for depth, sc in enumerate(self._scopes):
            for k, vst in sc.items():
                all_owned = True
                first_moved_at: Optional[Span] = vst.moved_at
                merged_fields: Set[str] = set()
                for bsnap in branch_snaps:
                    if depth < len(bsnap) and k in bsnap[depth]:
                        b_owned, b_moved_at, b_fields = bsnap[depth][k]
                        if not b_owned:
                            all_owned = False
                            if first_moved_at is None:
                                first_moved_at = b_moved_at
                        merged_fields |= b_fields
                vst.owned = all_owned
                vst.moved_at = first_moved_at if not all_owned else None
                vst.moved_fields = merged_fields

    def _check_fn_body(self, fn: FnDef) -> None:
        self._scopes = []
        self._borrowed_names_by_scope = []
        self._scope_depth = 0
        self._push_scope()
        for p in fn.params:
            pty = self.tc.expr_types.get(id(p.pattern), ERR_TYPE)
            if isinstance(p.pattern, IdentPattern):
                self._define_var(p.pattern.name, pty, p.pattern.mutable or p.is_mut_self, p.span)
        if fn.body is not None:
            self._check_block(fn.body, is_fn_root=True)
        self._pop_scope()

    def _collect_used_vars(self, node: object) -> Set[str]:
        used: Set[str] = set()
        if isinstance(node, IdentExpr):
            used.add(node.name)
        elif isinstance(node, list):
            for x in node:
                used |= self._collect_used_vars(x)
        elif hasattr(node, "__dataclass_fields__"):
            for fname in node.__dataclass_fields__:  # type: ignore
                if fname != "span":
                    used |= self._collect_used_vars(getattr(node, fname))
        return used

    def _check_block(self, block: BlockExpr, is_fn_root: bool = False) -> None:
        self._push_scope()
        stmts = block.stmts
        last_use: Dict[str, int] = {}
        for i, stmt in enumerate(stmts):
            for name in self._collect_used_vars(stmt):
                last_use[name] = i
        if block.tail_expr is not None:
            for name in self._collect_used_vars(block.tail_expr):
                last_use[name] = len(stmts)

        for i, stmt in enumerate(stmts):
            self._check_stmt(stmt)
            self._release_temp_borrows()

            # NLL: release borrows held by reference variables that are dead after this statement
            for scope, borrowed_names in zip(self._scopes, self._borrowed_names_by_scope):
                for vname in tuple(borrowed_names):
                    vst = scope.get(vname)
                    if (
                        vst is not None
                        and vst.borrowed_from is not None
                        and last_use.get(vname, -1) <= i
                    ):
                        if not self.tc._type_implements_trait(vst.ty, "Drop"):
                            self._release_borrows_held_by(vname)

        if block.tail_expr is not None:
            if is_fn_root:
                self._check_return_value(block.tail_expr)
            self._check_expr(block.tail_expr, consume=True)
            self._release_temp_borrows()

        self._pop_scope()

    def _extract_borrow_root(self, expr: Expr) -> Optional[str]:
        if isinstance(expr, RefExpr):
            return self._extract_borrow_root(expr.operand)
        if isinstance(expr, DerefExpr):
            return self._extract_borrow_root(expr.operand)
        if isinstance(expr, IdentExpr):
            return expr.name
        if isinstance(expr, FieldExpr):
            return self._extract_borrow_root(expr.receiver)
        if isinstance(expr, IndexExpr):
            return self._extract_borrow_root(expr.receiver)
        return None

    def _extract_field_path(self, expr: Expr) -> Optional[Tuple[str, List[str]]]:
        if isinstance(expr, IdentExpr):
            return (expr.name, [])
        if isinstance(expr, FieldExpr):
            sub = self._extract_field_path(expr.receiver)
            if sub is not None:
                return (sub[0], sub[1] + [expr.field_name])
        return None

    @staticmethod
    def _is_field_moved(st: VarState, field_path: str) -> bool:
        if not st.owned:
            return True
        if field_path in st.moved_fields:
            return True
        for mf in st.moved_fields:
            if field_path.startswith(mf + ".") or mf.startswith(field_path + "."):
                return True
        return False

    def _check_stmt(self, stmt: Stmt) -> None:
        if isinstance(stmt, LetStmt):
            borrowed_from: Optional[str] = None
            if stmt.init is not None:
                if isinstance(stmt.init, RefExpr):
                    borrowed_from = self._extract_borrow_root(stmt.init)
                elif isinstance(stmt.init, CallExpr):
                    init_ty = self.tc.resolve_tv(self.tc.expr_types.get(id(stmt.init), ERR_TYPE))
                    if isinstance(init_ty, RefType):
                        for a in stmt.init.args:
                            if isinstance(a, RefExpr):
                                borrowed_from = self._extract_borrow_root(a)
                                break
                elif isinstance(stmt.init, MethodCallExpr):
                    init_ty = self.tc.resolve_tv(self.tc.expr_types.get(id(stmt.init), ERR_TYPE))
                    if isinstance(init_ty, RefType):
                        borrowed_from = self._extract_borrow_root(stmt.init.receiver)
                elif isinstance(stmt.init, ClosureExpr) and not stmt.init.is_move:
                    borrowed_from = "__closure__"
                holder_name = stmt.pattern.name if isinstance(stmt.pattern, IdentPattern) else None
                self._check_expr(stmt.init, consume=True, borrow_holder=holder_name)
            self._bind_pattern_vars(stmt.pattern, owned=stmt.init is not None, borrowed_from=borrowed_from)
            if stmt.init is not None and isinstance(stmt.pattern, IdentPattern):
                bst = self._lookup(stmt.pattern.name)
                if bst is not None:
                    if isinstance(stmt.init, ClosureExpr):
                        bst.is_move_closure = stmt.init.is_move
                        cty = self.tc.closure_info.get(id(stmt.init))
                        if cty is not None:
                            bst.closure_kind = cty.fn_kind
                    else:
                        ity = self.tc.resolve_tv(self.tc.expr_types.get(id(stmt.init), ERR_TYPE))
                        if isinstance(ity, ClosureType):
                            bst.closure_kind = ity.fn_kind
        elif isinstance(stmt, ExprStmt):
            self._check_expr(stmt.expr, consume=True)
        elif isinstance(stmt, ItemStmt):
            self._check_item(stmt.item)

    def _bind_pattern_vars(self, pat: Pattern, owned: bool = True, borrowed_from: Optional[str] = None) -> None:
        ty = self.tc.expr_types.get(id(pat), ERR_TYPE)
        if isinstance(pat, IdentPattern):
            self._define_var(pat.name, ty, pat.mutable, pat.span, owned=owned, borrowed_from=borrowed_from)

    def _check_return_value(self, expr: Expr) -> None:
        if isinstance(expr, ClosureExpr) and not expr.is_move:
            cty = self.tc.closure_info.get(id(expr))
            if cty is not None:
                for vname, _, mode in cty.captures:
                    if mode in ("ref", "mut_ref"):
                        vst = self._lookup(vname)
                        if vst is not None and vst.scope_depth >= 1:
                            self.diagnostics.error(
                                f"closure may outlive the current function, but it borrows `{vname}`, which is owned by the current function",
                                expr.span,
                                code="E0373",
                                notes=[f"to force the closure to take ownership of `{vname}` (and any other referenced variables), use the `move` keyword"],
                            )
                            break
        if isinstance(expr, IdentExpr):
            st = self._lookup(expr.name)
            if st is not None and st.borrowed_from == "__closure__" and not st.is_move_closure and st.scope_depth >= 1:
                self.diagnostics.error(
                    f"closure may outlive the current function, but it borrows local variables owned by the current function",
                    expr.span,
                    code="E0373",
                )
        if isinstance(expr, RefExpr) and isinstance(expr.operand, IdentExpr):
            st = self._lookup(expr.operand.name)
            if st is not None and st.scope_depth >= 1:
                if not isinstance(st.ty, RefType):
                    self.diagnostics.error(
                        f"cannot return reference to local variable `{expr.operand.name}`",
                        expr.span,
                        code="E0515",
                        notes=["returns a reference to data owned by the current function"],
                    )

    def _check_expr(self, expr: Expr, consume: bool = False, borrow_holder: Optional[str] = None) -> None:
        if isinstance(expr, IdentExpr):
            st = self._lookup(expr.name)
            if st is None:
                return
            if not st.owned:
                self.diagnostics.error(
                    f"use of moved value: `{expr.name}`",
                    expr.span,
                    code="E0382",
                    labels=[DiagnosticLabel(expr.span, "value used here after move")]
                    + ([DiagnosticLabel(st.moved_at, "value moved here", is_primary=False)] if st.moved_at else []),
                )
                return
            if st.moved_fields and consume:
                self.diagnostics.error(
                    f"use of partially moved value: `{expr.name}`",
                    expr.span,
                    code="E0382",
                    notes=[f"partial move occurred in field(s): {', '.join(sorted(st.moved_fields))}"],
                )
                return
            if consume and not self._is_copy_type(st.ty):
                if st.mut_borrow is not None or st.shared_borrows or st.field_mut_borrows or st.field_shared_borrows:
                    self.diagnostics.error(
                        f"cannot move out of `{expr.name}` because it is borrowed",
                        expr.span,
                        code="E0505",
                    )
                    return
                st.owned = False
                st.moved_at = expr.span
            elif (not consume or self._is_copy_type(st.ty)) and st.mut_borrow is not None:
                self.diagnostics.error(
                    f"cannot use `{expr.name}` because it was mutably borrowed",
                    expr.span,
                    code="E0503",
                    labels=[
                        DiagnosticLabel(expr.span, "use of borrowed value"),
                        DiagnosticLabel(st.mut_borrow.span, "borrow of value occurs here", is_primary=False),
                    ],
                )
            return

        if isinstance(expr, FieldExpr):
            fp = self._extract_field_path(expr)
            if fp is not None and fp[1]:
                root_name, parts = fp
                fpath = ".".join(parts)
                st = self._lookup(root_name)
                if st is not None:
                    if not st.owned or self._is_field_moved(st, fpath):
                        self.diagnostics.error(
                            f"use of moved value: `{root_name}.{fpath}`",
                            expr.span,
                            code="E0382",
                        )
                        return
                    fty = self.tc.expr_types.get(id(expr), ERR_TYPE)
                    if consume and not self._is_copy_type(fty):
                        if self.tc._type_implements_trait(st.ty, "Drop"):
                            self.diagnostics.error(
                                f"cannot move out of type `{st.ty}`, which implements the `Drop` trait",
                                expr.span,
                                code="E0509",
                            )
                            return
                        if (
                            st.mut_borrow is not None
                            or st.shared_borrows
                            or any(
                                k == fpath or fpath.startswith(k + ".") or k.startswith(fpath + ".")
                                for k in list(st.field_mut_borrows.keys()) + list(st.field_shared_borrows.keys())
                            )
                        ):
                            self.diagnostics.error(
                                f"cannot move out of `{root_name}.{fpath}` because it is borrowed",
                                expr.span,
                                code="E0505",
                            )
                            return
                        st.moved_fields.add(fpath)
                    return
            self._check_expr(expr.receiver, consume=False)
            return

        if isinstance(expr, RefExpr):
            # Reborrowing: &mut *r or &*r
            if isinstance(expr.operand, DerefExpr) and isinstance(expr.operand.operand, IdentExpr):
                rname = expr.operand.operand.name
                rst = self._lookup(rname)
                if rst is not None and isinstance(rst.ty, RefType):
                    if expr.mutable and not rst.ty.mutable:
                        self.diagnostics.error(
                            f"cannot borrow `*{rname}` as mutable, as it is behind a `&` reference",
                            expr.span,
                            code="E0596",
                        )
                        return
                    # Temporarily treat rst as mutable-capable for reborrow tracking
                    was_mut = rst.mutable
                    if rst.ty.mutable:
                        rst.mutable = True
                    self._borrow_whole(rname, expr.mutable, expr.span, borrow_holder)
                    rst.mutable = was_mut
                    return
            # Field borrow: &s.a or &mut s.a (supports nested s.a.b)
            fp = self._extract_field_path(expr.operand) if isinstance(expr.operand, FieldExpr) else None
            if fp is not None and fp[1]:
                self._borrow_field(
                    fp[0],
                    ".".join(fp[1]),
                    expr.mutable,
                    expr.span,
                    borrow_holder,
                )
                return
            # Index borrow: &v[0] or &mut v[0]
            if isinstance(expr.operand, IndexExpr) and isinstance(expr.operand.receiver, IdentExpr):
                self._check_expr(expr.operand.index, consume=False)
                self._borrow_whole(expr.operand.receiver.name, expr.mutable, expr.span, borrow_holder)
                return
            # Whole-variable borrow: &x or &mut x
            if isinstance(expr.operand, IdentExpr):
                self._borrow_whole(expr.operand.name, expr.mutable, expr.span, borrow_holder)
                return
            self._check_expr(expr.operand, consume=False)
            return

        if isinstance(expr, DerefExpr):
            self._check_expr(expr.operand, consume=False)
            op_ty = self.tc.resolve_tv(self.tc.expr_types.get(id(expr.operand), ERR_TYPE))
            if consume and isinstance(op_ty, RefType) and not self._is_copy_type(op_ty.inner):
                self.diagnostics.error(
                    f"cannot move out of `*{getattr(expr.operand, 'name', 'ref')}` which is behind a {'mutable ' if op_ty.mutable else 'shared '}reference",
                    expr.span,
                    code="E0507",
                )
            elif consume and isinstance(op_ty, (RcType, ArcType)) and not self._is_copy_type(op_ty.element):
                self.diagnostics.error(
                    f"cannot move out of an `{'Rc' if isinstance(op_ty, RcType) else 'Arc'}`",
                    expr.span,
                    code="E0507",
                )
            return

        if isinstance(expr, AssignExpr):
            self._check_expr(expr.value, consume=True)
            if isinstance(expr.target, IdentExpr):
                st = self._lookup(expr.target.name)
                if st is not None:
                    if not st.mutable and st.owned:
                        self.diagnostics.error(
                            f"cannot assign twice to immutable variable `{expr.target.name}`",
                            expr.span,
                            code="E0384",
                            help=f"consider making this binding mutable: `mut {expr.target.name}`",
                        )
                    elif st.mut_borrow is not None or st.shared_borrows or st.field_mut_borrows or st.field_shared_borrows:
                        self.diagnostics.error(
                            f"cannot assign to `{expr.target.name}` because it is borrowed",
                            expr.span,
                            code="E0506",
                        )
                    st.owned = True
                    st.moved_at = None
                    st.moved_fields.clear()
            elif isinstance(expr.target, DerefExpr) and isinstance(expr.target.operand, IdentExpr):
                st = self._lookup(expr.target.operand.name)
                if st is not None:
                    if (isinstance(st.ty, RefType) and not st.ty.mutable) or isinstance(st.ty, (RcType, ArcType)):
                        self.diagnostics.error(
                            f"cannot assign to data in `{expr.target.operand.name}`",
                            expr.span,
                            code="E0594",
                        )
                    elif st.mut_borrow is not None or st.shared_borrows:
                        self.diagnostics.error(
                            f"cannot assign to `*{expr.target.operand.name}` because it is borrowed",
                            expr.span,
                            code="E0506",
                        )
            else:
                self._check_expr(expr.target, consume=False)
            return

        if isinstance(expr, CompoundAssignExpr):
            self._check_expr(expr.value, consume=True)
            if isinstance(expr.target, IdentExpr):
                st = self._lookup(expr.target.name)
                if st is not None:
                    if not st.mutable:
                        self.diagnostics.error(
                            f"cannot assign twice to immutable variable `{expr.target.name}`",
                            expr.span,
                            code="E0384",
                        )
                    if not st.owned:
                        self.diagnostics.error(f"use of moved value: `{expr.target.name}`", expr.span, code="E0382")
                    elif st.mut_borrow is not None or st.shared_borrows:
                        self.diagnostics.error(
                            f"cannot assign to `{expr.target.name}` because it is borrowed",
                            expr.span,
                            code="E0506",
                        )
            else:
                self._check_expr(expr.target, consume=False)
            return

        if isinstance(expr, BinaryExpr):
            self._check_expr(expr.left, consume=False)
            self._check_expr(expr.right, consume=False)
            return

        if isinstance(expr, (UnaryExpr, CastExpr, TryExpr)):
            inner = expr.operand if hasattr(expr, "operand") else expr.expr  # type: ignore
            self._check_expr(inner, consume=False)
            return

        if isinstance(expr, BlockExpr):
            self._check_block(expr)
            return

        if isinstance(expr, IfExpr):
            self._check_expr(expr.condition, consume=False)
            pre = self._snapshot_ownership()
            self._check_block(expr.then_block)
            then_snap = self._snapshot_ownership()

            if expr.else_branch is not None:
                self._restore_ownership(pre)
                if isinstance(expr.else_branch, BlockExpr):
                    self._check_block(expr.else_branch)
                else:
                    self._check_expr(expr.else_branch, consume=True)
                else_snap = self._snapshot_ownership()
                self._merge_ownership([then_snap, else_snap])
            else:
                self._merge_ownership([then_snap, pre])
            return

        if isinstance(expr, MatchExpr):
            self._check_expr(expr.scrutinee, consume=False)
            pre = self._snapshot_ownership()
            arm_snaps = []
            for arm in expr.arms:
                self._restore_ownership(pre)
                self._push_scope()
                self._bind_pattern_vars(arm.pattern)
                if arm.guard:
                    self._check_expr(arm.guard, consume=False)
                self._check_expr(arm.body, consume=True)
                arm_snaps.append(self._snapshot_ownership())
                self._pop_scope()
            if arm_snaps:
                self._merge_ownership(arm_snaps)
            return

        if isinstance(expr, LoopExpr):
            self._check_loop_body(expr.body)
            return

        if isinstance(expr, WhileExpr):
            self._check_expr(expr.condition, consume=False)
            self._check_loop_body(expr.body)
            return

        if isinstance(expr, ForExpr):
            self._check_expr(expr.iterable, consume=True)
            self._push_scope()
            self._bind_pattern_vars(expr.pattern)
            self._check_loop_body(expr.body)
            self._pop_scope()
            return

        if isinstance(expr, ReturnExpr):
            if expr.value is not None:
                self._check_return_value(expr.value)
                self._check_expr(expr.value, consume=True)
            return

        if isinstance(expr, BreakExpr):
            if expr.value is not None:
                self._check_expr(expr.value, consume=True)
            return

        if isinstance(expr, CallExpr):
            handled_closure_ident = False
            if isinstance(expr.callee, IdentExpr):
                cst = self._lookup(expr.callee.name)
                if cst is not None:
                    cty = self.tc.resolve_tv(cst.ty)
                    if isinstance(cty, ClosureType):
                        handled_closure_ident = True
                        ckind = cst.closure_kind or cty.fn_kind
                        if not cst.owned:
                            self.diagnostics.error(
                                f"use of moved value: `{cst.name}`",
                                expr.span,
                                code="E0382",
                            )
                        elif ckind == "FnOnce":
                            cst.owned = False
                            cst.moved_at = expr.span
                        elif ckind == "FnMut" and not cst.mutable:
                            self.diagnostics.error(
                                f"cannot borrow `{cst.name}` as mutable, as it is not declared as mutable",
                                expr.span,
                                code="E0596",
                                help=f"consider changing this to be mutable: `mut {cst.name}`",
                            )
            if not handled_closure_ident:
                self._check_expr(expr.callee, consume=False)
            ret_ty = self.tc.resolve_tv(self.tc.expr_types.get(id(expr), ERR_TYPE))
            arg_holder = borrow_holder if isinstance(ret_ty, RefType) else None
            for a in expr.args:
                self._check_expr(a, consume=True, borrow_holder=arg_holder)
            return

        if isinstance(expr, MethodCallExpr):
            consume_rec = expr.method.startswith("into_")
            is_mut_method = expr.method in MUTATING_METHODS or self._method_takes_mut_self(expr)
            if is_mut_method and isinstance(expr.receiver, IdentExpr):
                st = self._lookup(expr.receiver.name)
                rec_ty = self.tc.resolve_tv(st.ty) if st is not None else None
                if isinstance(rec_ty, RefType) and rec_ty.mutable:
                    self._check_expr(expr.receiver, consume=False)
                else:
                    # Mutating method borrows receiver as &mut self for the call
                    self._borrow_whole(expr.receiver.name, True, expr.span, borrow_holder=None)
            else:
                self._check_expr(expr.receiver, consume=consume_rec)
            for a in expr.args:
                self._check_expr(a, consume=True)
            return

        if isinstance(expr, IndexExpr):
            self._check_expr(expr.receiver, consume=False)
            self._check_expr(expr.index, consume=False)
            return

        if isinstance(expr, (TupleExpr, ArrayExpr)):
            for el in expr.elements:
                self._check_expr(el, consume=True, borrow_holder=borrow_holder)
            return

        if isinstance(expr, RepeatArrayExpr):
            self._check_expr(expr.value, consume=True)
            self._check_expr(expr.count, consume=False)
            return

        if isinstance(expr, StructInitExpr):
            for f in expr.fields:
                if f.value is not None:
                    self._check_expr(f.value, consume=True, borrow_holder=borrow_holder)
                else:
                    st = self._lookup(f.name)
                    if st is not None:
                        if not st.owned:
                            self.diagnostics.error(f"use of moved value: `{f.name}`", f.span, code="E0382")
                        elif not self._is_copy_type(st.ty):
                            st.owned = False
                            st.moved_at = f.span
            if expr.rest is not None:
                self._check_expr(expr.rest, consume=True)
            return

        if isinstance(expr, RangeExpr):
            if expr.start:
                self._check_expr(expr.start, consume=False)
            if expr.end:
                self._check_expr(expr.end, consume=False)
            return

        if isinstance(expr, AwaitExpr):
            self._check_expr(expr.expr, consume=True)
            return
        if isinstance(expr, AsyncBlockExpr):
            self._check_block(expr.body)
            return
        if isinstance(expr, ClosureExpr):
            param_names = {
                p.pattern.name for p in expr.params if isinstance(p.pattern, IdentPattern)
            }
            used_vars = self._collect_used_vars(expr.body) - param_names
            mutated_vars = self._collect_mutated_vars(expr.body) - param_names
            captured_inner: List[Tuple[str, RustType, bool]] = []
            cty_info = self.tc.closure_info.get(id(expr))
            for vname in sorted(used_vars):
                vst = self._lookup(vname)
                if vst is None:
                    continue
                cap_mode = None
                if cty_info is not None:
                    for cn, _, cm in cty_info.captures:
                        if cn == vname:
                            cap_mode = cm
                            break
                if expr.is_move or cap_mode == "move":
                    if not vst.owned:
                        self.diagnostics.error(f"use of moved value: `{vname}`", expr.span, code="E0382")
                    elif not self._is_copy_type(vst.ty):
                        if vst.mut_borrow is not None or vst.shared_borrows:
                            self.diagnostics.error(
                                f"cannot move out of `{vname}` because it is borrowed",
                                expr.span,
                                code="E0505",
                            )
                        else:
                            vst.owned = False
                            vst.moved_at = expr.span
                    captured_inner.append((vname, vst.ty, True))
                else:
                    is_mut = (cap_mode == "mut_ref") if cap_mode is not None else (vname in mutated_vars)
                    self._borrow_whole(vname, is_mut, expr.span, borrow_holder)
                    captured_inner.append((vname, vst.ty, is_mut))
            self._push_scope()
            for cn, cty_v, cmut in captured_inner:
                self._scopes[-1][cn] = VarState(name=cn, ty=cty_v, mutable=cmut, scope_depth=self._scope_depth, decl_span=expr.span, owned=True)
            for p in expr.params:
                self._bind_pattern_vars(p.pattern)
            self._check_expr(expr.body, consume=True)
            self._pop_scope()
            return

        if isinstance(expr, MacroCallExpr):
            consume_args = expr.name == "vec"
            for a in expr.args:
                self._check_expr(a, consume=consume_args)
            return

    def _check_loop_body(self, body: BlockExpr) -> None:
        pre = self._snapshot_ownership()
        self._check_block(body)
        # If an outer variable was owned before the loop and moved inside the loop,
        # a second iteration would use a moved value (E0382).
        for depth, sc in enumerate(self._scopes):
            if depth >= len(pre):
                continue
            for k, vst in sc.items():
                if k in pre[depth]:
                    was_owned, _, _ = pre[depth][k]
                    if was_owned and not vst.owned:
                        self.diagnostics.error(
                            f"use of moved value: `{k}`",
                            vst.moved_at or body.span,
                            code="E0382",
                            notes=["value moved here, in previous iteration of loop"],
                        )

    def _borrow_whole(self, var_name: str, mutable: bool, span: Span, borrow_holder: Optional[str]) -> None:
        st = self._lookup(var_name)
        if st is None:
            return
        if not st.owned:
            self.diagnostics.error(f"borrow of moved value: `{var_name}`", span, code="E0382")
            return
        if st.moved_fields:
            self.diagnostics.error(f"borrow of partially moved value: `{var_name}`", span, code="E0382")
            return
        if mutable:
            if not st.mutable:
                self.diagnostics.error(
                    f"cannot borrow `{var_name}` as mutable, as it is not declared as mutable",
                    span,
                    code="E0596",
                    help=f"consider changing this to be mutable: `mut {var_name}`",
                )
                return
            if st.mut_borrow is not None:
                self.diagnostics.error(
                    f"cannot borrow `{var_name}` as mutable more than once at a time",
                    span,
                    code="E0499",
                    labels=[
                        DiagnosticLabel(span, "second mutable borrow occurs here"),
                        DiagnosticLabel(st.mut_borrow.span, "first mutable borrow occurs here", is_primary=False),
                    ],
                )
                return
            if st.shared_borrows or st.field_shared_borrows or st.field_mut_borrows:
                first_span = (
                    st.shared_borrows[0].span
                    if st.shared_borrows
                    else (
                        next(iter(st.field_mut_borrows.values())).span
                        if st.field_mut_borrows
                        else next(iter(st.field_shared_borrows.values()))[0].span
                    )
                )
                self.diagnostics.error(
                    f"cannot borrow `{var_name}` as mutable because it is also borrowed as immutable",
                    span,
                    code="E0502",
                    labels=[
                        DiagnosticLabel(span, "mutable borrow occurs here"),
                        DiagnosticLabel(first_span, "prior borrow occurs here", is_primary=False),
                    ],
                )
                return
            st.mut_borrow = BorrowRecord(borrow_holder, True, span, self._scope_depth)
        else:
            if st.mut_borrow is not None or st.field_mut_borrows:
                first_span = (
                    st.mut_borrow.span
                    if st.mut_borrow
                    else next(iter(st.field_mut_borrows.values())).span
                )
                self.diagnostics.error(
                    f"cannot borrow `{var_name}` as immutable because it is also borrowed as mutable",
                    span,
                    code="E0502",
                    labels=[
                        DiagnosticLabel(span, "immutable borrow occurs here"),
                        DiagnosticLabel(first_span, "mutable borrow occurs here", is_primary=False),
                    ],
                )
                return
            st.shared_borrows.append(BorrowRecord(borrow_holder, False, span, self._scope_depth))

    def _collect_mutated_vars(self, node: object) -> Set[str]:
        muts: Set[str] = set()
        if isinstance(node, (AssignExpr, CompoundAssignExpr)):
            root = self._extract_borrow_root(node.target)
            if root:
                muts.add(root)
            muts |= self._collect_mutated_vars(node.value)
        elif isinstance(node, RefExpr) and node.mutable:
            root = self._extract_borrow_root(node.operand)
            if root:
                muts.add(root)
        elif isinstance(node, MethodCallExpr) and (node.method in MUTATING_METHODS or self._method_takes_mut_self(node)):
            root = self._extract_borrow_root(node.receiver)
            if root:
                muts.add(root)
            for a in node.args:
                muts |= self._collect_mutated_vars(a)
        elif isinstance(node, list):
            for x in node:
                muts |= self._collect_mutated_vars(x)
        elif hasattr(node, "__dataclass_fields__"):
            for fname in node.__dataclass_fields__:  # type: ignore
                if fname != "span":
                    muts |= self._collect_mutated_vars(getattr(node, fname))
        return muts

    def _borrow_field(
        self,
        var_name: str,
        field_name: str,
        mutable: bool,
        span: Span,
        borrow_holder: Optional[str],
    ) -> None:
        st = self._lookup(var_name)
        if st is None:
            return
        if not st.owned or self._is_field_moved(st, field_name):
            self.diagnostics.error(f"borrow of moved value: `{var_name}.{field_name}`", span, code="E0382")
            return
        if mutable:
            if not st.mutable:
                self.diagnostics.error(
                    f"cannot borrow `{var_name}.{field_name}` as mutable, as `{var_name}` is not declared as mutable",
                    span,
                    code="E0596",
                )
                return
            if st.mut_borrow is not None or field_name in st.field_mut_borrows:
                self.diagnostics.error(
                    f"cannot borrow `{var_name}.{field_name}` as mutable more than once at a time",
                    span,
                    code="E0499",
                )
                return
            if st.shared_borrows or st.field_shared_borrows.get(field_name):
                self.diagnostics.error(
                    f"cannot borrow `{var_name}.{field_name}` as mutable because it is also borrowed as immutable",
                    span,
                    code="E0502",
                )
                return
            st.field_mut_borrows[field_name] = BorrowRecord(borrow_holder, True, span, self._scope_depth, field_name)
        else:
            if st.mut_borrow is not None or field_name in st.field_mut_borrows:
                self.diagnostics.error(
                    f"cannot borrow `{var_name}.{field_name}` as immutable because it is also borrowed as mutable",
                    span,
                    code="E0502",
                )
                return
            st.field_shared_borrows.setdefault(field_name, []).append(
                BorrowRecord(borrow_holder, False, span, self._scope_depth, field_name)
            )


    def _method_takes_mut_self(self, expr: MethodCallExpr) -> bool:
        origin = getattr(self.tc, "dyn_method_origins", {}).get(id(expr))
        if origin is not None:
            tdef = self.tc.trait_defs.get(origin)
            if tdef is not None:
                for m in tdef.methods:
                    if m.name == expr.method and m.params:
                        p0 = m.params[0]
                        return bool(p0.is_ref_self and p0.is_mut_self)
        rec_ty = self.tc.expr_types.get(id(expr.receiver))
        if rec_ty is not None:
            rec_ty = self.tc.resolve_tv(rec_ty)
            while isinstance(rec_ty, (RefType, BoxType)):
                rec_ty = self.tc.resolve_tv(rec_ty.inner if isinstance(rec_ty, RefType) else rec_ty.element)
            tname = None
            if isinstance(rec_ty, StructType):
                tname = rec_ty.name
            elif isinstance(rec_ty, EnumType):
                tname = rec_ty.name
            if tname:
                sig = self.tc.methods.get(tname, {}).get(expr.method)
                if sig is not None:
                    return bool(sig.has_self and sig.self_ref and sig.self_mut)
        return False

    def _is_copy_type(self, ty: RustType) -> bool:
        ty = self.tc.resolve_tv(ty)
        if isinstance(ty, TypeVar):
            return ty.kind in ("int", "float")
        if isinstance(ty, (BoxType, RcType, ArcType)):
            return False
        return ty.is_copy()
