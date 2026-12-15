"""Type checker, type inference (unification), and method resolution for py-rust."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .ast_nodes import (
    ArrayExpr,
    ArrayType as ASTArrayType,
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
    FnType as ASTFnType,
    FnTraitType as ASTFnTraitType,
    DynTraitType as ASTDynTraitType,
    ImplTraitType as ASTImplTraitType,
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
    LiteralExpr,
    LiteralPattern,
    LoopExpr,
    MacroCallExpr,
    MatchExpr,
    MethodCallExpr,
    ModDef,
    NeverType as ASTNeverType,
    OrPattern,
    PathExpr,
    PathType as ASTPathType,
    Pattern,
    RangeExpr,
    RangePattern,
    RefExpr,
    RefPattern,
    RefType as ASTRefType,
    RepeatArrayExpr,
    ReturnExpr,
    SliceType as ASTSliceType,
    StructDef,
    StructInitExpr,
    StructPattern,
    TraitDef,
    TryExpr,
    TupleExpr,
    TuplePattern,
    TupleType as ASTTupleType,
    TypeAlias,
    TypeExpr,
    UnaryExpr,
    UnitType as ASTUnitType,
    WhileExpr,
    WildcardPattern,
)
from .diagnostics import DiagnosticBag, Span
from .resolver import NameResolver
from .types import (
    BOOL,
    CHAR,
    ERR_TYPE,
    F32,
    F64,
    I32,
    I64,
    NEVER,
    PRIMITIVE_MAP,
    STR,
    STRING,
    UNIT,
    USIZE,
    ArrayType,
    ClosureType,
    DynTraitType,
    EnumType,
    ErrorType,
    FnType,
    NeverType,
    OptionType,
    PollType,
    FutureType,
    PrimitiveType,
    RangeType,
    RefType,
    ResultType,
    RustType,
    SliceType,
    StringType,
    StructType,
    TupleType,
    TypeParamType,
    TypeVar,
    UnitType,
    ArcType,
    BoxType,
    HashMapType,
    RcType,
    WeakType,
    HashSetType,
    VecType,
)


@dataclass
class FnSig:
    name: str
    type_params: List[str]
    params: List[Tuple[str, RustType]]
    ret_type: RustType
    has_self: bool = False
    self_mut: bool = False
    self_ref: bool = False
    node: Optional[FnDef] = None
    type_param_bounds: Dict[str, List[str]] = field(default_factory=dict)
    fn_trait_bounds: Dict[str, ClosureType] = field(default_factory=dict)


class TypeChecker:
    """Hindley-Milner-inspired local type inference and type checker for Rust."""

    def __init__(self, resolver: NameResolver, diagnostics: Optional[DiagnosticBag] = None) -> None:
        self.resolver = resolver
        self.diagnostics = diagnostics if diagnostics is not None else resolver.diagnostics
        self._next_tvar = 1
        self.expr_types: Dict[int, RustType] = {}
        self.var_types: Dict[str, RustType] = {}  # active scope stack via dicts
        self.fn_sigs: Dict[str, FnSig] = {}
        self.struct_defs: Dict[str, Tuple[StructDef, StructType]] = {}
        self.enum_defs: Dict[str, Tuple[EnumDef, EnumType]] = {}
        self.type_aliases: Dict[str, RustType] = {}
        self.trait_defs: Dict[str, TraitDef] = {}
        self.methods: Dict[str, Dict[str, FnSig]] = {}  # type_name -> {method_name -> FnSig}
        self.trait_impls: Dict[str, Set[str]] = {}  # type_name -> set of implemented trait names
        self.generic_trait_impls: List[Tuple[str, ImplBlock, RustType, Dict[str, List[str]]]] = []
        self._seen_trait_impls: Set[Tuple[str, str]] = set()
        self._pending_supertrait_checks: List[Tuple[RustType, str, Span]] = []
        self.associated_types: Dict[str, Dict[str, RustType]] = {}  # type_name -> {assoc_name -> RustType}
        self._current_assoc_types: Dict[str, RustType] = {}
        self.monomorph_calls: Dict[int, Dict[str, RustType]] = {}
        self.closure_info: Dict[int, ClosureType] = {}
        self.dyn_method_origins: Dict[int, str] = {}
        self._checked_dyn_traits: set = set()
        self._current_fn_trait_bounds: Dict[str, ClosureType] = {}
        self._in_async_depth: int = 0
        self._current_ret_type: RustType = UNIT
        self._current_self_type: Optional[RustType] = None
        self._loop_break_types: List[List[RustType]] = []
        self._env_stack: List[Dict[str, RustType]] = [{}]

    def fresh_var(self, kind: str = "any") -> TypeVar:
        tv = TypeVar(self._next_tvar, kind=kind)
        self._next_tvar += 1
        return tv

    def resolve_tv(self, ty: RustType) -> RustType:
        while isinstance(ty, TypeVar) and ty.resolved is not None:
            ty = ty.resolved
        return ty

    def finalize_type(self, ty: RustType) -> RustType:
        ty = self.resolve_tv(ty)
        if isinstance(ty, TypeVar):
            if ty.kind == "int":
                ty.resolved = I32
                return I32
            if ty.kind == "float":
                ty.resolved = F64
                return F64
            return ty
        if isinstance(ty, RefType):
            return RefType(ty.mutable, self.finalize_type(ty.inner), ty.lifetime)
        if isinstance(ty, TupleType):
            return TupleType(tuple(self.finalize_type(e) for e in ty.elements))
        if isinstance(ty, ArrayType):
            return ArrayType(self.finalize_type(ty.element), ty.length)
        if isinstance(ty, SliceType):
            return SliceType(self.finalize_type(ty.element))
        if isinstance(ty, VecType):
            return VecType(self.finalize_type(ty.element))
        if isinstance(ty, BoxType):
            return BoxType(self.finalize_type(ty.element))
        if isinstance(ty, RcType):
            return RcType(self.finalize_type(ty.element))
        if isinstance(ty, ArcType):
            return ArcType(self.finalize_type(ty.element))
        if isinstance(ty, WeakType):
            return WeakType(self.finalize_type(ty.element), ty.is_sync)
        if isinstance(ty, HashMapType):
            return HashMapType(self.finalize_type(ty.key), self.finalize_type(ty.value))
        if isinstance(ty, HashSetType):
            return HashSetType(self.finalize_type(ty.element))
        if isinstance(ty, OptionType):
            return OptionType(self.finalize_type(ty.element))
        if isinstance(ty, PollType):
            return PollType(self.finalize_type(ty.element))
        if isinstance(ty, FutureType):
            return FutureType(self.finalize_type(ty.output), ty.is_send)
        if isinstance(ty, ResultType):
            return ResultType(self.finalize_type(ty.ok_type), self.finalize_type(ty.err_type))
        if isinstance(ty, RangeType):
            return RangeType(self.finalize_type(ty.element), ty.inclusive)
        if isinstance(ty, FnType):
            return FnType(tuple(self.finalize_type(p) for p in ty.params), self.finalize_type(ty.ret_type))
        if isinstance(ty, ClosureType):
            return ClosureType(
                tuple(self.finalize_type(p) for p in ty.params),
                self.finalize_type(ty.ret_type),
                tuple((n, self.finalize_type(t), m) for n, t, m in ty.captures),
                ty.fn_kind,
            )
        if isinstance(ty, StructType):
            return StructType(
                name=ty.name,
                fields={k: self.finalize_type(v) for k, v in ty.fields.items()},
                tuple_fields=[self.finalize_type(t) for t in ty.tuple_fields],
                type_args=tuple(self.finalize_type(a) for a in ty.type_args),
                derives_copy=ty.derives_copy,
                is_tuple_struct=ty.is_tuple_struct,
                is_unit_struct=ty.is_unit_struct,
            )
        if isinstance(ty, EnumType):
            return EnumType(
                name=ty.name,
                variants={k: [self.finalize_type(t) for t in v] for k, v in ty.variants.items()},
                struct_variants={
                    k: {fk: self.finalize_type(fv) for fk, fv in v.items()}
                    for k, v in ty.struct_variants.items()
                },
                type_args=tuple(self.finalize_type(a) for a in ty.type_args),
                derives_copy=ty.derives_copy,
            )
        return ty

    def _push_env(self) -> None:
        self._env_stack.append({})

    def _pop_env(self) -> None:
        self._env_stack.pop()

    def _bind_var(self, name: str, ty: RustType) -> None:
        self._env_stack[-1][name] = ty

    def _lookup_var(self, name: str) -> Optional[RustType]:
        for env in reversed(self._env_stack):
            if name in env:
                return env[name]
        return None

    def check_crate(self, crate: Crate) -> None:
        # Pass 1: Register structs, enums, type aliases, constants, function signatures, impls
        self._register_items(crate.items, prefix="")
        self._check_supertrait_obligations()
        # Pass 2: Type check function bodies and constants
        self._check_items(crate.items, prefix="")
        # Pass 3: Finalize all inferred types (defaulting ?int -> i32, ?float -> f64)
        for nid, ty in list(self.expr_types.items()):
            self.expr_types[nid] = self.finalize_type(ty)

    def _register_items(self, items: List[Item], prefix: str) -> None:
        for item in items:
            if isinstance(item, StructDef):
                tp_names = [tp.name for tp in item.generics.type_params] if item.generics else []
                tp_map = {n: TypeParamType(n) for n in tp_names}
                fields = {f.name: self._eval_type_expr(f.type_ann, tp_map) for f in item.fields}
                t_fields = [self._eval_type_expr(tf, tp_map) for tf in item.tuple_fields]
                st = StructType(
                    name=item.name,
                    fields=fields,
                    tuple_fields=t_fields,
                    type_args=tuple(tp_map[n] for n in tp_names),
                    derives_copy=False,
                    is_tuple_struct=item.is_tuple_struct,
                    is_unit_struct=item.is_unit_struct,
                )
                # Auto-derive Copy if all fields are Copy (or unit struct)
                all_vals = list(fields.values()) + t_fields
                if all(v.is_copy() for v in all_vals) and not tp_names:
                    st.derives_copy = True
                self.struct_defs[item.name] = (item, st)
            elif isinstance(item, EnumDef):
                tp_names = [tp.name for tp in item.generics.type_params] if item.generics else []
                tp_map = {n: TypeParamType(n) for n in tp_names}
                variants: Dict[str, List[RustType]] = {}
                s_variants: Dict[str, Dict[str, RustType]] = {}
                for v in item.variants:
                    if v.struct_fields:
                        s_variants[v.name] = {sf.name: self._eval_type_expr(sf.type_ann, tp_map) for sf in v.struct_fields}
                    else:
                        variants[v.name] = [self._eval_type_expr(tf, tp_map) for tf in v.tuple_fields]
                et = EnumType(
                    name=item.name,
                    variants=variants,
                    struct_variants=s_variants,
                    type_args=tuple(tp_map[n] for n in tp_names),
                    derives_copy=all(
                        t.is_copy()
                        for lst in variants.values()
                        for t in lst
                    )
                    and all(
                        t.is_copy()
                        for d in s_variants.values()
                        for t in d.values()
                    )
                    and not tp_names,
                )
                self.enum_defs[item.name] = (item, et)
            elif isinstance(item, TraitDef):
                self.trait_defs[item.name] = item
            elif isinstance(item, TypeAlias):
                self.type_aliases[item.name] = self._eval_type_expr(item.target, {})
            elif isinstance(item, FnDef):
                sig = self._build_fn_sig(item)
                full_name = f"{prefix}{item.name}" if prefix else item.name
                self.fn_sigs[full_name] = sig
                if prefix:
                    self.fn_sigs.setdefault(item.name, sig)
            elif isinstance(item, ConstDef):
                cty = self._eval_type_expr(item.type_ann, {})
                self._bind_var(item.name, cty)
            elif isinstance(item, ImplBlock):
                impl_tp_names = [tp.name for tp in item.generics.type_params] if item.generics else []
                impl_tp_map: Dict[str, RustType] = {n: TypeParamType(n) for n in impl_tp_names}
                target_ty = self._eval_type_expr(item.target_type, impl_tp_map)
                target_name = self._type_key(target_ty)
                self._current_self_type = target_ty
                is_generic_impl = isinstance(target_ty, TypeParamType) or (
                    isinstance(target_ty, (StructType, EnumType))
                    and any(isinstance(a, TypeParamType) for a in target_ty.type_args)
                )
                impl_bounds: Dict[str, List[str]] = {}
                if item.generics:
                    for tp in item.generics.type_params:
                        bnames = [b.segments[-1].name for b in tp.bounds if isinstance(b, ASTPathType) and b.segments]
                        if bnames:
                            impl_bounds.setdefault(tp.name, []).extend(bnames)
                for pred in getattr(item, "where_clause", []):
                    if not pred.is_lifetime:
                        bnames = [b.segments[-1].name for b in pred.bounds if isinstance(b, ASTPathType) and b.segments]
                        if bnames:
                            impl_bounds.setdefault(pred.subject, []).extend(bnames)

                if item.trait_path:
                    t_name = item.trait_path.segments[-1].name
                    if is_generic_impl:
                        self.generic_trait_impls.append((t_name, item, target_ty, impl_bounds))
                    else:
                        key = (t_name, target_name)
                        if key in self._seen_trait_impls:
                            self.diagnostics.error(
                                f"conflicting implementations of trait `{t_name}` for type `{target_ty}`",
                                item.span,
                                code="E0119",
                            )
                        else:
                            self._seen_trait_impls.add(key)
                            self.trait_impls.setdefault(target_name, set()).add(t_name)
                            if t_name == "Drop":
                                if isinstance(target_ty, (StructType, EnumType)):
                                    target_ty.derives_copy = False
                                if target_name in self.struct_defs:
                                    self.struct_defs[target_name][1].derives_copy = False
                                if target_name in self.enum_defs:
                                    self.enum_defs[target_name][1].derives_copy = False
                            self._pending_supertrait_checks.append((target_ty, t_name, item.span))
                    # Inherit default trait methods omitted by this impl
                    if t_name in self.trait_defs:
                        existing_names = {m.name for m in item.items}
                        for req in self.trait_defs[t_name].methods:
                            if req.body is not None and req.name not in existing_names:
                                item.items.append(copy.deepcopy(req))
                if getattr(item, "associated_types", None):
                    at_map = self.associated_types.setdefault(target_name, {})
                    for aname, aty_expr in item.associated_types.items():
                        at_map[aname] = self._eval_type_expr(aty_expr, impl_tp_map)
                    self._current_assoc_types = at_map
                m_map = self.methods.setdefault(target_name, {})
                for m in item.items:
                    sig = self._build_fn_sig(m, self_ty=target_ty, extra_tp_map=impl_tp_map)
                    m_map[m.name] = sig
                self._current_self_type = None
                self._current_assoc_types = {}
            elif isinstance(item, ModDef) and item.items is not None:
                self._register_items(item.items, prefix=f"{prefix}{item.name}::")

    def _type_key(self, ty: RustType) -> str:
        if isinstance(ty, StructType):
            return ty.name
        if isinstance(ty, EnumType):
            return ty.name
        if isinstance(ty, PrimitiveType):
            return ty.name
        if isinstance(ty, StringType):
            return "String"
        if isinstance(ty, VecType):
            return "Vec"
        return str(ty)

    def _build_fn_sig(self, fn: FnDef, self_ty: Optional[RustType] = None, extra_tp_map: Optional[Dict[str, RustType]] = None) -> FnSig:
        tp_names = [tp.name for tp in fn.generics.type_params] if fn.generics else []
        tp_bounds: Dict[str, List[str]] = {}
        fn_trait_bounds: Dict[str, ClosureType] = {}
        def _collect_bounds(tp_name: str, bounds_list):
            for b in bounds_list:
                if isinstance(b, ASTPathType) and b.segments:
                    tp_bounds.setdefault(tp_name, []).append(b.segments[-1].name)
                elif isinstance(b, ASTFnTraitType):
                    tp_bounds.setdefault(tp_name, []).append(b.trait_name)
                    fn_trait_bounds[tp_name] = ClosureType(
                        tuple(self._eval_type_expr(p, {}) for p in b.params),
                        self._eval_type_expr(b.ret_type, {}),
                        (),
                        b.trait_name,
                    )
        if fn.generics:
            for tp in fn.generics.type_params:
                _collect_bounds(tp.name, tp.bounds)
        for pred in getattr(fn, "where_clause", []):
            if not pred.is_lifetime:
                _collect_bounds(pred.subject, pred.bounds)
        tp_map: Dict[str, RustType] = {}
        if extra_tp_map:
            tp_map.update(extra_tp_map)
        for n in tp_names:
            tp_map[n] = TypeParamType(n, tuple(tp_bounds.get(n, [])))
        if self_ty is not None:
            tp_map["Self"] = self_ty
        params: List[Tuple[str, RustType]] = []
        has_self = False
        self_mut = False
        self_ref = False
        for p in fn.params:
            if p.is_self:
                has_self = True
                self_mut = p.is_mut_self
                self_ref = p.is_ref_self
                st = self_ty or UNIT
                pty = RefType(p.is_mut_self, st) if p.is_ref_self else st
                params.append(("self", pty))
            else:
                pname = p.pattern.name if isinstance(p.pattern, IdentPattern) else "_"
                pty = self._eval_type_expr(p.type_ann, tp_map) if p.type_ann else self.fresh_var()
                params.append((pname, pty))
        ret = self._eval_type_expr(fn.ret_type, tp_map) if fn.ret_type else UNIT
        if getattr(fn, "is_async", False):
            ret = FutureType(ret)
        return FnSig(
            name=fn.name,
            type_params=tp_names,
            params=params,
            ret_type=ret,
            has_self=has_self,
            self_mut=self_mut,
            self_ref=self_ref,
            node=fn,
            type_param_bounds=tp_bounds,
            fn_trait_bounds=fn_trait_bounds,
        )

    def _eval_type_expr(self, ty: Optional[TypeExpr], tp_map: Dict[str, RustType]) -> RustType:
        if ty is None:
            return UNIT
        if isinstance(ty, ASTUnitType):
            return UNIT
        if isinstance(ty, ASTNeverType):
            return NEVER
        if isinstance(ty, ASTRefType):
            return RefType(ty.mutable, self._eval_type_expr(ty.inner, tp_map), ty.lifetime)
        if isinstance(ty, ASTTupleType):
            return TupleType(tuple(self._eval_type_expr(e, tp_map) for e in ty.elements))
        if isinstance(ty, ASTArrayType):
            return ArrayType(self._eval_type_expr(ty.element, tp_map), ty.length)
        if isinstance(ty, ASTSliceType):
            return SliceType(self._eval_type_expr(ty.element, tp_map))
        if isinstance(ty, ASTFnType):
            return FnType(
                tuple(self._eval_type_expr(p, tp_map) for p in ty.params),
                self._eval_type_expr(ty.ret_type, tp_map),
            )
        if isinstance(ty, ASTFnTraitType):
            return ClosureType(
                tuple(self._eval_type_expr(p, tp_map) for p in ty.params),
                self._eval_type_expr(ty.ret_type, tp_map),
                (),
                ty.trait_name,
            )
        if isinstance(ty, ASTDynTraitType):
            for b in ty.bounds:
                if isinstance(b, ASTFnTraitType):
                    return self._eval_type_expr(b, tp_map)
            primary_name: Optional[str] = None
            assoc_bindings: List[Tuple[str, RustType]] = []
            auto_traits: List[str] = []
            for b in ty.bounds:
                if isinstance(b, ASTPathType) and b.segments:
                    bname = b.segments[-1].name
                    if bname in ("Send", "Sync"):
                        if bname not in auto_traits:
                            auto_traits.append(bname)
                    elif primary_name is None:
                        primary_name = bname
                        for aname, aty_expr in getattr(b.segments[-1], "assoc_bindings", []):
                            assoc_bindings.append((aname, self._eval_type_expr(aty_expr, tp_map)))
            if primary_name is None:
                if auto_traits:
                    primary_name = auto_traits[0]
                    auto_traits = auto_traits[1:]
                else:
                    return ERR_TYPE
            lt = ty.lifetimes[0] if ty.lifetimes else None
            self._check_dyn_compatible(primary_name, assoc_bindings, ty.span)
            return DynTraitType(primary_name, tuple(assoc_bindings), tuple(auto_traits), lt)
        if isinstance(ty, ASTImplTraitType):
            for b in ty.bounds:
                if isinstance(b, ASTFnTraitType):
                    return self._eval_type_expr(b, tp_map)
                if isinstance(b, ASTPathType) and b.segments and b.segments[-1].name == "Future":
                    out_ty: RustType = UNIT
                    for aname, aty_expr in getattr(b.segments[-1], "assoc_bindings", []):
                        if aname == "Output":
                            out_ty = self._eval_type_expr(aty_expr, tp_map)
                    return FutureType(out_ty)
            if ty.bounds:
                return self._eval_type_expr(ty.bounds[0], tp_map)
            return UNIT
        if isinstance(ty, ASTPathType):
            if len(ty.segments) == 2 and ty.segments[0].name == "Self":
                assoc = ty.segments[1].name
                if assoc in self._current_assoc_types:
                    return self._current_assoc_types[assoc]
            name = ty.segments[-1].name
            if name == "Self" and self._current_self_type is not None:
                return self._current_self_type
            if name in tp_map:
                return tp_map[name]
            if name in PRIMITIVE_MAP:
                return PRIMITIVE_MAP[name]
            if name in self.type_aliases:
                return self.type_aliases[name]
            args = [self._eval_type_expr(a, tp_map) for a in ty.segments[-1].generic_args]
            if name == "Vec":
                return VecType(args[0] if args else self.fresh_var())
            if name == "Box":
                return BoxType(args[0] if args else self.fresh_var())
            if name == "Rc":
                return RcType(args[0] if args else self.fresh_var())
            if name == "Arc":
                return ArcType(args[0] if args else self.fresh_var())
            if name == "Weak":
                return WeakType(args[0] if args else self.fresh_var(), is_sync=self.resolver.sync_weak_imported)
            if name == "HashMap":
                return HashMapType(
                    args[0] if len(args) > 0 else self.fresh_var(),
                    args[1] if len(args) > 1 else self.fresh_var(),
                )
            if name == "HashSet":
                return HashSetType(args[0] if args else self.fresh_var())
            if name == "Option":
                return OptionType(args[0] if args else self.fresh_var())
            if name == "Poll":
                return PollType(args[0] if args else self.fresh_var())
            if name == "Context":
                return StructType("Context", fields={}, derives_copy=False)
            if name == "Waker":
                return StructType("Waker", fields={}, derives_copy=False)
            if name == "Pin":
                return args[0] if args else UNIT
            if name == "Result":
                return ResultType(
                    args[0] if len(args) > 0 else self.fresh_var(),
                    args[1] if len(args) > 1 else self.fresh_var(),
                )
            if name == "AssertUnwindSafe":
                inner = args[0] if args else self.fresh_var()
                return StructType("AssertUnwindSafe", tuple_fields=(inner,), is_tuple_struct=True)
            if name in self.struct_defs:
                sdef, st = self.struct_defs[name]
                if args and sdef.generics:
                    sub = {tp.name: a for tp, a in zip(sdef.generics.type_params, args)}
                    return st.substitute(sub)
                return st
            if name in self.enum_defs:
                edef, et = self.enum_defs[name]
                if args and edef.generics:
                    sub = {tp.name: a for tp, a in zip(edef.generics.type_params, args)}
                    return et.substitute(sub)
                return et
        return ERR_TYPE

    def _check_items(self, items: List[Item], prefix: str) -> None:
        for item in items:
            if isinstance(item, FnDef) and item.body is not None:
                full_name = f"{prefix}{item.name}" if prefix else item.name
                sig = self.fn_sigs.get(full_name) or self.fn_sigs.get(item.name)
                if sig:
                    self._check_fn(item, sig)
            elif isinstance(item, ImplBlock):
                impl_tp_names = [tp.name for tp in item.generics.type_params] if item.generics else []
                impl_tp_map: Dict[str, RustType] = {n: TypeParamType(n) for n in impl_tp_names}
                target_ty = self._eval_type_expr(item.target_type, impl_tp_map)
                target_name = self._type_key(target_ty)
                self._current_self_type = target_ty
                for m in item.items:
                    if m.body is not None:
                        sig = self.methods[target_name][m.name]
                        self._check_fn(m, sig)
                self._current_self_type = None
                self._current_assoc_types = {}
            elif isinstance(item, ConstDef):
                val_ty = self._check_expr(item.value)
                ann_ty = self._eval_type_expr(item.type_ann, {})
                self.unify(ann_ty, val_ty, item.value.span)
            elif isinstance(item, ModDef) and item.items is not None:
                self._check_items(item.items, prefix=f"{prefix}{item.name}::")

    def _check_fn(self, fn: FnDef, sig: FnSig) -> None:
        self._push_env()
        prev_ret = self._current_ret_type
        prev_fn_bounds = self._current_fn_trait_bounds
        inner_ret = sig.ret_type.output if (getattr(fn, "is_async", False) and isinstance(sig.ret_type, FutureType)) else sig.ret_type
        self._current_ret_type = inner_ret
        self._current_fn_trait_bounds = sig.fn_trait_bounds
        if getattr(fn, "is_async", False):
            self._in_async_depth += 1
        for p, (_, pty) in zip(fn.params, sig.params):
            self._bind_pattern_type(p.pattern, pty)
        if fn.body is not None:
            body_ty = self._check_block(fn.body, expected=inner_ret)
            if not isinstance(self.resolve_tv(body_ty), NeverType):
                self.unify(inner_ret, body_ty, fn.body.span)
        if getattr(fn, "is_async", False):
            self._in_async_depth -= 1
        self._current_ret_type = prev_ret
        self._current_fn_trait_bounds = prev_fn_bounds
        self._pop_env()

    def _bind_pattern_type(self, pat: Pattern, ty: RustType) -> None:
        ty = self.resolve_tv(ty)
        self.expr_types[id(pat)] = ty
        if isinstance(pat, IdentPattern):
            self._bind_var(pat.name, ty)
        elif isinstance(pat, WildcardPattern):
            pass
        elif isinstance(pat, RefPattern):
            if isinstance(ty, RefType):
                self._bind_pattern_type(pat.inner, ty.inner)
            else:
                self._bind_pattern_type(pat.inner, ty)
        elif isinstance(pat, TuplePattern):
            if isinstance(ty, TupleType) and len(ty.elements) == len(pat.elements):
                for sub_p, sub_t in zip(pat.elements, ty.elements):
                    self._bind_pattern_type(sub_p, sub_t)
            else:
                for sub_p in pat.elements:
                    self._bind_pattern_type(sub_p, self.fresh_var())
        elif isinstance(pat, StructPattern):
            s_name = pat.path[-1]
            if s_name in self.struct_defs:
                _, st = self.struct_defs[s_name]
                for f in pat.fields:
                    ft = st.fields.get(f.name, ERR_TYPE)
                    if f.pattern is not None:
                        self._bind_pattern_type(f.pattern, ft)
                    else:
                        self._bind_var(f.name, ft)
        elif isinstance(pat, EnumPattern):
            v_name = pat.path[-1]
            if v_name == "Some" and isinstance(ty, OptionType) and len(pat.args) == 1:
                self._bind_pattern_type(pat.args[0], ty.element)
            elif v_name == "Ready" and isinstance(ty, PollType) and len(pat.args) == 1:
                self._bind_pattern_type(pat.args[0], ty.element)
            elif v_name == "Ok" and isinstance(ty, ResultType) and len(pat.args) == 1:
                self._bind_pattern_type(pat.args[0], ty.ok_type)
            elif v_name == "Err" and isinstance(ty, ResultType) and len(pat.args) == 1:
                self._bind_pattern_type(pat.args[0], ty.err_type)
            elif isinstance(ty, EnumType) and v_name in ty.variants:
                for sub_p, sub_t in zip(pat.args, ty.variants[v_name]):
                    self._bind_pattern_type(sub_p, sub_t)
            else:
                for sub_p in pat.args:
                    self._bind_pattern_type(sub_p, self.fresh_var())
        elif isinstance(pat, OrPattern):
            for p in pat.patterns:
                self._bind_pattern_type(p, ty)

    def _check_block(self, block: BlockExpr, expected: Optional[RustType] = None) -> RustType:
        self._push_env()
        diverges = False
        for stmt in block.stmts:
            if isinstance(stmt, LetStmt):
                ann_ty = self._eval_type_expr(stmt.type_ann, {}) if stmt.type_ann else None
                if stmt.init is not None:
                    init_ty = self._check_expr(stmt.init, expected=ann_ty)
                    if ann_ty is not None:
                        unified = self.unify(ann_ty, init_ty, stmt.init.span)
                        self._bind_pattern_type(stmt.pattern, unified)
                    else:
                        self._bind_pattern_type(stmt.pattern, init_ty)
                else:
                    self._bind_pattern_type(stmt.pattern, ann_ty or self.fresh_var())
            elif isinstance(stmt, ExprStmt):
                et = self._check_expr(stmt.expr)
                if isinstance(self.resolve_tv(et), NeverType):
                    diverges = True
            elif isinstance(stmt, ItemStmt):
                self._register_items([stmt.item], prefix="")
                self._check_items([stmt.item], prefix="")

        if block.tail_expr is not None:
            res = self._check_expr(block.tail_expr, expected=expected)
        elif diverges:
            res = NEVER
        else:
            res = UNIT

        self._pop_env()
        self.expr_types[id(block)] = res
        return res

    def _check_expr(self, expr: Expr, expected: Optional[RustType] = None) -> RustType:
        ty = self._infer_expr(expr, expected=expected)
        self.expr_types[id(expr)] = ty
        return ty

    def _infer_expr(self, expr: Expr, expected: Optional[RustType] = None) -> RustType:
        if isinstance(expr, LiteralExpr):
            if expr.kind == "int":
                if expr.suffix and expr.suffix in PRIMITIVE_MAP:
                    return PRIMITIVE_MAP[expr.suffix]
                return self.fresh_var("int")
            if expr.kind == "float":
                if expr.suffix and expr.suffix in PRIMITIVE_MAP:
                    return PRIMITIVE_MAP[expr.suffix]
                return self.fresh_var("float")
            if expr.kind == "bool":
                return BOOL
            if expr.kind == "char":
                return CHAR
            if expr.kind == "str":
                return RefType(False, STR, "'static")
            if expr.kind == "byte_str":
                return RefType(False, SliceType(PRIMITIVE_MAP["u8"]), "'static")
            return ERR_TYPE

        if isinstance(expr, IdentExpr):
            if expr.name == "None":
                if isinstance(expected, OptionType):
                    return expected
                return OptionType(self.fresh_var())
            local = self._lookup_var(expr.name)
            if local is not None:
                return local
            if expr.name in self.fn_sigs:
                sig = self.fn_sigs[expr.name]
                return FnType(tuple(pt for _, pt in sig.params), sig.ret_type)
            if expr.name in self.struct_defs:
                _, st = self.struct_defs[expr.name]
                if st.is_unit_struct:
                    return st
            return ERR_TYPE

        if isinstance(expr, PathExpr):
            segs = [s.name for s in expr.segments]
            if len(segs) == 2 and segs[0] in self.enum_defs:
                _, et = self.enum_defs[segs[0]]
                return et
            symbol = self.resolver.resolutions.get(id(expr))
            if symbol is not None and symbol.kind == "fn":
                resolved_name = "::".join((*symbol.module_path[1:], symbol.name))
                sig = self.fn_sigs.get(resolved_name)
                if sig is not None:
                    return FnType(tuple(pt for _, pt in sig.params), sig.ret_type)
            full = "::".join(segs)
            if full in self.fn_sigs:
                sig = self.fn_sigs[full]
                return FnType(tuple(pt for _, pt in sig.params), sig.ret_type)
            if len(segs) >= 2 and segs[-2] == "Option" and segs[-1] == "None":
                return expected if isinstance(expected, OptionType) else OptionType(self.fresh_var())
            if len(segs) >= 2 and segs[-2] == "Poll" and segs[-1] == "Pending":
                return expected if isinstance(expected, PollType) else PollType(self.fresh_var())
            return ERR_TYPE

        if isinstance(expr, UnaryExpr):
            op_ty = self._check_expr(expr.operand, expected=expected)
            r_ty = self.resolve_tv(op_ty)
            if expr.op == "-":
                if not (r_ty.is_numeric() or isinstance(r_ty, ErrorType)):
                    self.diagnostics.error(
                        f"cannot apply unary operator `-` to type `{r_ty}`",
                        expr.span,
                        code="E0600",
                    )
                return op_ty
            if expr.op == "!":
                if not (r_ty == BOOL or r_ty.is_integer() or isinstance(r_ty, ErrorType)):
                    self.diagnostics.error(
                        f"cannot apply unary operator `!` to type `{r_ty}`",
                        expr.span,
                        code="E0600",
                    )
                return op_ty
            return op_ty

        if isinstance(expr, RefExpr):
            inner_exp = expected.inner if isinstance(expected, RefType) else None
            inner_ty = self._check_expr(expr.operand, expected=inner_exp)
            return RefType(expr.mutable, inner_ty)

        if isinstance(expr, DerefExpr):
            op_ty = self.resolve_tv(self._check_expr(expr.operand))
            if isinstance(op_ty, RefType):
                return op_ty.inner
            if isinstance(op_ty, (BoxType, RcType, ArcType)):
                return op_ty.element
            if isinstance(op_ty, ErrorType):
                return ERR_TYPE
            self.diagnostics.error(f"type `{op_ty}` cannot be dereferenced", expr.span, code="E0614")
            return ERR_TYPE

        if isinstance(expr, BinaryExpr):
            l_ty = self._check_expr(expr.left)
            r_ty = self._check_expr(expr.right, expected=l_ty)
            if expr.op in ("&&", "||"):
                self.unify(BOOL, l_ty, expr.left.span)
                self.unify(BOOL, r_ty, expr.right.span)
                return BOOL
            if expr.op in ("==", "!=", "<", ">", "<=", ">="):
                rl = self.resolve_tv(l_ty)
                rr = self.resolve_tv(r_ty)
                if expr.op in ("==", "!=") and (
                    (rl == STRING and isinstance(rr, RefType) and rr.inner == STR)
                    or (rr == STRING and isinstance(rl, RefType) and rl.inner == STR)
                ):
                    return BOOL
                self.unify(l_ty, r_ty, expr.span)
                return BOOL
            if expr.op in ("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"):
                return self.unify(l_ty, r_ty, expr.span)
            return l_ty

        if isinstance(expr, AssignExpr):
            t_ty = self._check_expr(expr.target)
            v_ty = self._check_expr(expr.value, expected=t_ty)
            self.unify(t_ty, v_ty, expr.span)
            return UNIT

        if isinstance(expr, CompoundAssignExpr):
            t_ty = self._check_expr(expr.target)
            v_ty = self._check_expr(expr.value, expected=t_ty)
            self.unify(t_ty, v_ty, expr.span)
            return UNIT

        if isinstance(expr, CastExpr):
            self._check_expr(expr.expr)
            return self._eval_type_expr(expr.target_type, {})

        if isinstance(expr, BlockExpr):
            return self._check_block(expr, expected=expected)

        if isinstance(expr, IfExpr):
            cond_ty = self._check_expr(expr.condition, expected=BOOL)
            self.unify(BOOL, cond_ty, expr.condition.span)
            then_ty = self._check_block(expr.then_block, expected=expected)
            if expr.else_branch is not None:
                branch_exp = expected if expected is not None else then_ty
                if isinstance(expr.else_branch, BlockExpr):
                    else_ty = self._check_block(expr.else_branch, expected=branch_exp)
                else:
                    else_ty = self._check_expr(expr.else_branch, expected=branch_exp)
                if expected is not None:
                    self.unify(expected, then_ty, expr.then_block.span)
                    self.unify(expected, else_ty, expr.else_branch.span)
                    return expected
                return self.unify(then_ty, else_ty, expr.span)
            return UNIT

        if isinstance(expr, MatchExpr):
            scrut_ty = self._check_expr(expr.scrutinee)
            result_ty: Optional[RustType] = expected
            for arm in expr.arms:
                self._push_env()
                self._bind_pattern_type(arm.pattern, scrut_ty)
                if arm.guard is not None:
                    g_ty = self._check_expr(arm.guard, expected=BOOL)
                    self.unify(BOOL, g_ty, arm.guard.span)
                arm_ty = self._check_expr(arm.body, expected=result_ty)
                if result_ty is None:
                    result_ty = arm_ty
                else:
                    result_ty = self.unify(result_ty, arm_ty, arm.body.span)
                self._pop_env()
            self._check_match_exhaustiveness(expr, self.resolve_tv(scrut_ty))
            return result_ty or UNIT

        if isinstance(expr, LoopExpr):
            self._loop_break_types.append([])
            self._check_block(expr.body)
            breaks = self._loop_break_types.pop()
            if not breaks:
                return NEVER
            res = breaks[0]
            for b in breaks[1:]:
                res = self.unify(res, b, expr.span)
            return res

        if isinstance(expr, WhileExpr):
            cond_ty = self._check_expr(expr.condition, expected=BOOL)
            self.unify(BOOL, cond_ty, expr.condition.span)
            self._loop_break_types.append([])
            self._check_block(expr.body)
            self._loop_break_types.pop()
            return UNIT

        if isinstance(expr, ForExpr):
            iter_ty = self.resolve_tv(self._check_expr(expr.iterable))
            elem_ty: RustType = self.fresh_var()
            if isinstance(iter_ty, RangeType):
                elem_ty = iter_ty.element
            elif isinstance(iter_ty, (ArrayType, SliceType, VecType)):
                elem_ty = iter_ty.element
            elif isinstance(iter_ty, RefType) and isinstance(iter_ty.inner, (ArrayType, SliceType, VecType)):
                elem_ty = RefType(iter_ty.mutable, iter_ty.inner.element)
            self._push_env()
            self._bind_pattern_type(expr.pattern, elem_ty)
            self._loop_break_types.append([])
            self._check_block(expr.body)
            self._loop_break_types.pop()
            self._pop_env()
            return UNIT

        if isinstance(expr, BreakExpr):
            if expr.value is not None:
                bty = self._check_expr(expr.value)
                if self._loop_break_types:
                    self._loop_break_types[-1].append(bty)
            elif self._loop_break_types:
                self._loop_break_types[-1].append(UNIT)
            return NEVER

        if isinstance(expr, ContinueExpr):
            return NEVER

        if isinstance(expr, ReturnExpr):
            if expr.value is not None:
                rty = self._check_expr(expr.value, expected=self._current_ret_type)
                self.unify(self._current_ret_type, rty, expr.value.span)
            else:
                self.unify(self._current_ret_type, UNIT, expr.span)
            return NEVER

        if isinstance(expr, RangeExpr):
            s_ty = self._check_expr(expr.start) if expr.start else None
            e_ty = self._check_expr(expr.end, expected=s_ty) if expr.end else None
            if s_ty and e_ty:
                el = self.unify(s_ty, e_ty, expr.span)
            else:
                el = s_ty or e_ty or self.fresh_var("int")
            return RangeType(el, expr.inclusive)

        if isinstance(expr, TupleExpr):
            exp_elems = expected.elements if isinstance(expected, TupleType) and len(expected.elements) == len(expr.elements) else [None] * len(expr.elements)
            return TupleType(tuple(self._check_expr(el, expected=ex) for el, ex in zip(expr.elements, exp_elems)))

        if isinstance(expr, ArrayExpr):
            if not expr.elements:
                if isinstance(expected, ArrayType):
                    return expected
                return ArrayType(self.fresh_var(), 0)
            el_exp = expected.element if isinstance(expected, ArrayType) else None
            first_ty = self._check_expr(expr.elements[0], expected=el_exp)
            for el in expr.elements[1:]:
                et = self._check_expr(el, expected=first_ty)
                first_ty = self.unify(first_ty, et, el.span)
            return ArrayType(first_ty, len(expr.elements))

        if isinstance(expr, RepeatArrayExpr):
            v_ty = self._check_expr(expr.value)
            c_ty = self._check_expr(expr.count, expected=USIZE)
            self.unify(USIZE, c_ty, expr.count.span)
            count_val = expr.count.value if isinstance(expr.count, LiteralExpr) and isinstance(expr.count.value, int) else 0
            return ArrayType(v_ty, count_val)

        if isinstance(expr, IndexExpr):
            rec_ty = self.resolve_tv(self._check_expr(expr.receiver))
            idx_ty = self._check_expr(expr.index)
            if isinstance(idx_ty, RangeType):
                if isinstance(rec_ty, (ArrayType, VecType, SliceType)):
                    return RefType(False, SliceType(rec_ty.element))
                if rec_ty == STRING or (isinstance(rec_ty, RefType) and rec_ty.inner == STR):
                    return RefType(False, STR)
            if isinstance(rec_ty, RefType):
                rec_ty = rec_ty.inner
            if isinstance(rec_ty, (ArrayType, SliceType, VecType)):
                return rec_ty.element
            if isinstance(rec_ty, ErrorType):
                return ERR_TYPE
            self.diagnostics.error(f"cannot index into a value of type `{rec_ty}`", expr.span, code="E0608")
            return ERR_TYPE

        if isinstance(expr, FieldExpr):
            rec_ty = self.resolve_tv(self._check_expr(expr.receiver))
            while isinstance(rec_ty, (RefType, BoxType, RcType, ArcType)):
                rec_ty = self.resolve_tv(rec_ty.inner if isinstance(rec_ty, RefType) else rec_ty.element)
            if isinstance(rec_ty, TupleType) and expr.field_name.isdigit():
                idx = int(expr.field_name)
                if 0 <= idx < len(rec_ty.elements):
                    return rec_ty.elements[idx]
                self.diagnostics.error(f"no field `{idx}` on type `{rec_ty}`", expr.span, code="E0609")
                return ERR_TYPE
            if isinstance(rec_ty, StructType):
                if expr.field_name in rec_ty.fields:
                    return rec_ty.fields[expr.field_name]
                if expr.field_name.isdigit() and rec_ty.is_tuple_struct:
                    idx = int(expr.field_name)
                    if 0 <= idx < len(rec_ty.tuple_fields):
                        return rec_ty.tuple_fields[idx]
                self.diagnostics.error(f"no field `{expr.field_name}` on type `{rec_ty}`", expr.span, code="E0609")
                return ERR_TYPE
            if isinstance(rec_ty, ErrorType):
                return ERR_TYPE
            self.diagnostics.error(f"no field `{expr.field_name}` on type `{rec_ty}`", expr.span, code="E0609")
            return ERR_TYPE

        if isinstance(expr, StructInitExpr):
            s_name = expr.path[-1]
            if s_name not in self.struct_defs:
                return ERR_TYPE
            sdef, st = self.struct_defs[s_name]
            tp_map = {tp.name: self.fresh_var() for tp in (sdef.generics.type_params if sdef.generics else [])}
            inst_st = st.substitute(tp_map) if tp_map else st
            assert isinstance(inst_st, StructType)
            for f in expr.fields:
                expected_ft = inst_st.fields.get(f.name)
                if expected_ft is None:
                    self.diagnostics.error(
                        f"struct `{s_name}` has no field named `{f.name}`",
                        f.span,
                        code="E0560",
                    )
                    continue
                if f.value is not None:
                    vt = self._check_expr(f.value, expected=expected_ft)
                else:
                    vt = self._lookup_var(f.name) or ERR_TYPE
                self.unify(expected_ft, vt, f.span)
            if expr.rest is not None:
                rt = self._check_expr(expr.rest, expected=inst_st)
                self.unify(inst_st, rt, expr.rest.span)
            return inst_st

        if isinstance(expr, CallExpr):
            return self._check_call(expr, expected=expected)

        if isinstance(expr, MethodCallExpr):
            return self._check_method_call(expr, expected=expected)

        if isinstance(expr, AsyncBlockExpr):
            prev_ret = self._current_ret_type
            exp_out = expected.output if isinstance(expected, FutureType) else None
            self._current_ret_type = exp_out if exp_out is not None else self.fresh_var()
            self._in_async_depth += 1
            body_ty = self._check_block(expr.body, expected=exp_out)
            self._in_async_depth -= 1
            self._current_ret_type = prev_ret
            return FutureType(body_ty)

        if isinstance(expr, AwaitExpr):
            if self._in_async_depth == 0:
                self.diagnostics.error(
                    "`await` is only allowed inside `async` functions and blocks",
                    expr.span,
                    code="E0728",
                )
            fut_ty = self.resolve_tv(self._check_expr(expr.expr))
            if isinstance(fut_ty, FutureType):
                return fut_ty.output
            if isinstance(fut_ty, StructType) and self._type_implements_trait(fut_ty, "Future"):
                poll_sig = self.methods.get(fut_ty.name, {}).get("poll")
                if poll_sig is not None:
                    pr = self.resolve_tv(poll_sig.ret_type)
                    if isinstance(pr, PollType):
                        return pr.element
            if isinstance(fut_ty, ErrorType):
                return ERR_TYPE
            self.diagnostics.error(
                f"`{fut_ty}` is not a future",
                expr.span,
                code="E0277",
            )
            return ERR_TYPE

        if isinstance(expr, ClosureExpr):
            return self._check_closure(expr, expected=expected)

        if isinstance(expr, TryExpr):
            inner_ty = self.resolve_tv(self._check_expr(expr.expr))
            ret_t = self.resolve_tv(self._current_ret_type)
            if isinstance(inner_ty, ResultType):
                if not isinstance(ret_t, (ResultType, ErrorType, TypeVar)):
                    self.diagnostics.error(
                        f"the `?` operator can only be used in a function that returns `Result` (found `{ret_t}`)",
                        expr.span,
                        code="E0277",
                    )
                return inner_ty.ok_type
            if isinstance(inner_ty, OptionType):
                if not isinstance(ret_t, (OptionType, ErrorType, TypeVar)):
                    self.diagnostics.error(
                        f"the `?` operator can only be used in a function that returns `Option` (found `{ret_t}`)",
                        expr.span,
                        code="E0277",
                    )
                return inner_ty.element
            if isinstance(inner_ty, ErrorType):
                return ERR_TYPE
            self.diagnostics.error(
                f"the `?` operator can only be applied to values that implement `Try` (`Option`/`Result`), found `{inner_ty}`",
                expr.span,
                code="E0277",
            )
            return ERR_TYPE

        if isinstance(expr, MacroCallExpr):
            for a in expr.args:
                self._check_expr(a)
            if expr.name == "vec":
                if not expr.args:
                    return expected if isinstance(expected, VecType) else VecType(self.fresh_var())
                el_ty = self.expr_types.get(id(expr.args[0]), self.fresh_var())
                for a in expr.args[1:]:
                    el_ty = self.unify(el_ty, self.expr_types[id(a)], a.span)
                return VecType(el_ty)
            if expr.name == "format":
                return STRING
            if expr.name == "panic":
                return NEVER
            return UNIT

        return ERR_TYPE

    def _check_call(self, expr: CallExpr, expected: Optional[RustType] = None) -> RustType:
        # Built-in constructors: Some(x), Ok(x), Err(x), String::from(x), String::new(), Vec::new()
        if isinstance(expr.callee, IdentExpr):
            if expr.callee.name == "block_on":
                if expr.args:
                    ft = self.resolve_tv(self._check_expr(expr.args[0]))
                    if isinstance(ft, FutureType):
                        return ft.output
                    if isinstance(ft, StructType) and self._type_implements_trait(ft, "Future"):
                        poll_sig = self.methods.get(ft.name, {}).get("poll")
                        if poll_sig is not None:
                            pr = self.resolve_tv(poll_sig.ret_type)
                            if isinstance(pr, PollType):
                                return pr.element
                return ERR_TYPE
            if expr.callee.name == "yield_now":
                return FutureType(UNIT)
            if expr.callee.name == "ready":
                at = self._check_expr(expr.args[0]) if expr.args else UNIT
                return FutureType(at)
            name = expr.callee.name
            if name == "drop":
                if len(expr.args) != 1:
                    self.diagnostics.error(
                        f"this function takes 1 argument but {len(expr.args)} were supplied",
                        expr.span,
                        code="E0061",
                    )
                for a in expr.args:
                    self._check_expr(a)
                return UNIT
            if name == "Some":
                arg_ty = self._check_expr(expr.args[0]) if expr.args else UNIT
                return OptionType(arg_ty)
            if name == "Ok":
                arg_ty = self._check_expr(expr.args[0]) if expr.args else UNIT
                err_t = expected.err_type if isinstance(expected, ResultType) else self.fresh_var()
                return ResultType(arg_ty, err_t)
            if name == "Err":
                arg_ty = self._check_expr(expr.args[0]) if expr.args else UNIT
                ok_t = expected.ok_type if isinstance(expected, ResultType) else self.fresh_var()
                return ResultType(ok_t, arg_ty)
            if name in self.struct_defs:
                sdef, st = self.struct_defs[name]
                if st.is_tuple_struct:
                    for a, ft in zip(expr.args, st.tuple_fields):
                        at = self._check_expr(a, expected=ft)
                        self.unify(ft, at, a.span)
                    return st

        if isinstance(expr.callee, PathExpr):
            segs = [s.name for s in expr.callee.segments]
            if segs == ["String", "from"] or segs == ["String", "new"]:
                for a in expr.args:
                    self._check_expr(a)
                return STRING
            if segs == ["Vec", "new"]:
                return expected if isinstance(expected, VecType) else VecType(self.fresh_var())
            if segs == ["Box", "new"]:
                arg_t = self._check_expr(expr.args[0]) if expr.args else UNIT
                return BoxType(arg_t)
            if segs == ["Rc", "new"]:
                arg_t = self._check_expr(expr.args[0]) if expr.args else UNIT
                return RcType(arg_t)
            if segs == ["Rc", "clone"]:
                if expr.args:
                    at = self.resolve_tv(self._check_expr(expr.args[0]))
                    inner = at.inner if isinstance(at, RefType) else at
                    if isinstance(inner, RcType):
                        return inner
                return RcType(self.fresh_var())
            if segs == ["Rc", "strong_count"] or segs == ["Rc", "weak_count"]:
                if expr.args:
                    self._check_expr(expr.args[0])
                return USIZE
            if segs == ["Rc", "downgrade"]:
                if expr.args:
                    at = self.resolve_tv(self._check_expr(expr.args[0]))
                    inner = at.inner if isinstance(at, RefType) else at
                    if isinstance(inner, RcType):
                        return WeakType(inner.element, is_sync=False)
                return WeakType(self.fresh_var(), is_sync=False)
            if segs == ["Arc", "new"]:
                arg_t = self._check_expr(expr.args[0]) if expr.args else UNIT
                return ArcType(arg_t)
            if segs == ["Arc", "clone"]:
                if expr.args:
                    at = self.resolve_tv(self._check_expr(expr.args[0]))
                    inner = at.inner if isinstance(at, RefType) else at
                    if isinstance(inner, ArcType):
                        return inner
                return ArcType(self.fresh_var())
            if segs == ["Arc", "strong_count"] or segs == ["Arc", "weak_count"]:
                if expr.args:
                    self._check_expr(expr.args[0])
                return USIZE
            if segs == ["Arc", "downgrade"]:
                if expr.args:
                    at = self.resolve_tv(self._check_expr(expr.args[0]))
                    inner = at.inner if isinstance(at, RefType) else at
                    if isinstance(inner, ArcType):
                        return WeakType(inner.element, is_sync=True)
                return WeakType(self.fresh_var(), is_sync=True)
            if segs == ["Weak", "new"]:
                is_sync = expected.is_sync if isinstance(expected, WeakType) else self.resolver.sync_weak_imported
                return expected if isinstance(expected, WeakType) else WeakType(self.fresh_var(), is_sync=is_sync)
            if segs == ["Weak", "clone"]:
                if expr.args:
                    at = self.resolve_tv(self._check_expr(expr.args[0]))
                    inner = at.inner if isinstance(at, RefType) else at
                    if isinstance(inner, WeakType):
                        return inner
                return WeakType(self.fresh_var())
            if segs in (["Weak", "strong_count"], ["Weak", "weak_count"]):
                if expr.args:
                    self._check_expr(expr.args[0])
                return USIZE
            if segs in (["std", "panic", "AssertUnwindSafe"], ["panic", "AssertUnwindSafe"]):
                if expr.args:
                    at = self.resolve_tv(self._check_expr(expr.args[0]))
                    return StructType("AssertUnwindSafe", tuple_fields=(at,), is_tuple_struct=True)
                return StructType("AssertUnwindSafe", tuple_fields=(UNIT,), is_tuple_struct=True)
            if segs in (["std", "panic", "catch_unwind"], ["panic", "catch_unwind"]):
                return self._check_catch_unwind_call(expr)
            if segs == ["HashMap", "new"]:
                return expected if isinstance(expected, HashMapType) else HashMapType(self.fresh_var(), self.fresh_var())
            if segs == ["HashSet", "new"]:
                return expected if isinstance(expected, HashSetType) else HashSetType(self.fresh_var())
            if len(segs) >= 2 and segs[-2] == "Poll" and segs[-1] == "Ready":
                arg_ty = self._check_expr(expr.args[0]) if expr.args else UNIT
                return PollType(arg_ty)
            if segs in (["Pin", "new"], ["std", "pin", "Pin", "new"]):
                return self._check_expr(expr.args[0]) if expr.args else UNIT
            if segs in (["block_on"], ["std", "task", "block_on"], ["executor", "block_on"]):
                if expr.args:
                    ft = self.resolve_tv(self._check_expr(expr.args[0]))
                    if isinstance(ft, FutureType):
                        return ft.output
                    if isinstance(ft, StructType) and self._type_implements_trait(ft, "Future"):
                        poll_sig = self.methods.get(ft.name, {}).get("poll")
                        if poll_sig is not None:
                            pr = self.resolve_tv(poll_sig.ret_type)
                            if isinstance(pr, PollType):
                                return pr.element
                return ERR_TYPE
            if segs in (["yield_now"], ["std", "task", "yield_now"]):
                return FutureType(UNIT)
            if segs in (["ready"], ["std", "future", "ready"]):
                at = self._check_expr(expr.args[0]) if expr.args else UNIT
                return FutureType(at)
            if len(segs) == 2 and segs[0] in self.enum_defs:
                _, et = self.enum_defs[segs[0]]
                v_name = segs[1]
                if v_name in et.variants:
                    for a, vt in zip(expr.args, et.variants[v_name]):
                        at = self._check_expr(a, expected=vt)
                        self.unify(vt, at, a.span)
                return et
            if len(segs) == 2 and segs[0] in self.methods and segs[1] in self.methods[segs[0]]:
                sig = self.methods[segs[0]][segs[1]]
                return self._check_sig_call(sig, expr.args, expr.span, call_id=id(expr))

        # User-defined function or local closure/fn variable
        if isinstance(expr.callee, IdentExpr):
            if expr.callee.name == "AssertUnwindSafe":
                if expr.args:
                    at = self.resolve_tv(self._check_expr(expr.args[0]))
                    return StructType("AssertUnwindSafe", tuple_fields=(at,), is_tuple_struct=True)
                return StructType("AssertUnwindSafe", tuple_fields=(UNIT,), is_tuple_struct=True)
            if expr.callee.name == "catch_unwind":
                return self._check_catch_unwind_call(expr)
            vty = self._lookup_var(expr.callee.name)
            if vty is not None:
                vty = self.resolve_tv(vty)
                orig_vty = vty
                if isinstance(vty, TypeParamType) and vty.name in self._current_fn_trait_bounds:
                    vty = self._current_fn_trait_bounds[vty.name]
                while isinstance(vty, (BoxType, RefType)) and isinstance(self.resolve_tv(vty.element if isinstance(vty, BoxType) else vty.inner), ClosureType):
                    vty = self.resolve_tv(vty.element if isinstance(vty, BoxType) else vty.inner)
                self.expr_types[id(expr.callee)] = orig_vty
                if isinstance(vty, (FnType, ClosureType)):
                    if len(expr.args) != len(vty.params):
                        self.diagnostics.error(
                            f"this function takes {len(vty.params)} argument(s) but {len(expr.args)} were supplied",
                            expr.span,
                            code="E0061",
                        )
                    for a, pt in zip(expr.args, vty.params):
                        at = self._check_expr(a, expected=pt)
                        self.unify(pt, at, a.span)
                    return vty.ret_type
            if expr.callee.name in self.fn_sigs:
                sig = self.fn_sigs[expr.callee.name]
                return self._check_sig_call(sig, expr.args, expr.span, call_id=id(expr))

        callee_ty = self.resolve_tv(self._check_expr(expr.callee))
        while isinstance(callee_ty, (BoxType, RefType)) and isinstance(self.resolve_tv(callee_ty.element if isinstance(callee_ty, BoxType) else callee_ty.inner), ClosureType):
            callee_ty = self.resolve_tv(callee_ty.element if isinstance(callee_ty, BoxType) else callee_ty.inner)
        if isinstance(callee_ty, (FnType, ClosureType)):
            if len(expr.args) != len(callee_ty.params):
                self.diagnostics.error(
                    f"this function takes {len(callee_ty.params)} argument(s) but {len(expr.args)} were supplied",
                    expr.span,
                    code="E0061",
                )
            for a, pt in zip(expr.args, callee_ty.params):
                at = self._check_expr(a, expected=pt)
                self.unify(pt, at, a.span)
            return callee_ty.ret_type
        return ERR_TYPE

    def _check_catch_unwind_call(self, expr: CallExpr) -> RustType:
        if expr.args:
            ft = self.resolve_tv(self._check_expr(expr.args[0]))
            if isinstance(ft, StructType) and ft.name == "AssertUnwindSafe" and ft.tuple_fields:
                inner = self.resolve_tv(ft.tuple_fields[0])
                if isinstance(inner, (ClosureType, FnType)):
                    return ResultType(inner.ret_type, STRING)
                return ResultType(UNIT, STRING)
            if isinstance(ft, ClosureType):
                if not self._is_unwind_safe(ft):
                    self.diagnostics.error(
                        f"the type `{ft}` may not be safely transferred across an unwind boundary (trait `UnwindSafe` is not implemented)",
                        expr.args[0].span,
                        code="E0277",
                        help="consider wrapping the captured mutable reference or closure in `AssertUnwindSafe(...)`",
                    )
                return ResultType(ft.ret_type, STRING)
            if isinstance(ft, FnType):
                return ResultType(ft.ret_type, STRING)
        return ResultType(self.fresh_var(), STRING)

    def _check_sig_call(self, sig: FnSig, args: List[Expr], span: Span, call_id: int) -> RustType:
        if len(args) != len(sig.params):
            self.diagnostics.error(
                f"this function takes {len(sig.params)} argument(s) but {len(args)} were supplied",
                span,
                code="E0061",
            )
        tp_map: Dict[str, RustType] = {tp: self.fresh_var() for tp in sig.type_params}
        self.monomorph_calls[call_id] = tp_map
        for a, (_, pt) in zip(args, sig.params):
            inst_pt = pt.substitute(tp_map) if tp_map else pt
            at = self._check_expr(a, expected=inst_pt)
            self.unify(inst_pt, at, a.span)
        for tp_name, fn_cty in sig.fn_trait_bounds.items():
            concrete = self.resolve_tv(tp_map.get(tp_name, ERR_TYPE))
            if isinstance(concrete, (ClosureType, FnType)):
                self.unify(fn_cty, concrete, span)
        for tp_name, bounds in sig.type_param_bounds.items():
            concrete = self.resolve_tv(tp_map[tp_name])
            if not isinstance(concrete, (TypeVar, ErrorType, TypeParamType)):
                for b in bounds:
                    if not self._type_implements_trait(concrete, b):
                        self.diagnostics.error(
                            f"the trait bound `{concrete}: {b}` is not satisfied",
                            span,
                            code="E0277",
                            help=f"consider implementing `{b}` for `{concrete}`",
                        )
        return sig.ret_type.substitute(tp_map) if tp_map else sig.ret_type

    def _check_method_call(self, expr: MethodCallExpr, expected: Optional[RustType] = None) -> RustType:
        rec_ty = self.resolve_tv(self._check_expr(expr.receiver))
        base_ty = rec_ty
        while isinstance(base_ty, RefType):
            base_ty = self.resolve_tv(base_ty.inner)

        # Built-in methods
        m = expr.method
        if m == "clone":
            return base_ty
        if isinstance(base_ty, (RcType, ArcType)):
            is_sync = isinstance(base_ty, ArcType)
            if m == "downgrade":
                return WeakType(base_ty.element, is_sync=is_sync)
            if m in ("strong_count", "weak_count"):
                return USIZE
        outer_rec_ty = rec_ty
        while isinstance(base_ty, (BoxType, RcType, ArcType)):
            base_ty = self.resolve_tv(base_ty.element)
        if m == "to_string":
            return STRING
        if isinstance(base_ty, WeakType):
            if m == "upgrade":
                ptr_ty = ArcType(base_ty.element) if base_ty.is_sync else RcType(base_ty.element)
                return OptionType(ptr_ty)
            if m == "clone":
                return base_ty
            if m in ("strong_count", "weak_count"):
                return USIZE
        if isinstance(base_ty, VecType):
            if m == "push":
                if expr.args:
                    at = self._check_expr(expr.args[0], expected=base_ty.element)
                    self.unify(base_ty.element, at, expr.args[0].span)
                return UNIT
            if m == "pop":
                return OptionType(base_ty.element)
            if m == "len":
                return USIZE
            if m == "is_empty":
                return BOOL
            if m == "clear":
                return UNIT
            if m in ("contains", "starts_with", "ends_with"):
                if expr.args:
                    self._check_expr(expr.args[0])
                return BOOL
            if m in ("to_uppercase", "to_lowercase", "trim"):
                return STRING
            if m in ("iter", "into_iter"):
                return VecType(base_ty.element)  # iterator over elements
        if isinstance(base_ty, HashMapType):
            if m == "insert" and len(expr.args) >= 2:
                kt = self._check_expr(expr.args[0], expected=base_ty.key)
                vt = self._check_expr(expr.args[1], expected=base_ty.value)
                self.unify(base_ty.key, kt, expr.args[0].span)
                self.unify(base_ty.value, vt, expr.args[1].span)
                return OptionType(base_ty.value)
            if m == "get" and expr.args:
                self._check_expr(expr.args[0])
                return OptionType(base_ty.value)
            if m in ("contains_key", "remove") and expr.args:
                self._check_expr(expr.args[0])
                return BOOL if m == "contains_key" else OptionType(base_ty.value)
            if m == "len":
                return USIZE
            if m == "is_empty":
                return BOOL
        if isinstance(base_ty, HashSetType):
            if m == "insert" and expr.args:
                vt = self._check_expr(expr.args[0], expected=base_ty.element)
                self.unify(base_ty.element, vt, expr.args[0].span)
                return BOOL
            if m in ("contains", "remove") and expr.args:
                self._check_expr(expr.args[0])
                return BOOL
            if m == "len":
                return USIZE
            if m == "is_empty":
                return BOOL
        if isinstance(base_ty, (ArrayType, SliceType)):
            if m == "len":
                return USIZE
            if m == "is_empty":
                return BOOL
            if m == "iter":
                return VecType(base_ty.element)
        if base_ty == STRING or base_ty == STR:
            if m == "len":
                return USIZE
            if m == "is_empty":
                return BOOL
            if m == "push_str":
                if expr.args:
                    self._check_expr(expr.args[0])
                return UNIT
            if m == "as_str":
                return RefType(False, STR)
            if m in ("contains", "starts_with", "ends_with"):
                if expr.args:
                    self._check_expr(expr.args[0])
                return BOOL
            if m in ("to_uppercase", "to_lowercase", "trim"):
                return STRING
        if isinstance(base_ty, OptionType):
            if m == "unwrap":
                return base_ty.element
            if m == "unwrap_or":
                if expr.args:
                    at = self._check_expr(expr.args[0], expected=base_ty.element)
                    return self.unify(base_ty.element, at, expr.args[0].span)
                return base_ty.element
            if m in ("is_some", "is_none"):
                return BOOL
            if m == "map" and expr.args:
                fn_ty = self.resolve_tv(self._check_expr(expr.args[0], expected=ClosureType((base_ty.element,), self.fresh_var())))
                if isinstance(fn_ty, (ClosureType, FnType)):
                    return OptionType(fn_ty.ret_type)
        if isinstance(base_ty, ResultType):
            if m == "unwrap":
                return base_ty.ok_type
            if m == "unwrap_or":
                if expr.args:
                    at = self._check_expr(expr.args[0], expected=base_ty.ok_type)
                    return self.unify(base_ty.ok_type, at, expr.args[0].span)
                return base_ty.ok_type
            if m in ("is_ok", "is_err"):
                return BOOL
            if m == "map" and expr.args:
                fn_ty = self.resolve_tv(self._check_expr(expr.args[0], expected=ClosureType((base_ty.ok_type,), self.fresh_var())))
                if isinstance(fn_ty, (ClosureType, FnType)):
                    return ResultType(fn_ty.ret_type, base_ty.err_type)

        # Iterator-style chaining on VecType
        if m == "map" and isinstance(base_ty, VecType) and expr.args:
            fn_ty = self.resolve_tv(self._check_expr(expr.args[0], expected=ClosureType((base_ty.element,), self.fresh_var())))
            if isinstance(fn_ty, (ClosureType, FnType)):
                return VecType(fn_ty.ret_type)
        if m == "filter" and isinstance(base_ty, VecType) and expr.args:
            self._check_expr(expr.args[0], expected=ClosureType((RefType(False, base_ty.element),), BOOL))
            return VecType(base_ty.element)
        if m == "collect" and isinstance(base_ty, VecType):
            return base_ty
        if m == "sum" and isinstance(base_ty, VecType):
            return base_ty.element
        if m == "count" and isinstance(base_ty, VecType):
            return USIZE
        if m in ("any", "all") and isinstance(base_ty, VecType) and expr.args:
            self._check_expr(expr.args[0], expected=ClosureType((base_ty.element,), BOOL))
            return BOOL
        if m == "fold" and isinstance(base_ty, VecType) and len(expr.args) >= 2:
            acc_ty = self._check_expr(expr.args[0])
            fn_ty = self.resolve_tv(self._check_expr(expr.args[1], expected=ClosureType((acc_ty, base_ty.element), acc_ty)))
            if isinstance(fn_ty, (ClosureType, FnType)):
                return fn_ty.ret_type
            return acc_ty

        # Dynamic trait object dispatch
        if isinstance(base_ty, DynTraitType):
            found = self._lookup_dyn_method(base_ty, m)
            if found is not None:
                owner_trait, sig = found
                self.dyn_method_origins[id(expr)] = owner_trait
                if sig.self_mut:
                    # Check receiver allows mutable borrow
                    check_ty = outer_rec_ty
                    if isinstance(check_ty, RefType) and not check_ty.mutable:
                        self.diagnostics.error(
                            f"cannot borrow `*...` as mutable, as it is behind a `&` reference",
                            expr.span,
                            code="E0596",
                        )
                    elif isinstance(check_ty, (RcType, ArcType)) or (
                        isinstance(check_ty, RefType) and isinstance(check_ty.inner, (RcType, ArcType))
                    ):
                        self.diagnostics.error(
                            f"cannot borrow data in an `Rc`/`Arc` as mutable",
                            expr.span,
                            code="E0596",
                        )
                non_self_params = sig.params[1:] if sig.has_self else sig.params
                if len(expr.args) != len(non_self_params):
                    self.diagnostics.error(
                        f"method `{m}` takes {len(non_self_params)} argument(s) but {len(expr.args)} were supplied",
                        expr.span,
                        code="E0061",
                    )
                for a, (_, pt) in zip(expr.args, non_self_params):
                    at = self._check_expr(a, expected=pt)
                    self.unify(pt, at, a.span)
                return sig.ret_type

        # User-defined methods
        tkey = self._type_key(base_ty)
        if tkey in self.methods and m in self.methods[tkey]:
            sig = self.methods[tkey][m]
            sub_map: Dict[str, RustType] = {}
            if isinstance(base_ty, StructType) and base_ty.type_args and base_ty.name in self.struct_defs:
                sdef, _ = self.struct_defs[base_ty.name]
                if sdef.generics:
                    sub_map = {tp.name: arg for tp, arg in zip(sdef.generics.type_params, base_ty.type_args)}
            non_self_params = sig.params[1:] if sig.has_self else sig.params
            if len(expr.args) != len(non_self_params):
                self.diagnostics.error(
                    f"method `{m}` takes {len(non_self_params)} argument(s) but {len(expr.args)} were supplied",
                    expr.span,
                    code="E0061",
                )
            for a, (_, pt) in zip(expr.args, non_self_params):
                inst_pt = pt.substitute(sub_map) if sub_map else pt
                at = self._check_expr(a, expected=inst_pt)
                self.unify(inst_pt, at, a.span)
            return sig.ret_type.substitute(sub_map) if sub_map else sig.ret_type

        if not isinstance(base_ty, (ErrorType, TypeVar)):
            self.diagnostics.error(
                f"no method named `{m}` found for type `{base_ty}` in the current scope",
                expr.span,
                code="E0599",
            )
        for a in expr.args:
            self._check_expr(a)
        return ERR_TYPE

    @staticmethod
    def _method_has_self_sized(m: FnDef) -> bool:
        for pred in getattr(m, "where_clause", []):
            if not pred.is_lifetime and pred.subject == "Self":
                for b in pred.bounds:
                    if isinstance(b, ASTPathType) and b.segments and b.segments[-1].name == "Sized":
                        return True
        return False

    @classmethod
    def _ast_mentions_self(cls, te: Optional[TypeExpr]) -> bool:
        if te is None:
            return False
        if isinstance(te, ASTPathType):
            if te.segments and te.segments[0].name == "Self" and len(te.segments) == 1:
                return True
            for seg in te.segments:
                if any(cls._ast_mentions_self(a) for a in seg.generic_args):
                    return True
                if any(cls._ast_mentions_self(ab) for _, ab in getattr(seg, "assoc_bindings", [])):
                    return True
            return False
        if isinstance(te, ASTRefType):
            return cls._ast_mentions_self(te.inner)
        if isinstance(te, ASTTupleType):
            return any(cls._ast_mentions_self(e) for e in te.elements)
        if isinstance(te, (ASTArrayType, ASTSliceType)):
            return cls._ast_mentions_self(te.element)
        if isinstance(te, ASTFnType):
            return any(cls._ast_mentions_self(p) for p in te.params) or cls._ast_mentions_self(te.ret_type)
        if isinstance(te, ASTFnTraitType):
            return any(cls._ast_mentions_self(p) for p in te.params) or cls._ast_mentions_self(te.ret_type)
        if isinstance(te, (ASTImplTraitType, ASTDynTraitType)):
            return any(cls._ast_mentions_self(b) for b in te.bounds)
        return False

    def _collect_trait_hierarchy(self, trait_name: str, seen: Optional[set] = None) -> List[str]:
        if seen is None:
            seen = set()
        if trait_name in seen:
            return []
        seen.add(trait_name)
        order = [trait_name]
        tdef = self.trait_defs.get(trait_name)
        if tdef is not None:
            for st in tdef.supertraits:
                if isinstance(st, ASTPathType) and st.segments:
                    sname = st.segments[-1].name
                    if sname not in ("Sized", "Send", "Sync"):
                        order.extend(self._collect_trait_hierarchy(sname, seen))
        return order

    def _check_dyn_compatible(self, trait_name: str, assoc_bindings: List[Tuple[str, RustType]], span: Span) -> None:
        if trait_name in ("Send", "Sync"):
            return
        if trait_name not in self.trait_defs:
            self.diagnostics.error(f"cannot find trait `{trait_name}` in this scope", span, code="E0405")
            return
        hierarchy = self._collect_trait_hierarchy(trait_name)
        is_obj_safe = True
        reasons: List[str] = []
        for tname in hierarchy:
            tdef = self.trait_defs.get(tname)
            if tdef is None:
                continue
            for st in tdef.supertraits:
                if isinstance(st, ASTPathType) and st.segments and st.segments[-1].name == "Sized":
                    is_obj_safe = False
                    reasons.append(f"trait `{tname}` requires `Self: Sized`")
            for pred in getattr(tdef, "where_clause", []):
                if not pred.is_lifetime and pred.subject == "Self":
                    for b in pred.bounds:
                        if isinstance(b, ASTPathType) and b.segments and b.segments[-1].name == "Sized":
                            is_obj_safe = False
                            reasons.append(f"trait `{tname}` requires `Self: Sized`")
            if getattr(tdef, "associated_consts", []):
                is_obj_safe = False
                reasons.append(f"trait `{tname}` contains associated constant(s)")
            if getattr(tdef, "generic_associated_types", []):
                is_obj_safe = False
                reasons.append(f"trait `{tname}` contains generic associated type(s)")
            for m in tdef.methods:
                if self._method_has_self_sized(m):
                    continue
                if m.generics and m.generics.type_params:
                    is_obj_safe = False
                    reasons.append(f"method `{m.name}` has generic type parameters")
                has_self = bool(m.params and m.params[0].is_self)
                if not has_self:
                    is_obj_safe = False
                    reasons.append(f"associated function `{m.name}` has no `self` receiver")
                for p in (m.params[1:] if has_self else m.params):
                    if self._ast_mentions_self(p.type_ann):
                        is_obj_safe = False
                        reasons.append(f"method `{m.name}` references the `Self` type in its parameters")
                if m.ret_type is not None and self._ast_mentions_self(m.ret_type):
                    is_obj_safe = False
                    reasons.append(f"method `{m.name}` references the `Self` type in its return type")
        if not is_obj_safe:
            self.diagnostics.error(
                f"the trait `{trait_name}` cannot be made into an object: {'; '.join(reasons)}",
                span,
                code="E0038",
            )
            return
        # Check associated type bindings (E0191)
        bound_names = {k for k, _ in assoc_bindings}
        for tname in hierarchy:
            tdef = self.trait_defs.get(tname)
            if tdef is None:
                continue
            for at_name in tdef.associated_types:
                if at_name not in bound_names:
                    self.diagnostics.error(
                        f"the value of the associated type `{at_name}` (from trait `{tname}`) must be specified",
                        span,
                        code="E0191",
                    )

    def _lookup_dyn_method(self, dyn_ty: DynTraitType, method_name: str) -> Optional[Tuple[str, FnSig]]:
        assoc_map = dict(dyn_ty.assoc_bindings)
        for tname in self._collect_trait_hierarchy(dyn_ty.trait_name):
            tdef = self.trait_defs.get(tname)
            if tdef is None:
                continue
            for m in tdef.methods:
                if m.name == method_name and not self._method_has_self_sized(m):
                    prev_assoc = self._current_assoc_types
                    self._current_assoc_types = assoc_map
                    sig = self._build_fn_sig(m, self_ty=dyn_ty)
                    self._current_assoc_types = prev_assoc
                    return tname, sig
        return None

    @staticmethod
    def _fn_kind_satisfies(actual: str, required: str) -> bool:
        if required == "FnOnce":
            return actual in ("Fn", "FnMut", "FnOnce")
        if required == "FnMut":
            return actual in ("Fn", "FnMut")
        if required == "Fn":
            return actual == "Fn"
        return False

    def _is_unwind_safe(self, ty: RustType, seen: Optional[Set[str]] = None) -> bool:
        ty = self.resolve_tv(ty)
        if seen is None:
            seen = set()
        if isinstance(ty, StructType) and ty.name == "AssertUnwindSafe":
            return True
        if isinstance(ty, RefType):
            if ty.mutable:
                return False
            return self._is_ref_unwind_safe(ty.inner, seen)
        if isinstance(ty, ClosureType):
            for _, cty, mode in ty.captures:
                if mode == "mut_ref":
                    return False
                if not self._is_unwind_safe(cty, seen):
                    return False
            return True
        if isinstance(ty, (BoxType, VecType, ArrayType, SliceType, OptionType, HashSetType)):
            return self._is_unwind_safe(ty.element, seen)
        if isinstance(ty, ResultType):
            return self._is_unwind_safe(ty.ok_type, seen) and self._is_unwind_safe(ty.err_type, seen)
        if isinstance(ty, TupleType):
            return all(self._is_unwind_safe(e, seen) for e in ty.elements)
        if isinstance(ty, StructType):
            if ty.name in seen:
                return True
            seen = set(seen) | {ty.name}
            return all(self._is_unwind_safe(ft, seen) for ft in ty.fields.values()) and all(
                self._is_unwind_safe(ft, seen) for ft in ty.tuple_fields
            )
        return True

    def _is_ref_unwind_safe(self, ty: RustType, seen: Optional[Set[str]] = None) -> bool:
        ty = self.resolve_tv(ty)
        if isinstance(ty, StructType) and ty.name == "AssertUnwindSafe":
            return True
        if isinstance(ty, StructType) and ty.name in ("RefCell", "Cell", "Mutex", "UnsafeCell"):
            return False
        return self._is_unwind_safe(ty, seen)

    def _collect_closure_uses(self, node: object, bound: Set[str]) -> Tuple[Set[str], Set[str], Set[str]]:
        """Return (used_vars, mutated_vars, consumed_vars) referencing outer scope."""
        used: Set[str] = set()
        mutated: Set[str] = set()
        consumed: Set[str] = set()
        MUTATING = {"push", "pop", "clear", "insert", "remove", "sort"}

        def walk(n: object, local: Set[str], in_consume: bool = False) -> None:
            if n is None or isinstance(n, (int, float, str, bool)):
                return
            if isinstance(n, list):
                for x in n:
                    walk(x, local, in_consume)
                return
            if isinstance(n, IdentExpr):
                if n.name not in local:
                    used.add(n.name)
                    if in_consume:
                        consumed.add(n.name)
                return
            if isinstance(n, BlockExpr):
                cur_local = set(local)
                for st in n.stmts:
                    if isinstance(st, LetStmt):
                        walk(st.init, cur_local, True)
                        _add_pat_names(st.pattern, cur_local)
                    elif isinstance(st, ExprStmt):
                        walk(st.expr, cur_local, False)
                    elif isinstance(st, ItemStmt):
                        pass
                walk(n.tail_expr, cur_local, in_consume)
                return
            if isinstance(n, AssignExpr):
                if isinstance(n.target, IdentExpr) and n.target.name not in local:
                    mutated.add(n.target.name)
                    used.add(n.target.name)
                elif isinstance(n.target, DerefExpr) and isinstance(n.target.operand, IdentExpr) and n.target.operand.name not in local:
                    mutated.add(n.target.operand.name)
                    used.add(n.target.operand.name)
                elif isinstance(n.target, FieldExpr) and isinstance(n.target.receiver, IdentExpr) and n.target.receiver.name not in local:
                    mutated.add(n.target.receiver.name)
                    used.add(n.target.receiver.name)
                else:
                    walk(n.target, local, False)
                walk(n.value, local, True)
                return
            if isinstance(n, CompoundAssignExpr):
                if isinstance(n.target, IdentExpr) and n.target.name not in local:
                    mutated.add(n.target.name)
                    used.add(n.target.name)
                elif isinstance(n.target, DerefExpr) and isinstance(n.target.operand, IdentExpr) and n.target.operand.name not in local:
                    mutated.add(n.target.operand.name)
                    used.add(n.target.operand.name)
                elif isinstance(n.target, FieldExpr) and isinstance(n.target.receiver, IdentExpr) and n.target.receiver.name not in local:
                    mutated.add(n.target.receiver.name)
                    used.add(n.target.receiver.name)
                else:
                    walk(n.target, local, False)
                walk(n.value, local, False)
                return
            if isinstance(n, RefExpr):
                if n.mutable and isinstance(n.operand, IdentExpr) and n.operand.name not in local:
                    mutated.add(n.operand.name)
                    used.add(n.operand.name)
                else:
                    walk(n.operand, local, False)
                return
            if isinstance(n, CallExpr):
                walk(n.callee, local, False)
                for a in n.args:
                    walk(a, local, True)
                return
            if isinstance(n, MethodCallExpr):
                if n.method in MUTATING and isinstance(n.receiver, IdentExpr) and n.receiver.name not in local:
                    mutated.add(n.receiver.name)
                    used.add(n.receiver.name)
                else:
                    walk(n.receiver, local, n.method.startswith("into_"))
                for a in n.args:
                    walk(a, local, True)
                return
            if isinstance(n, ClosureExpr):
                c_local = set(local)
                for p in n.params:
                    _add_pat_names(p.pattern, c_local)
                walk(n.body, c_local, False)
                return
            if isinstance(n, FieldExpr):
                walk(n.receiver, local, False)
                return
            if hasattr(n, '__dataclass_fields__'):
                for fname in n.__dataclass_fields__:
                    if fname == "span":
                        continue
                    walk(getattr(n, fname), local, in_consume and isinstance(n, (ReturnExpr, StructInitExpr, TupleExpr, ArrayExpr)))

        def _add_pat_names(pat: object, s: Set[str]) -> None:
            if isinstance(pat, IdentPattern):
                s.add(pat.name)
            elif isinstance(pat, RefPattern):
                _add_pat_names(pat.inner, s)
            elif isinstance(pat, TuplePattern):
                for e in pat.elements:
                    _add_pat_names(e, s)

        walk(node, set(bound), True)
        return used, mutated, consumed

    def _check_closure(self, expr: ClosureExpr, expected: Optional[RustType] = None) -> RustType:
        param_names: Set[str] = set()
        for p in expr.params:
            if isinstance(p.pattern, IdentPattern):
                param_names.add(p.pattern.name)
        used_vars, mutated_vars, consumed_vars = self._collect_closure_uses(expr.body, param_names)
        captures_list: List[Tuple[str, RustType, str]] = []
        has_mut = False
        has_once = False
        for vname in sorted(used_vars):
            vty = self._lookup_var(vname)
            if vty is None:
                continue
            vty = self.resolve_tv(vty)
            if isinstance(vty, (FnType,)):
                continue
            if expr.is_move:
                mode = "move"
                if vname in consumed_vars and not vty.is_copy():
                    has_once = True
                if vname in mutated_vars:
                    has_mut = True
            elif vname in consumed_vars and not vty.is_copy():
                mode = "move"
                has_once = True
            elif vname in mutated_vars:
                mode = "mut_ref"
                has_mut = True
            else:
                mode = "ref"
            captures_list.append((vname, vty, mode))

        fn_kind = "FnOnce" if has_once else ("FnMut" if has_mut else "Fn")

        self._push_env()
        exp_params = expected.params if isinstance(expected, (ClosureType, FnType)) and len(expected.params) == len(expr.params) else [None] * len(expr.params)
        p_types: List[RustType] = []
        for p, ep in zip(expr.params, exp_params):
            pty = self._eval_type_expr(p.type_ann, {}) if p.type_ann else (ep if ep is not None else self.fresh_var())
            p_types.append(pty)
            self._bind_pattern_type(p.pattern, pty)
        exp_ret = self._eval_type_expr(expr.ret_type, {}) if expr.ret_type else (expected.ret_type if isinstance(expected, (ClosureType, FnType)) else None)
        body_ty = self._check_expr(expr.body, expected=exp_ret)
        if exp_ret is not None:
            body_ty = self.unify(exp_ret, body_ty, expr.body.span)
        self._pop_env()
        cty = ClosureType(tuple(p_types), body_ty, tuple(captures_list), fn_kind)
        self.closure_info[id(expr)] = cty
        return cty

    def _check_match_exhaustiveness(self, expr: MatchExpr, scrut_ty: RustType) -> None:
        if isinstance(scrut_ty, (ErrorType, TypeVar)):
            return
        has_catch_all = any(
            isinstance(arm.pattern, (WildcardPattern, IdentPattern)) and arm.guard is None
            for arm in expr.arms
        )
        if has_catch_all:
            return
        if scrut_ty == BOOL:
            seen_bools: Set[bool] = set()
            for arm in expr.arms:
                if arm.guard is None and isinstance(arm.pattern, LiteralPattern) and arm.pattern.kind == "bool":
                    seen_bools.add(bool(arm.pattern.value))
            if seen_bools != {True, False}:
                self.diagnostics.error(
                    "non-exhaustive patterns: `true` and `false` not covered",
                    expr.span,
                    code="E0004",
                )
        elif isinstance(scrut_ty, EnumType):
            all_variants = set(scrut_ty.variants.keys()) | set(scrut_ty.struct_variants.keys())
            covered: Set[str] = set()
            for arm in expr.arms:
                if arm.guard is not None:
                    continue
                if isinstance(arm.pattern, EnumPattern):
                    covered.add(arm.pattern.path[-1])
                elif isinstance(arm.pattern, OrPattern):
                    for sub in arm.pattern.patterns:
                        if isinstance(sub, EnumPattern):
                            covered.add(sub.path[-1])
            missing = sorted(all_variants - covered)
            if missing:
                self.diagnostics.error(
                    f"non-exhaustive patterns: `{'`, `'.join(missing)}` not covered",
                    expr.span,
                    code="E0004",
                )
        elif isinstance(scrut_ty, PollType):
            covered = {
                arm.pattern.path[-1] if isinstance(arm.pattern, EnumPattern) else (arm.pattern.name if isinstance(arm.pattern, IdentPattern) else "")
                for arm in expr.arms
                if arm.guard is None
            }
            if not ({"Ready", "Pending"}.issubset(covered)):
                self.diagnostics.error(
                    "non-exhaustive patterns: `Pending` or `Ready(_)` not covered",
                    expr.span,
                    code="E0004",
                )
        elif isinstance(scrut_ty, OptionType):
            covered = {
                arm.pattern.path[-1] if isinstance(arm.pattern, EnumPattern) else (arm.pattern.name if isinstance(arm.pattern, IdentPattern) else "")
                for arm in expr.arms
                if arm.guard is None
            }
            if not ({"Some", "None"}.issubset(covered)):
                self.diagnostics.error(
                    "non-exhaustive patterns: `None` or `Some(_)` not covered",
                    expr.span,
                    code="E0004",
                )

    def unify(self, t1: RustType, t2: RustType, span: Span) -> RustType:
        t1 = self.resolve_tv(t1)
        t2 = self.resolve_tv(t2)

        if t1 == t2:
            return t1
        if isinstance(t1, ErrorType) or isinstance(t2, ErrorType):
            return ERR_TYPE
        if isinstance(t1, NeverType):
            return t2
        if isinstance(t2, NeverType):
            return t1

        # TypeVar unification
        if isinstance(t1, TypeVar):
            if self._tvar_compatible(t1, t2):
                t1.resolved = t2
                return t2
            self.diagnostics.error(f"mismatched types: expected `{t1}`, found `{t2}`", span, code="E0308")
            return ERR_TYPE
        if isinstance(t2, TypeVar):
            if self._tvar_compatible(t2, t1):
                t2.resolved = t1
                return t1
            self.diagnostics.error(f"mismatched types: expected `{t1}`, found `{t2}`", span, code="E0308")
            return ERR_TYPE

        # DynTraitType <-> DynTraitType
        if isinstance(t1, DynTraitType) and isinstance(t2, DynTraitType):
            if t1.trait_name == t2.trait_name:
                b1 = dict(t1.assoc_bindings)
                b2 = dict(t2.assoc_bindings)
                for k, v1 in b1.items():
                    if k in b2:
                        self.unify(v1, b2[k], span)
                for at_req in t1.auto_traits:
                    if at_req not in t2.auto_traits:
                        self.diagnostics.error(
                            f"`{t2}` cannot be `{at_req}`",
                            span,
                            code="E0277",
                        )
                return t1

        # Deref / Ref coercions: &mut T -> &T, &String -> &str, &T -> &dyn Trait
        if isinstance(t1, RefType) and isinstance(t2, RefType):
            if (not t1.mutable or t2.mutable):
                if t1.inner == STR and t2.inner == STRING:
                    return t1
                if isinstance(t1.inner, DynTraitType) and not isinstance(t2.inner, DynTraitType):
                    if self._check_unsize_coercion(t2.inner, t1.inner, span):
                        return t1
                    return ERR_TYPE
                inner = self.unify(t1.inner, t2.inner, span)
                return RefType(t1.mutable, inner, t1.lifetime)

        if isinstance(t1, TupleType) and isinstance(t2, TupleType) and len(t1.elements) == len(t2.elements):
            return TupleType(tuple(self.unify(a, b, span) for a, b in zip(t1.elements, t2.elements)))

        if isinstance(t1, ArrayType) and isinstance(t2, ArrayType) and t1.length == t2.length:
            return ArrayType(self.unify(t1.element, t2.element, span), t1.length)

        if isinstance(t1, VecType) and isinstance(t2, VecType):
            return VecType(self.unify(t1.element, t2.element, span))

        if isinstance(t1, BoxType) and isinstance(t2, BoxType):
            if isinstance(t1.element, DynTraitType) and not isinstance(t2.element, DynTraitType):
                if self._check_unsize_coercion(t2.element, t1.element, span):
                    return t1
                return ERR_TYPE
            return BoxType(self.unify(t1.element, t2.element, span))
        if isinstance(t1, RcType) and isinstance(t2, RcType):
            if isinstance(t1.element, DynTraitType) and not isinstance(t2.element, DynTraitType):
                if self._check_unsize_coercion(t2.element, t1.element, span):
                    return t1
                return ERR_TYPE
            return RcType(self.unify(t1.element, t2.element, span))
        if isinstance(t1, ArcType) and isinstance(t2, ArcType):
            if isinstance(t1.element, DynTraitType) and not isinstance(t2.element, DynTraitType):
                if self._check_unsize_coercion(t2.element, t1.element, span):
                    return t1
                return ERR_TYPE
            return ArcType(self.unify(t1.element, t2.element, span))
        if isinstance(t1, WeakType) and isinstance(t2, WeakType):
            return WeakType(self.unify(t1.element, t2.element, span), t1.is_sync or t2.is_sync)

        if isinstance(t1, HashMapType) and isinstance(t2, HashMapType):
            return HashMapType(self.unify(t1.key, t2.key, span), self.unify(t1.value, t2.value, span))

        if isinstance(t1, HashSetType) and isinstance(t2, HashSetType):
            return HashSetType(self.unify(t1.element, t2.element, span))

        if isinstance(t1, OptionType) and isinstance(t2, OptionType):
            return OptionType(self.unify(t1.element, t2.element, span))

        if isinstance(t1, PollType) and isinstance(t2, PollType):
            return PollType(self.unify(t1.element, t2.element, span))

        if isinstance(t1, FutureType) and isinstance(t2, FutureType):
            return FutureType(self.unify(t1.output, t2.output, span), t1.is_send and t2.is_send)

        if isinstance(t1, ResultType) and isinstance(t2, ResultType):
            return ResultType(self.unify(t1.ok_type, t2.ok_type, span), self.unify(t1.err_type, t2.err_type, span))

        if isinstance(t1, StructType) and isinstance(t2, StructType) and t1.name == t2.name:
            return t1

        if isinstance(t1, EnumType) and isinstance(t2, EnumType) and t1.name == t2.name:
            return t1

        if isinstance(t1, ClosureType) and isinstance(t2, ClosureType) and len(t1.params) == len(t2.params):
            for p1, p2 in zip(t1.params, t2.params):
                self.unify(p1, p2, span)
            self.unify(t1.ret_type, t2.ret_type, span)
            if not self._fn_kind_satisfies(t2.fn_kind, t1.fn_kind):
                self.diagnostics.error(
                    f"expected a closure that implements the `{t1.fn_kind}` trait, but this closure only implements `{t2.fn_kind}`",
                    span,
                    code="E0525",
                )
            return t2

        if isinstance(t1, ClosureType) and isinstance(t2, FnType) and len(t1.params) == len(t2.params):
            for p1, p2 in zip(t1.params, t2.params):
                self.unify(p1, p2, span)
            self.unify(t1.ret_type, t2.ret_type, span)
            return t1

        if isinstance(t1, FnType) and isinstance(t2, ClosureType) and len(t1.params) == len(t2.params):
            if not t2.captures:
                for p1, p2 in zip(t1.params, t2.params):
                    self.unify(p1, p2, span)
                self.unify(t1.ret_type, t2.ret_type, span)
                return t1

        if isinstance(t1, FnType) and isinstance(t2, FnType) and len(t1.params) == len(t2.params):
            for p1, p2 in zip(t1.params, t2.params):
                self.unify(p1, p2, span)
            self.unify(t1.ret_type, t2.ret_type, span)
            return t1

        self.diagnostics.error(f"mismatched types: expected `{t1}`, found `{t2}`", span, code="E0308")
        return ERR_TYPE

    @staticmethod
    def _tvar_compatible(tv: TypeVar, target: RustType) -> bool:
        if tv.kind == "int":
            return target.is_integer() or isinstance(target, TypeVar)
        if tv.kind == "float":
            return target.is_float() or isinstance(target, TypeVar)
        return True

    def _trait_has_supertrait(self, sub_trait: str, target_super: str, visited: Optional[Set[str]] = None) -> bool:
        if sub_trait == target_super:
            return True
        if visited is None:
            visited = set()
        if sub_trait in visited:
            return False
        visited.add(sub_trait)
        tdef = self.trait_defs.get(sub_trait)
        if not tdef:
            return False
        for st in getattr(tdef, "supertraits", []):
            if isinstance(st, ASTPathType) and st.segments:
                sname = st.segments[-1].name
                if self._trait_has_supertrait(sname, target_super, visited):
                    return True
        return False

    def _check_supertrait_obligations(self) -> None:
        for target_ty, t_name, span in self._pending_supertrait_checks:
            tdef = self.trait_defs.get(t_name)
            if not tdef:
                continue
            for st in getattr(tdef, "supertraits", []):
                if isinstance(st, ASTPathType) and st.segments:
                    sname = st.segments[-1].name
                    if not self._type_implements_trait(target_ty, sname, exclude_trait=t_name):
                        self.diagnostics.error(
                            f"the trait bound `{target_ty}: {sname}` is not satisfied",
                            span,
                            code="E0277",
                            help=f"the trait `{t_name}` requires `{sname}` to be implemented for `{target_ty}`",
                        )

    def _match_generic_pattern(self, pattern_ty: RustType, concrete_ty: RustType, bindings: Dict[str, RustType]) -> bool:
        pattern_ty = self.resolve_tv(pattern_ty)
        concrete_ty = self.resolve_tv(concrete_ty)
        if isinstance(pattern_ty, TypeParamType):
            if pattern_ty.name in bindings:
                return bindings[pattern_ty.name] == concrete_ty
            bindings[pattern_ty.name] = concrete_ty
            return True
        if isinstance(pattern_ty, StructType) and isinstance(concrete_ty, StructType):
            if pattern_ty.name != concrete_ty.name or len(pattern_ty.type_args) != len(concrete_ty.type_args):
                return False
            return all(self._match_generic_pattern(pa, ca, bindings) for pa, ca in zip(pattern_ty.type_args, concrete_ty.type_args))
        if isinstance(pattern_ty, EnumType) and isinstance(concrete_ty, EnumType):
            if pattern_ty.name != concrete_ty.name or len(pattern_ty.type_args) != len(concrete_ty.type_args):
                return False
            return all(self._match_generic_pattern(pa, ca, bindings) for pa, ca in zip(pattern_ty.type_args, concrete_ty.type_args))
        return pattern_ty == concrete_ty

    def _check_unsize_coercion(self, concrete: RustType, dyn_ty: DynTraitType, span: Span) -> bool:
        concrete = self.resolve_tv(concrete)
        if isinstance(concrete, ErrorType):
            return False
        if not self._type_implements_trait(concrete, dyn_ty.trait_name):
            self.diagnostics.error(
                f"the trait bound `{concrete}: {dyn_ty.trait_name}` is not satisfied",
                span,
                code="E0277",
            )
            return False
        for auto_tr in dyn_ty.auto_traits:
            if not self._type_implements_trait(concrete, auto_tr):
                self.diagnostics.error(
                    f"`{concrete}` cannot be `{auto_tr}` safely",
                    span,
                    code="E0277",
                )
                return False
        if dyn_ty.assoc_bindings:
            impl_assoc = self.associated_types.get(self._type_key(concrete), {})
            for aname, exp_aty in dyn_ty.assoc_bindings:
                if aname in impl_assoc:
                    self.unify(exp_aty, impl_assoc[aname], span)
        return True

    def _is_send_or_sync(self, ty: RustType, trait_name: str, seen: set) -> bool:
        ty = self.resolve_tv(ty)
        if isinstance(ty, DynTraitType):
            return trait_name in ty.auto_traits
        if isinstance(ty, (PrimitiveType, TypeParamType)) or ty in (STRING, STR, UNIT, NEVER, ERR_TYPE):
            return True
        if isinstance(ty, RcType):
            return False
        if isinstance(ty, WeakType):
            if not ty.is_sync:
                return False
            return self._is_send_or_sync(ty.element, "Send", seen) and self._is_send_or_sync(ty.element, "Sync", seen)
        if isinstance(ty, ArcType):
            return self._is_send_or_sync(ty.element, "Send", seen) and self._is_send_or_sync(ty.element, "Sync", seen)
        if isinstance(ty, RefType):
            if trait_name == "Send" and ty.mutable:
                return self._is_send_or_sync(ty.inner, "Send", seen)
            return self._is_send_or_sync(ty.inner, "Sync", seen)
        if isinstance(ty, (BoxType, VecType, ArrayType, SliceType, OptionType, HashSetType)):
            return self._is_send_or_sync(ty.element, trait_name, seen)
        if isinstance(ty, ResultType):
            return self._is_send_or_sync(ty.ok_type, trait_name, seen) and self._is_send_or_sync(ty.err_type, trait_name, seen)
        if isinstance(ty, HashMapType):
            return self._is_send_or_sync(ty.key, trait_name, seen) and self._is_send_or_sync(ty.value, trait_name, seen)
        if isinstance(ty, TupleType):
            return all(self._is_send_or_sync(e, trait_name, seen) for e in ty.elements)
        if isinstance(ty, StructType):
            if ty.name in seen:
                return True
            seen = set(seen) | {ty.name}
            return all(self._is_send_or_sync(ft, trait_name, seen) for ft in ty.fields.values()) and all(
                self._is_send_or_sync(ft, trait_name, seen) for ft in ty.tuple_fields
            )
        if isinstance(ty, EnumType):
            if ty.name in seen:
                return True
            seen = set(seen) | {ty.name}
            return all(
                self._is_send_or_sync(vt, trait_name, seen)
                for vfields in ty.variants.values()
                for vt in vfields
            )
        return True

    def _type_implements_trait(self, ty: RustType, trait_name: str, exclude_trait: Optional[str] = None) -> bool:
        ty = self.resolve_tv(ty)
        if isinstance(ty, TypeParamType):
            return any(self._trait_has_supertrait(b, trait_name) for b in ty.bounds)
        tkey = self._type_key(ty)
        direct_traits = {dt for dt in self.trait_impls.get(tkey, set()) if dt != exclude_trait}
        if any(self._trait_has_supertrait(dt, trait_name) for dt in direct_traits):
            return True
        if trait_name in ("Send", "Sync"):
            return self._is_send_or_sync(ty, trait_name, set())
        if trait_name in ("Fn", "FnMut", "FnOnce"):
            if isinstance(ty, FnType):
                return True
            if isinstance(ty, ClosureType):
                return self._fn_kind_satisfies(ty.fn_kind, trait_name)
            return False
        if trait_name == "UnwindSafe":
            return self._is_unwind_safe(ty)
        if trait_name == "RefUnwindSafe":
            return self._is_ref_unwind_safe(ty)
        if trait_name == "Copy":
            return ty.is_copy()
        if trait_name in ("Clone", "Debug", "PartialEq", "Default"):
            if isinstance(ty, PrimitiveType) or ty == STRING or isinstance(ty, (VecType, BoxType, RcType, ArcType, OptionType, ResultType)):
                return True
        if trait_name == "Display":
            if isinstance(ty, PrimitiveType) or ty == STRING:
                return True
        if trait_name in ("Eq", "PartialOrd", "Ord", "Hash"):
            if isinstance(ty, PrimitiveType) and not ty.is_float():
                return True
            if ty == STRING:
                return True
        # Check generic trait implementations (e.g. impl<T> Trait for Wrapper<T> or impl<T: Bound> Trait for T)
        for impl_trait, _, pat_ty, impl_bounds in self.generic_trait_impls:
            if not self._trait_has_supertrait(impl_trait, trait_name):
                continue
            bindings: Dict[str, RustType] = {}
            if self._match_generic_pattern(pat_ty, ty, bindings):
                ok = True
                for tp_name, req_bounds in impl_bounds.items():
                    bound_ty = bindings.get(tp_name)
                    if bound_ty is not None:
                        for rb in req_bounds:
                            if not self._type_implements_trait(bound_ty, rb):
                                ok = False
                                break
                    if not ok:
                        break
                if ok:
                    return True
        return False
