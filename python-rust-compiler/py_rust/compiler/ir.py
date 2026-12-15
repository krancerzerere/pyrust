"""Typed Control-Flow Graph (CFG) Three-Address Code Intermediate Representation (IR) and AST lowering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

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
    ForExpr,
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
    PathExpr,
    Pattern,
    RangeExpr,
    RangePattern,
    RefExpr,
    RefPattern,
    RepeatArrayExpr,
    ReturnExpr,
    StructDef,
    StructInitExpr,
    StructPattern,
    TryExpr,
    TupleExpr,
    TuplePattern,
    UnaryExpr,
    WhileExpr,
    WildcardPattern,
)
from .type_checker import TypeChecker
from .types import (
    BOOL,
    ERR_TYPE,
    I32,
    NEVER,
    STR,
    STRING,
    UNIT,
    USIZE,
    ArrayType,
    ArcType,
    BoxType,
    ClosureType,
    DynTraitType,
    FnType,
    RcType,
    EnumType,
    HashMapType,
    HashSetType,
    OptionType,
    PollType,
    FutureType,
    PrimitiveType,
    RangeType,
    RefType,
    ResultType,
    RustType,
    StructType,
    TupleType,
    TypeParamType,
    VecType,
    WeakType,
)


# === IR Instructions ===

@dataclass
class IRInstr:
    pass


@dataclass
class IRConst(IRInstr):
    dest: str
    value: object
    ty: RustType


@dataclass
class IRCopy(IRInstr):
    dest: str
    src: str
    ty: RustType


@dataclass
class IRBinOp(IRInstr):
    dest: str
    op: str
    left: str
    right: str
    ty: RustType


@dataclass
class IRUnOp(IRInstr):
    dest: str
    op: str
    operand: str
    ty: RustType


@dataclass
class IRCast(IRInstr):
    dest: str
    src: str
    target_ty: RustType


@dataclass
class IRAddrOf(IRInstr):
    dest: str
    var_name: str
    mutable: bool
    ty: RustType


@dataclass
class IRLoad(IRInstr):
    dest: str
    ptr: str
    ty: RustType


@dataclass
class IRStore(IRInstr):
    ptr: str
    value: str
    ty: RustType


@dataclass
class IRCall(IRInstr):
    dest: Optional[str]
    func_name: str
    args: List[str]
    ty: RustType


@dataclass
class IRMethodCall(IRInstr):
    dest: Optional[str]
    receiver: str
    rec_ty: RustType
    method: str
    args: List[str]
    arg_tys: List[RustType]
    ty: RustType


@dataclass
class IRStructInit(IRInstr):
    dest: str
    struct_name: str
    fields: List[Tuple[str, str]]
    ty: RustType


@dataclass
class IRFieldGet(IRInstr):
    dest: str
    obj: str
    obj_ty: RustType
    field_name: str
    ty: RustType


@dataclass
class IRFieldSet(IRInstr):
    obj: str
    obj_ty: RustType
    field_name: str
    value: str
    ty: RustType


@dataclass
class IRTupleInit(IRInstr):
    dest: str
    elements: List[str]
    ty: RustType


@dataclass
class IRArrayInit(IRInstr):
    dest: str
    elements: List[str]
    ty: RustType


@dataclass
class IRIndexGet(IRInstr):
    dest: str
    obj: str
    obj_ty: RustType
    index: str
    ty: RustType


@dataclass
class IRIndexSet(IRInstr):
    obj: str
    obj_ty: RustType
    index: str
    value: str
    ty: RustType


@dataclass
class IREnumInit(IRInstr):
    dest: str
    enum_name: str
    variant: str
    tag: int
    payload: List[str]
    ty: RustType


@dataclass
class IREnumTag(IRInstr):
    dest: str
    obj: str
    obj_ty: RustType


@dataclass
class IREnumPayload(IRInstr):
    dest: str
    obj: str
    obj_ty: RustType
    variant: str
    index: int
    ty: RustType


@dataclass
class IRJump(IRInstr):
    target: str


@dataclass
class IRBranch(IRInstr):
    cond: str
    true_target: str
    false_target: str


@dataclass
class IRReturn(IRInstr):
    value: Optional[str] = None
    ty: RustType = UNIT


@dataclass
class IRPrint(IRInstr):
    fmt: Optional[str]
    args: List[Tuple[str, RustType]]
    newline: bool = True


@dataclass
class IRFormat(IRInstr):
    dest: str
    fmt: Optional[str]
    args: List[Tuple[str, RustType]]


@dataclass
class IRAssert(IRInstr):
    cond: str
    message: str


@dataclass
class IRPanic(IRInstr):
    message: str

@dataclass
class IRDrop(IRInstr):
    var_name: str
    flag_name: Optional[str]
    ty: RustType


@dataclass
class IRZeroField(IRInstr):
    obj: str
    obj_ty: RustType
    field_path: List[str]
    field_ty: RustType


@dataclass
class IRClosureInit(IRInstr):
    dest: str
    fn_name: str
    captures: List[Tuple[str, str, RustType, str]]  # (cap_name, val_or_ptr, cap_val_ty, mode)
    ty: ClosureType


@dataclass
class IRFnToClosure(IRInstr):
    dest: str
    fn_name: str
    ty: RustType


@dataclass
class IRClosureCall(IRInstr):
    dest: Optional[str]
    closure_var: str
    args: List[str]
    arg_tys: List[RustType]
    ty: RustType


@dataclass
class IRClosureEnvGet(IRInstr):
    dest: str
    env_var: str
    cap_name: str
    ty: RustType
    mode: str


@dataclass
class IRClosureEnvGetPtr(IRInstr):
    dest: str
    env_var: str
    cap_name: str
    ptr_ty: RustType
    mode: str


@dataclass
class IRClosureEnvSet(IRInstr):
    env_var: str
    cap_name: str
    value: str
    ty: RustType
    mode: str


@dataclass
class IRClosureEnvConsumed(IRInstr):
    env_var: str
    cap_name: str


@dataclass
class BasicBlock:
    label: str
    instrs: List[IRInstr] = field(default_factory=list)

    def is_terminated(self) -> bool:
        return bool(self.instrs) and isinstance(self.instrs[-1], (IRJump, IRBranch, IRReturn, IRPanic))


@dataclass
class IRFutureInit(IRInstr):
    dest: str
    poll_fn_name: str
    captures: List[Tuple[str, str, RustType, str]]  # (local_ir_name, val_or_ptr, ty, mode)
    ty: FutureType


@dataclass
class IRFuturePoll(IRInstr):
    is_ready_dest: str
    val_dest: Optional[str]
    fut_var: str
    out_ty: RustType


@dataclass
class IRFuturePack(IRInstr):
    dest: str
    obj_var: str
    obj_ty: RustType
    poll_method: str
    out_ty: RustType


@dataclass
class IRFutureBlockOn(IRInstr):
    dest: Optional[str]
    fut_var: str
    out_ty: RustType


@dataclass
class IRFutureYieldNow(IRInstr):
    dest: str


@dataclass
class IRFutureReady(IRInstr):
    dest: str
    val: str
    val_ty: RustType


@dataclass
class IRAsyncDispatch(IRInstr):
    poll_fn_name: str


@dataclass
class IRAsyncSuspend(IRInstr):
    state_id: int
    poll_fn_name: str


@dataclass
class IRFunction:
    name: str
    params: List[Tuple[str, RustType]]
    ret_type: RustType
    blocks: List[BasicBlock] = field(default_factory=list)
    locals: Dict[str, RustType] = field(default_factory=dict)
    drop_order: List[Tuple[str, str, RustType]] = field(default_factory=list)
    is_closure: bool = False
    closure_captures: Tuple[Tuple[str, RustType, str], ...] = ()
    fn_trait_bounds: Dict[str, ClosureType] = field(default_factory=dict)
    is_async_poll: bool = False
    async_output_ty: Optional[RustType] = None
    async_resume_blocks: List[Tuple[int, str]] = field(default_factory=list)
    async_init_vars: List[Tuple[str, str, RustType]] = field(default_factory=list)

    def format(self) -> str:
        p_str = ", ".join(f"{n}: {t}" for n, t in self.params)
        lines = [f"fn {self.name}({p_str}) -> {self.ret_type} {{"]
        for bb in self.blocks:
            lines.append(f"  {bb.label}:")
            for ins in bb.instrs:
                lines.append(f"    {ins}")
        lines.append("}")
        return "\n".join(lines)


@dataclass
class IRVtableMethod:
    name: str
    origin_trait: str
    impl_fn_name: str
    takes_self_by_value: bool
    self_mut: bool
    param_tys: List[RustType]
    ret_ty: RustType


@dataclass
class IRVtable:
    trait_name: str
    concrete_ty: RustType
    concrete_key: str
    methods: List[IRVtableMethod] = field(default_factory=list)


@dataclass
class IRDynPack(IRInstr):
    dest: str
    src: str
    concrete_ty: RustType
    concrete_key: str
    src_ty: RustType
    dyn_ty: RustType
    kind: str  # "ref", "mut_ref", "box", "rc", "arc"


@dataclass
class IRDynCall(IRInstr):
    dest: Optional[str]
    receiver: str
    receiver_ty: RustType
    dyn_ty: DynTraitType
    method: str
    args: List[str]
    arg_tys: List[RustType]
    ret_ty: RustType


@dataclass
class IRModule:
    structs: Dict[str, StructType] = field(default_factory=dict)
    enums: Dict[str, EnumType] = field(default_factory=dict)
    functions: List[IRFunction] = field(default_factory=list)
    globals: Dict[str, Tuple[RustType, object]] = field(default_factory=dict)
    vtables: Dict[Tuple[str, str], IRVtable] = field(default_factory=dict)

    def format(self) -> str:
        return "\n\n".join(f.format() for f in self.functions)


class IRLowerer:
    """Lowers typed Rust AST into CFG Three-Address Code IR."""

    def __init__(self, tc: TypeChecker) -> None:
        self.tc = tc
        self.module = IRModule()
        self._cur_fn: Optional[IRFunction] = None
        self._cur_bb: Optional[BasicBlock] = None
        self._temp_id = 0
        self._block_id = 0
        self._closure_id = 0
        self._var_map: List[Dict[str, str]] = []
        self._loop_stack: List[Tuple[str, str, Optional[str]]] = []  # (continue_lbl, break_lbl, break_dest)
        self._drop_scopes: List[List[Tuple[str, str, RustType]]] = []
        self._var_drop_flags: Dict[str, str] = {}
        self._loop_drop_depths: List[int] = []
        self._temp_drops: List[List[Tuple[str, RustType]]] = []
        self._closure_captures: Dict[str, Tuple[RustType, str]] = {}
        self._cur_fn_trait_bounds: Dict[str, ClosureType] = {}

    def lower_crate(self, crate: Crate) -> IRModule:
        for name, (_, st) in self.tc.struct_defs.items():
            self.module.structs[name] = st
        for name, (_, et) in self.tc.enum_defs.items():
            self.module.enums[name] = et
        self._lower_items(crate.items, prefix="")
        return self.module

    def _lower_items(self, items: List[Item], prefix: str) -> None:
        for item in items:
            if isinstance(item, FnDef) and item.body is not None:
                # Skip uninstantiated generic functions? No, lower them cleanly; types are resolved or generic
                full_name = f"{prefix}{item.name}" if prefix else item.name
                self._lower_fn(item, full_name)
            elif isinstance(item, ImplBlock):
                target_ty = self.tc._eval_type_expr(item.target_type, {})
                tkey = self.tc._type_key(target_ty)
                for m in item.items:
                    if m.body is not None:
                        self._lower_fn(m, f"{tkey}__{m.name}", self_ty=target_ty)
            elif isinstance(item, ConstDef):
                cty = self.tc._eval_type_expr(item.type_ann, {})
                if isinstance(item.value, LiteralExpr):
                    self.module.globals[item.name] = (cty, item.value.value)
            elif isinstance(item, ModDef) and item.items is not None:
                self._lower_items(item.items, prefix=f"{prefix}{item.name}__")

    def _new_temp(self, ty: RustType = UNIT) -> str:
        name = f"%t{self._temp_id}"
        self._temp_id += 1
        if self._cur_fn is not None:
            self._cur_fn.locals[name] = ty
        return name

    def _new_block(self, hint: str = "bb") -> BasicBlock:
        lbl = f"{hint}_{self._block_id}"
        self._block_id += 1
        bb = BasicBlock(lbl)
        if self._cur_fn is not None:
            self._cur_fn.blocks.append(bb)
        return bb

    def _emit(self, instr: IRInstr) -> None:
        if self._cur_bb is not None and not self._cur_bb.is_terminated():
            self._cur_bb.instrs.append(instr)

    def _push_vars(self) -> None:
        self._var_map.append({})

    def _pop_vars(self) -> None:
        self._var_map.pop()

    def _bind_var(self, src_name: str, ir_name: str, ty: RustType) -> None:
        self._var_map[-1][src_name] = ir_name
        if self._cur_fn is not None:
            self._cur_fn.locals[ir_name] = ty

    def _has_var(self, src_name: str) -> bool:
        return any(src_name in m for m in self._var_map)

    def _lookup_var(self, src_name: str) -> str:
        for m in reversed(self._var_map):
            if src_name in m:
                return m[src_name]
        return src_name

    def _expr_ty(self, expr: Expr) -> RustType:
        return self.tc.finalize_type(self.tc.expr_types.get(id(expr), UNIT))


    def _ensure_vtable(self, trait_name: str, concrete_ty: RustType) -> IRVtable:
        concrete_ty = self.tc.finalize_type(concrete_ty)
        ckey = self.tc._type_key(concrete_ty)
        key = (trait_name, ckey)
        if key in self.module.vtables:
            return self.module.vtables[key]
        vt = IRVtable(trait_name=trait_name, concrete_ty=concrete_ty, concrete_key=ckey)
        seen_methods: set = set()
        for tname in self.tc._collect_trait_hierarchy(trait_name):
            tdef = self.tc.trait_defs.get(tname)
            if tdef is None:
                continue
            for m in tdef.methods:
                if m.name in seen_methods:
                    continue
                if self.tc._method_has_self_sized(m):
                    continue
                seen_methods.add(m.name)
                takes_self_val = bool(m.params and m.params[0].is_self and not m.params[0].is_ref_self)
                self_mut = bool(m.params and m.params[0].is_ref_self and m.params[0].is_mut_self)
                sig = self.tc.methods.get(ckey, {}).get(m.name)
                if sig is not None:
                    param_tys = [self.tc.finalize_type(pt) for _, pt in (sig.params[1:] if sig.has_self else sig.params)]
                    ret_ty = self.tc.finalize_type(sig.ret_type)
                else:
                    env = {"Self": concrete_ty}
                    param_tys = [
                        self.tc.finalize_type(self.tc._eval_type_expr(pm.type_ann, env) if pm.type_ann else UNIT)
                        for pm in m.params if not pm.is_self
                    ]
                    ret_ty = self.tc.finalize_type(self.tc._eval_type_expr(m.ret_type, env) if m.ret_type else UNIT)
                vt.methods.append(
                    IRVtableMethod(
                        name=m.name,
                        origin_trait=tdef.name,
                        impl_fn_name=f"{ckey}__{m.name}",
                        takes_self_by_value=takes_self_val,
                        self_mut=self_mut,
                        param_tys=param_tys,
                        ret_ty=ret_ty,
                    )
                )
        self.module.vtables[key] = vt
        return vt

    def _unsize_info(self, src_ty: RustType, target_ty: RustType) -> Optional[Tuple[str, RustType, DynTraitType]]:
        src_ty = self.tc.finalize_type(src_ty)
        target_ty = self.tc.finalize_type(target_ty)
        if isinstance(target_ty, RefType) and isinstance(target_ty.inner, DynTraitType):
            if isinstance(src_ty, RefType) and not isinstance(src_ty.inner, DynTraitType):
                return ("mut_ref" if target_ty.mutable else "ref", src_ty.inner, target_ty.inner)
        if isinstance(target_ty, BoxType) and isinstance(target_ty.element, DynTraitType):
            if isinstance(src_ty, BoxType) and not isinstance(src_ty.element, DynTraitType):
                return ("box", src_ty.element, target_ty.element)
        if isinstance(target_ty, RcType) and isinstance(target_ty.element, DynTraitType):
            if isinstance(src_ty, RcType) and not isinstance(src_ty.element, DynTraitType):
                return ("rc", src_ty.element, target_ty.element)
        if isinstance(target_ty, ArcType) and isinstance(target_ty.element, DynTraitType):
            if isinstance(src_ty, ArcType) and not isinstance(src_ty.element, DynTraitType):
                return ("arc", src_ty.element, target_ty.element)
        return None

    def _consume_temp_drop(self, val: str) -> None:
        self._consume_temp(val)

    def _maybe_emit_unsize(self, val: str, src_ty: RustType, target_ty: RustType, register_temp: bool = True) -> Tuple[str, RustType]:
        info = self._unsize_info(src_ty, target_ty)
        if info is None:
            return val, self.tc.finalize_type(src_ty)
        kind, concrete_ty, dyn_trait = info
        self._ensure_vtable(dyn_trait.trait_name, concrete_ty)
        self._consume_temp_drop(val)
        if val in self._var_drop_flags:
            self._emit(IRConst(self._var_drop_flags[val], False, BOOL))
        target_ty = self.tc.finalize_type(target_ty)
        dest = self._new_temp(target_ty)
        self._emit(IRDynPack(dest, val, concrete_ty, self.tc._type_key(concrete_ty), self.tc.finalize_type(src_ty), target_ty, kind))
        if register_temp:
            self._register_temp_drop(dest, target_ty)
        return dest, target_ty

    def _needs_drop(self, ty: RustType, seen: Optional[set] = None) -> bool:
        ty = self.tc.finalize_type(ty)
        if ty == STRING:
            return True
        if isinstance(ty, (BoxType, RcType, ArcType, WeakType, VecType, HashMapType, HashSetType, ClosureType, FutureType)):
            return True
        if isinstance(ty, TypeParamType) and ty.name in self._cur_fn_trait_bounds:
            return True
        if isinstance(ty, OptionType):
            return self._needs_drop(ty.element, seen)
        if isinstance(ty, PollType):
            return self._needs_drop(ty.element, seen)
        if isinstance(ty, ResultType):
            return self._needs_drop(ty.ok_type, seen) or self._needs_drop(ty.err_type, seen)
        if isinstance(ty, TupleType):
            return any(self._needs_drop(e, seen) for e in ty.elements)
        if isinstance(ty, ArrayType):
            return self._needs_drop(ty.element, seen)
        if isinstance(ty, StructType):
            tkey = self.tc._type_key(ty)
            if "drop" in self.tc.methods.get(tkey, {}):
                return True
            seen = set() if seen is None else set(seen)
            if tkey in seen:
                return False
            seen.add(tkey)
            return any(self._needs_drop(ft, seen) for ft in ty.fields.values()) or any(
                self._needs_drop(ft, seen) for ft in ty.tuple_fields
            )
        if isinstance(ty, EnumType):
            tkey = self.tc._type_key(ty)
            if "drop" in self.tc.methods.get(tkey, {}):
                return True
            seen = set() if seen is None else set(seen)
            if tkey in seen:
                return False
            seen.add(tkey)
            return any(
                self._needs_drop(vt, seen)
                for vfields in ty.variants.values()
                for vt in vfields
            )
        return False

    def _push_drop_scope(self) -> None:
        self._drop_scopes.append([])

    def _pop_drop_scope(self) -> None:
        entries = self._drop_scopes.pop()
        if self._cur_bb is not None and not self._cur_bb.is_terminated():
            for ir_var, flag_name, ty in reversed(entries):
                self._emit(IRDrop(ir_var, flag_name, ty))

    def _register_drop_var(self, ir_var: str, ty: RustType, initialized: bool = True) -> Optional[str]:
        ty = self.tc.finalize_type(ty)
        if not self._needs_drop(ty):
            return None
        flag_name = f"__drop_{ir_var}_{self._temp_id}"
        self._temp_id += 1
        if self._cur_fn is not None:
            self._cur_fn.locals[flag_name] = BOOL
        self._emit(IRConst(flag_name, initialized, BOOL))
        if self._drop_scopes:
            self._drop_scopes[-1].append((ir_var, flag_name, ty))
        if self._cur_fn is not None:
            self._cur_fn.drop_order.append((ir_var, flag_name, ty))
        self._var_drop_flags[ir_var] = flag_name
        return flag_name

    def _emit_drops_for_return(self) -> None:
        if self._cur_bb is None or self._cur_bb.is_terminated():
            return
        for scope in reversed(self._drop_scopes):
            for ir_var, flag_name, ty in reversed(scope):
                self._emit(IRDrop(ir_var, flag_name, ty))

    def _emit_drops_to_depth(self, depth: int) -> None:
        if self._cur_bb is None or self._cur_bb.is_terminated():
            return
        for scope in reversed(self._drop_scopes[depth:]):
            for ir_var, flag_name, ty in reversed(scope):
                self._emit(IRDrop(ir_var, flag_name, ty))

    def _push_temp_scope(self) -> None:
        self._temp_drops.append([])

    def _register_temp_drop(self, temp_var: str, ty: RustType) -> None:
        ty = self.tc.finalize_type(ty)
        if self._temp_drops and self._needs_drop(ty):
            flag_name = f"__tdrop_{self._temp_id}"
            self._temp_id += 1
            if self._cur_fn is not None:
                self._cur_fn.locals[flag_name] = BOOL
                self._cur_fn.drop_order.append((temp_var, flag_name, ty))
            self._emit(IRConst(flag_name, True, BOOL))
            self._temp_drops[-1].append((temp_var, flag_name, ty))

    def _consume_temp(self, temp_var: Optional[str]) -> None:
        if not temp_var:
            return
        for scope in reversed(self._temp_drops):
            for i in range(len(scope) - 1, -1, -1):
                if scope[i][0] == temp_var:
                    _, flag_name, _ = scope.pop(i)
                    self._emit(IRConst(flag_name, False, BOOL))
                    return

    def _flush_temp_scope(self) -> None:
        entries = self._temp_drops.pop()
        if self._cur_bb is not None and not self._cur_bb.is_terminated():
            for tvar, flag_name, tty in reversed(entries):
                self._emit(IRDrop(tvar, flag_name, tty))

    def _mark_moved(self, expr: Expr, ir_val: Optional[str] = None) -> None:
        if ir_val is not None:
            self._consume_temp(ir_val)
        ty = self._expr_ty(expr)
        if not self._needs_drop(ty):
            return
        if isinstance(expr, IdentExpr):
            if not self._has_var(expr.name) and expr.name in self._closure_captures:
                _, mode = self._closure_captures[expr.name]
                if mode == "move":
                    self._emit(IRClosureEnvConsumed("__env", expr.name))
                return
            ir_name = self._lookup_var(expr.name)
            flag_name = self._var_drop_flags.get(ir_name)
            if flag_name is not None:
                self._emit(IRConst(flag_name, False, BOOL))
        elif isinstance(expr, FieldExpr):
            path: List[str] = []
            cur: Expr = expr
            while isinstance(cur, FieldExpr):
                path.append(cur.field_name)
                cur = cur.receiver
            if isinstance(cur, IdentExpr):
                root_ir = self._lookup_var(cur.name)
                root_ty = self._expr_ty(cur)
                if not isinstance(root_ty, (RefType, BoxType, RcType, ArcType)):
                    self._emit(IRZeroField(root_ir, root_ty, list(reversed(path)), ty))

    def _lower_fn(self, fn: FnDef, name: str, self_ty: Optional[RustType] = None) -> None:
        sig = self.tc.methods[self.tc._type_key(self_ty)][fn.name] if self_ty is not None else self.tc.fn_sigs[fn.name]
        params = [(pname, self.tc.finalize_type(pty)) for pname, pty in sig.params]
        ret_ty = self.tc.finalize_type(sig.ret_type)

        is_async = getattr(fn, "is_async", False)
        if is_async:
            out_ty = ret_ty.output if isinstance(ret_ty, FutureType) else ret_ty
            poll_name = f"__async_poll_{name}"
            wrap_fn = IRFunction(name=name, params=params, ret_type=ret_ty, fn_trait_bounds=dict(sig.fn_trait_bounds))
            wrap_bb = BasicBlock("entry_0")
            wrap_fn.blocks.append(wrap_bb)
            caps = []
            init_vars = []
            for pname, pty in params:
                ir_p = f"{pname}_p"
                flag_p = f"__drop_{ir_p}"
                caps.append((ir_p, pname, pty, "move"))
                init_vars.append((ir_p, flag_p, pty))
            dest_f = "%t0"
            wrap_fn.locals[dest_f] = ret_ty
            wrap_bb.instrs.append(IRFutureInit(dest_f, poll_name, caps, ret_ty if isinstance(ret_ty, FutureType) else FutureType(out_ty)))
            wrap_bb.instrs.append(IRReturn(dest_f, ret_ty))
            self.module.functions.append(wrap_fn)

            ir_fn = IRFunction(
                name=poll_name,
                params=[],
                ret_type=PollType(out_ty),
                fn_trait_bounds=dict(sig.fn_trait_bounds),
                is_async_poll=True,
                async_output_ty=out_ty,
                async_init_vars=init_vars,
            )
        else:
            ir_fn = IRFunction(
                name=name,
                params=params,
                ret_type=ret_ty,
                fn_trait_bounds=dict(sig.fn_trait_bounds),
            )
        prev_fn, prev_bb, prev_vars = self._cur_fn, self._cur_bb, self._var_map
        prev_drops, prev_flags, prev_ldepths, prev_tdrops = (
            self._drop_scopes, self._var_drop_flags, self._loop_drop_depths, self._temp_drops
        )
        prev_caps, prev_bounds = self._closure_captures, self._cur_fn_trait_bounds
        self._cur_fn = ir_fn
        self._temp_id = 0
        self._block_id = 0
        self._var_map = [{}]
        self._drop_scopes = []
        self._var_drop_flags = {}
        self._loop_drop_depths = []
        self._temp_drops = []
        self._closure_captures = {}
        self._cur_fn_trait_bounds = dict(sig.fn_trait_bounds)

        entry = self._new_block("entry")
        self._cur_bb = entry
        if is_async:
            self._emit(IRAsyncDispatch(ir_fn.name))
            start_bb = self._new_block("async_start")
            self._emit(IRJump(start_bb.label))
            self._cur_bb = start_bb
        self._push_drop_scope()
        for pname, pty in params:
            bind_name = f"{pname}_p" if is_async else pname
            if is_async:
                ir_fn.locals[bind_name] = pty
            self._bind_var(pname, bind_name, pty)
            self._register_drop_var(bind_name, pty, initialized=True)
            if is_async:
                flag_p = f"__drop_{bind_name}"
                old_f = self._var_drop_flags.get(bind_name)
                if old_f and old_f != flag_p:
                    self._var_drop_flags[bind_name] = flag_p
                    ir_fn.drop_order = [(vn, flag_p if vn == bind_name else fn2, ft) for vn, fn2, ft in ir_fn.drop_order]
                    for scope in self._drop_scopes:
                        for si, (vn, fn2, ft) in enumerate(scope):
                            if vn == bind_name:
                                scope[si] = (vn, flag_p, ft)

        assert fn.body is not None
        eff_ret = ir_fn.async_output_ty if ir_fn.is_async_poll else ret_ty
        res = self._lower_block(fn.body, consume_tail=True)
        if fn.body.tail_expr is not None and eff_ret != UNIT:
            res, _ = self._maybe_emit_unsize(res, self._expr_ty(fn.body.tail_expr), eff_ret, register_temp=False)
        self._pop_drop_scope()
        if not self._cur_bb.is_terminated():
            if eff_ret == UNIT:
                self._emit(IRReturn(None, UNIT))
            else:
                self._emit(IRReturn(res, eff_ret))

        self.module.functions.append(ir_fn)
        self._cur_fn, self._cur_bb, self._var_map = prev_fn, prev_bb, prev_vars
        self._drop_scopes, self._var_drop_flags, self._loop_drop_depths, self._temp_drops = (
            prev_drops, prev_flags, prev_ldepths, prev_tdrops
        )
        self._closure_captures, self._cur_fn_trait_bounds = prev_caps, prev_bounds

    def _lower_block(self, block: BlockExpr, consume_tail: bool = True) -> str:
        self._push_vars()
        self._push_drop_scope()
        for stmt in block.stmts:
            if isinstance(stmt, LetStmt):
                self._push_temp_scope()
                if stmt.init is not None:
                    val = self._lower_expr(stmt.init)
                    val_ty = self._expr_ty(stmt.init)
                    self._mark_moved(stmt.init, val)
                    if stmt.type_ann is not None:
                        ann_ty = self.tc.finalize_type(self.tc._eval_type_expr(stmt.type_ann, {}))
                        val, val_ty = self._maybe_emit_unsize(val, val_ty, ann_ty, register_temp=False)
                        self._consume_temp_drop(val)
                    self._bind_pattern_ir(stmt.pattern, val, val_ty, initialized=True)
                else:
                    val_ty = self.tc._eval_type_expr(stmt.type_ann, {}) if stmt.type_ann is not None else UNIT
                    val = self._zero_val(val_ty)
                    self._bind_pattern_ir(stmt.pattern, val, val_ty, initialized=False)
                self._flush_temp_scope()
            elif isinstance(stmt, ExprStmt):
                self._push_temp_scope()
                self._lower_expr(stmt.expr)
                self._flush_temp_scope()
            elif isinstance(stmt, ItemStmt):
                if isinstance(stmt.item, FnDef) and stmt.item.body is not None:
                    self._lower_fn(stmt.item, stmt.item.name)
        if block.tail_expr is not None:
            if not consume_tail:
                self._push_temp_scope()
            res = self._lower_expr(block.tail_expr)
            if consume_tail:
                self._mark_moved(block.tail_expr, res)
                self._register_temp_drop(res, self._expr_ty(block.tail_expr))
            else:
                self._flush_temp_scope()
        else:
            res = self._zero_val(UNIT)
        self._pop_drop_scope()
        self._pop_vars()
        return res

    def _bind_pattern_ir(self, pat: Pattern, val: str, ty: RustType, initialized: bool = True) -> None:
        if isinstance(pat, IdentPattern):
            ir_name = f"{pat.name}_{self._temp_id}"
            self._temp_id += 1
            self._bind_var(pat.name, ir_name, ty)
            self._emit(IRCopy(ir_name, val, ty))
            self._register_drop_var(ir_name, ty, initialized=initialized)
        elif isinstance(pat, TuplePattern) and isinstance(ty, TupleType):
            for idx, (sub_p, sub_t) in enumerate(zip(pat.elements, ty.elements)):
                tmp = self._new_temp(sub_t)
                self._emit(IRFieldGet(tmp, val, ty, str(idx), sub_t))
                self._bind_pattern_ir(sub_p, tmp, sub_t, initialized=initialized)
        elif isinstance(pat, StructPattern) and isinstance(ty, StructType):
            for f in pat.fields:
                ft = ty.fields.get(f.name, UNIT)
                tmp = self._new_temp(ft)
                self._emit(IRFieldGet(tmp, val, ty, f.name, ft))
                if f.pattern is not None:
                    self._bind_pattern_ir(f.pattern, tmp, ft, initialized=initialized)
                else:
                    ir_name = f"{f.name}_{self._temp_id}"
                    self._temp_id += 1
                    self._bind_var(f.name, ir_name, ft)
                    self._emit(IRCopy(ir_name, tmp, ft))
                    self._register_drop_var(ir_name, ft, initialized=initialized)
        elif isinstance(pat, RefPattern):
            inner_ty = ty.inner if isinstance(ty, RefType) else ty
            tmp = self._new_temp(inner_ty)
            self._emit(IRLoad(tmp, val, inner_ty))
            self._bind_pattern_ir(pat.inner, tmp, inner_ty, initialized=False)
        elif isinstance(pat, WildcardPattern) and initialized and self._needs_drop(ty):
            ir_name = f"__wild_{self._temp_id}"
            self._temp_id += 1
            if self._cur_fn is not None:
                self._cur_fn.locals[ir_name] = ty
            self._emit(IRCopy(ir_name, val, ty))
            self._register_drop_var(ir_name, ty, initialized=True)

    def _zero_val(self, ty: RustType) -> str:
        t = self._new_temp(ty)
        self._emit(IRConst(t, None if ty == UNIT else 0, ty))
        return t

    def _lower_expr(self, expr: Expr) -> str:
        ty = self._expr_ty(expr)

        if isinstance(expr, LiteralExpr):
            t = self._new_temp(ty)
            self._emit(IRConst(t, expr.value, ty))
            return t

        if isinstance(expr, IdentExpr):
            if expr.name == "None":
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, "Option", "None", 0, [], ty))
                return t
            if expr.name in self.module.globals:
                gty, gval = self.module.globals[expr.name]
                t = self._new_temp(gty)
                self._emit(IRConst(t, gval, gty))
                return t
            if expr.name in self.tc.struct_defs and self.tc.struct_defs[expr.name][1].is_unit_struct:
                t = self._new_temp(ty)
                self._emit(IRStructInit(t, expr.name, [], ty))
                return t
            if not self._has_var(expr.name) and expr.name in self._closure_captures:
                cap_ty, mode = self._closure_captures[expr.name]
                t = self._new_temp(cap_ty)
                self._emit(IRClosureEnvGet(t, "__env", expr.name, cap_ty, mode))
                return t
            return self._lookup_var(expr.name)

        if isinstance(expr, PathExpr):
            segs = [s.name for s in expr.segments]
            if len(segs) == 2 and segs[0] in self.module.enums:
                et = self.module.enums[segs[0]]
                tag = list(et.variants.keys()).index(segs[1]) if segs[1] in et.variants else 0
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, segs[0], segs[1], tag, [], ty))
                return t
            if segs == ["Option", "None"]:
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, "Option", "None", 0, [], ty))
                return t
            if len(segs) >= 2 and segs[-2] == "Poll" and segs[-1] == "Pending":
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, "Poll", "Pending", 1, [], ty))
                return t
            return self._zero_val(ty)

        if isinstance(expr, UnaryExpr):
            op = self._lower_expr(expr.operand)
            t = self._new_temp(ty)
            self._emit(IRUnOp(t, expr.op, op, ty))
            return t

        if isinstance(expr, RefExpr):
            if isinstance(expr.operand, IdentExpr):
                if not self._has_var(expr.operand.name) and expr.operand.name in self._closure_captures:
                    _, mode = self._closure_captures[expr.operand.name]
                    t = self._new_temp(ty)
                    self._emit(IRClosureEnvGetPtr(t, "__env", expr.operand.name, ty, mode))
                    return t
                vname = self._lookup_var(expr.operand.name)
                t = self._new_temp(ty)
                self._emit(IRAddrOf(t, vname, expr.mutable, ty))
                return t
            if isinstance(expr.operand, DerefExpr) and isinstance(
                self._expr_ty(expr.operand.operand), RefType
            ):
                return self._lower_expr(expr.operand.operand)
            val = self._lower_expr(expr.operand)
            return val

        if isinstance(expr, DerefExpr):
            ptr = self._lower_expr(expr.operand)
            t = self._new_temp(ty)
            self._emit(IRLoad(t, ptr, ty))
            return t

        if isinstance(expr, BinaryExpr):
            if expr.op in ("&&", "||"):
                return self._lower_short_circuit(expr)
            l = self._lower_expr(expr.left)
            r = self._lower_expr(expr.right)
            t = self._new_temp(ty)
            self._emit(IRBinOp(t, expr.op, l, r, ty))
            return t

        if isinstance(expr, AssignExpr):
            val = self._lower_expr(expr.value)
            self._mark_moved(expr.value, val)
            val, _ = self._maybe_emit_unsize(val, self._expr_ty(expr.value), self._expr_ty(expr.target), register_temp=False)
            self._lower_assign_target(expr.target, val)
            return self._zero_val(UNIT)

        if isinstance(expr, CompoundAssignExpr):
            op = expr.op[:-1]  # "+=" -> "+"
            cur = self._lower_expr(expr.target)
            rhs = self._lower_expr(expr.value)
            t_ty = self._expr_ty(expr.target)
            tmp = self._new_temp(t_ty)
            self._emit(IRBinOp(tmp, op, cur, rhs, t_ty))
            self._lower_assign_target(expr.target, tmp)
            return self._zero_val(UNIT)

        if isinstance(expr, CastExpr):
            src = self._lower_expr(expr.expr)
            src_ty = self._expr_ty(expr.expr)
            if self._unsize_info(src_ty, ty) is not None:
                self._mark_moved(expr.expr, src)
                packed, _ = self._maybe_emit_unsize(src, src_ty, ty, register_temp=True)
                return packed
            t = self._new_temp(ty)
            self._emit(IRCast(t, src, ty))
            return t

        if isinstance(expr, BlockExpr):
            return self._lower_block(expr)

        if isinstance(expr, IfExpr):
            return self._lower_if(expr, ty)

        if isinstance(expr, MatchExpr):
            return self._lower_match(expr, ty)

        if isinstance(expr, LoopExpr):
            return self._lower_loop(expr, ty)

        if isinstance(expr, WhileExpr):
            return self._lower_while(expr)

        if isinstance(expr, ForExpr):
            return self._lower_for(expr)

        if isinstance(expr, BreakExpr):
            if self._loop_stack:
                _, brk_lbl, brk_dest = self._loop_stack[-1]
                if expr.value is not None and brk_dest is not None:
                    v = self._lower_expr(expr.value)
                    self._mark_moved(expr.value, v)
                    self._emit(IRCopy(brk_dest, v, self._expr_ty(expr.value)))
                if self._loop_drop_depths:
                    self._emit_drops_to_depth(self._loop_drop_depths[-1])
                self._emit(IRJump(brk_lbl))
            return self._zero_val(NEVER)

        if isinstance(expr, ContinueExpr):
            if self._loop_stack:
                cont_lbl, _, _ = self._loop_stack[-1]
                if self._loop_drop_depths:
                    self._emit_drops_to_depth(self._loop_drop_depths[-1])
                self._emit(IRJump(cont_lbl))
            return self._zero_val(NEVER)

        if isinstance(expr, ReturnExpr):
            v = self._lower_expr(expr.value) if expr.value is not None else None
            rty = self._expr_ty(expr.value) if expr.value is not None else UNIT
            if expr.value is not None and v is not None:
                self._mark_moved(expr.value, v)
                if self._cur_fn is not None:
                    target_r = self._cur_fn.async_output_ty if self._cur_fn.is_async_poll else self._cur_fn.ret_type
                    if target_r is not None and target_r != UNIT:
                        v, rty = self._maybe_emit_unsize(v, rty, target_r, register_temp=False)
            self._emit_drops_for_return()
            self._emit(IRReturn(v, rty))
            return self._zero_val(NEVER)

        if isinstance(expr, TupleExpr):
            els = []
            for e in expr.elements:
                ev = self._lower_expr(e)
                self._mark_moved(e, ev)
                els.append(ev)
            t = self._new_temp(ty)
            self._emit(IRTupleInit(t, els, ty))
            self._register_temp_drop(t, ty)
            return t

        if isinstance(expr, ArrayExpr):
            els = []
            elem_ty = ty.element if isinstance(ty, ArrayType) else None
            for e in expr.elements:
                ev = self._lower_expr(e)
                self._mark_moved(e, ev)
                if elem_ty is not None:
                    ev, _ = self._maybe_emit_unsize(ev, self._expr_ty(e), elem_ty, register_temp=False)
                els.append(ev)
            t = self._new_temp(ty)
            self._emit(IRArrayInit(t, els, ty))
            self._register_temp_drop(t, ty)
            return t

        if isinstance(expr, RepeatArrayExpr):
            val = self._lower_expr(expr.value)
            cnt = expr.count.value if isinstance(expr.count, LiteralExpr) and isinstance(expr.count.value, int) else 0
            t = self._new_temp(ty)
            self._emit(IRArrayInit(t, [val] * cnt, ty))
            return t

        if isinstance(expr, FieldExpr):
            obj = self._lower_expr(expr.receiver)
            obj_ty = self._expr_ty(expr.receiver)
            t = self._new_temp(ty)
            self._emit(IRFieldGet(t, obj, obj_ty, expr.field_name, ty))
            return t

        if isinstance(expr, IndexExpr):
            obj = self._lower_expr(expr.receiver)
            obj_ty = self._expr_ty(expr.receiver)
            idx = self._lower_expr(expr.index)
            t = self._new_temp(ty)
            self._emit(IRIndexGet(t, obj, obj_ty, idx, ty))
            return t

        if isinstance(expr, StructInitExpr):
            s_name = expr.path[-1]
            f_list: List[Tuple[str, str]] = []
            for f in expr.fields:
                if f.value is not None:
                    v = self._lower_expr(f.value)
                    self._mark_moved(f.value, v)
                    if isinstance(ty, StructType) and f.name in ty.fields:
                        v, _ = self._maybe_emit_unsize(v, self._expr_ty(f.value), ty.fields[f.name], register_temp=False)
                else:
                    v = self._lookup_var(f.name)
                    if v in self._var_drop_flags:
                        self._emit(IRConst(self._var_drop_flags[v], False, BOOL))
                f_list.append((f.name, v))
            t = self._new_temp(ty)
            self._emit(IRStructInit(t, s_name, f_list, ty))
            self._register_temp_drop(t, ty)
            return t

        if isinstance(expr, CallExpr):
            return self._lower_call(expr, ty)

        if isinstance(expr, MethodCallExpr):
            return self._lower_method_call(expr, ty)

        if isinstance(expr, AsyncBlockExpr):
            return self._lower_async_block(expr, ty)

        if isinstance(expr, AwaitExpr):
            return self._lower_await(expr, ty)

        if isinstance(expr, ClosureExpr):
            return self._lower_closure(expr, ty)

        if isinstance(expr, TryExpr):
            return self._lower_try(expr, ty)

        if isinstance(expr, MacroCallExpr):
            return self._lower_macro(expr, ty)

        return self._zero_val(ty)

    def _lower_assign_target(self, target: Expr, val: str) -> None:
        if isinstance(target, IdentExpr):
            if not self._has_var(target.name) and target.name in self._closure_captures:
                cap_ty, mode = self._closure_captures[target.name]
                self._emit(IRClosureEnvSet("__env", target.name, val, cap_ty, mode))
                return
            vname = self._lookup_var(target.name)
            tty = self._expr_ty(target)
            if vname in self._var_drop_flags:
                self._emit(IRDrop(vname, self._var_drop_flags[vname], tty))
                self._emit(IRConst(self._var_drop_flags[vname], True, BOOL))
            self._emit(IRCopy(vname, val, tty))
        elif isinstance(target, DerefExpr):
            ptr = self._lower_expr(target.operand)
            self._emit(IRStore(ptr, val, self._expr_ty(target)))
        elif isinstance(target, FieldExpr):
            obj = self._lower_expr(target.receiver)
            self._emit(IRFieldSet(obj, self._expr_ty(target.receiver), target.field_name, val, self._expr_ty(target)))
        elif isinstance(target, IndexExpr):
            obj = self._lower_expr(target.receiver)
            idx = self._lower_expr(target.index)
            self._emit(IRIndexSet(obj, self._expr_ty(target.receiver), idx, val, self._expr_ty(target)))

    def _lower_short_circuit(self, expr: BinaryExpr) -> str:
        res = self._new_temp(BOOL)
        rhs_bb = self._new_block("sc_rhs")
        short_bb = self._new_block("sc_short")
        merge_bb = self._new_block("sc_merge")

        l = self._lower_expr(expr.left)
        if expr.op == "&&":
            self._emit(IRBranch(l, rhs_bb.label, short_bb.label))
        else:
            self._emit(IRBranch(l, short_bb.label, rhs_bb.label))

        self._cur_bb = short_bb
        self._emit(IRConst(res, expr.op == "||", BOOL))
        self._emit(IRJump(merge_bb.label))

        self._cur_bb = rhs_bb
        r = self._lower_expr(expr.right)
        self._emit(IRCopy(res, r, BOOL))
        self._emit(IRJump(merge_bb.label))

        self._cur_bb = merge_bb
        return res

    def _lower_if(self, expr: IfExpr, ty: RustType) -> str:
        res = self._new_temp(ty)
        cond = self._lower_expr(expr.condition)
        then_bb = self._new_block("if_then")
        else_bb = self._new_block("if_else")
        merge_bb = self._new_block("if_merge")

        self._emit(IRBranch(cond, then_bb.label, else_bb.label))

        self._cur_bb = then_bb
        tv = self._lower_block(expr.then_block, consume_tail=(ty != UNIT and ty != NEVER))
        if not self._cur_bb.is_terminated():
            if ty != UNIT and ty != NEVER:
                self._consume_temp(tv)
                tv, _ = self._maybe_emit_unsize(tv, self._expr_ty(expr.then_block), ty, register_temp=False)
                self._consume_temp(tv)
                self._emit(IRCopy(res, tv, ty))
            self._emit(IRJump(merge_bb.label))

        self._cur_bb = else_bb
        if expr.else_branch is not None:
            if isinstance(expr.else_branch, BlockExpr):
                ev = self._lower_block(expr.else_branch, consume_tail=(ty != UNIT and ty != NEVER))
            else:
                ev = self._lower_expr(expr.else_branch)
                if ty != UNIT and ty != NEVER:
                    self._mark_moved(expr.else_branch, ev)
            if not self._cur_bb.is_terminated():
                if ty != UNIT and ty != NEVER:
                    self._consume_temp(ev)
                    ev, _ = self._maybe_emit_unsize(ev, self._expr_ty(expr.else_branch), ty, register_temp=False)
                    self._consume_temp(ev)
                    self._emit(IRCopy(res, ev, ty))
                self._emit(IRJump(merge_bb.label))
        else:
            self._emit(IRJump(merge_bb.label))

        self._cur_bb = merge_bb
        if ty != UNIT and ty != NEVER:
            self._register_temp_drop(res, ty)
        return res

    def _lower_loop(self, expr: LoopExpr, ty: RustType) -> str:
        res = self._new_temp(ty) if ty != UNIT and ty != NEVER else None
        body_bb = self._new_block("loop_body")
        exit_bb = self._new_block("loop_exit")
        self._emit(IRJump(body_bb.label))

        self._loop_stack.append((body_bb.label, exit_bb.label, res))
        self._loop_drop_depths.append(len(self._drop_scopes))
        self._cur_bb = body_bb
        self._lower_block(expr.body, consume_tail=False)
        if not self._cur_bb.is_terminated():
            self._emit(IRJump(body_bb.label))
        self._loop_drop_depths.pop()
        self._loop_stack.pop()

        self._cur_bb = exit_bb
        if res is not None:
            self._register_temp_drop(res, ty)
        return res or self._zero_val(UNIT)

    def _lower_while(self, expr: WhileExpr) -> str:
        cond_bb = self._new_block("while_cond")
        body_bb = self._new_block("while_body")
        exit_bb = self._new_block("while_exit")
        self._emit(IRJump(cond_bb.label))

        self._cur_bb = cond_bb
        cond = self._lower_expr(expr.condition)
        self._emit(IRBranch(cond, body_bb.label, exit_bb.label))

        self._loop_stack.append((cond_bb.label, exit_bb.label, None))
        self._loop_drop_depths.append(len(self._drop_scopes))
        self._cur_bb = body_bb
        self._lower_block(expr.body, consume_tail=False)
        if not self._cur_bb.is_terminated():
            self._emit(IRJump(cond_bb.label))
        self._loop_drop_depths.pop()
        self._loop_stack.pop()

        self._cur_bb = exit_bb
        return self._zero_val(UNIT)

    def _lower_for(self, expr: ForExpr) -> str:
        # Range loop `for i in a..b` or `for i in a..=b`
        if isinstance(expr.iterable, RangeExpr):
            idx_ty = self._expr_ty(expr.iterable).element if isinstance(self._expr_ty(expr.iterable), RangeType) else I32
            start_v = self._lower_expr(expr.iterable.start) if expr.iterable.start else self._zero_val(idx_ty)
            end_v = self._lower_expr(expr.iterable.end) if expr.iterable.end else self._zero_val(idx_ty)
            loop_var = self._new_temp(idx_ty)
            self._emit(IRCopy(loop_var, start_v, idx_ty))

            cond_bb = self._new_block("for_cond")
            body_bb = self._new_block("for_body")
            step_bb = self._new_block("for_step")
            exit_bb = self._new_block("for_exit")
            self._emit(IRJump(cond_bb.label))

            self._cur_bb = cond_bb
            cmp_op = "<=" if expr.iterable.inclusive else "<"
            cond = self._new_temp(BOOL)
            self._emit(IRBinOp(cond, cmp_op, loop_var, end_v, BOOL))
            self._emit(IRBranch(cond, body_bb.label, exit_bb.label))

            self._loop_stack.append((step_bb.label, exit_bb.label, None))
            self._loop_drop_depths.append(len(self._drop_scopes))
            self._cur_bb = body_bb
            self._push_vars()
            self._push_drop_scope()
            self._bind_pattern_ir(expr.pattern, loop_var, idx_ty)
            self._lower_block(expr.body, consume_tail=False)
            self._pop_drop_scope()
            self._pop_vars()
            if not self._cur_bb.is_terminated():
                self._emit(IRJump(step_bb.label))
            self._loop_drop_depths.pop()
            self._loop_stack.pop()

            self._cur_bb = step_bb
            one = self._new_temp(idx_ty)
            self._emit(IRConst(one, 1, idx_ty))
            nxt = self._new_temp(idx_ty)
            self._emit(IRBinOp(nxt, "+", loop_var, one, idx_ty))
            self._emit(IRCopy(loop_var, nxt, idx_ty))
            self._emit(IRJump(cond_bb.label))

            self._cur_bb = exit_bb
            return self._zero_val(UNIT)

        # Collection loop `for x in vec_or_array`
        col = self._lower_expr(expr.iterable)
        col_ty = self._expr_ty(expr.iterable)
        base_col_ty = col_ty.inner if isinstance(col_ty, RefType) else col_ty
        el_ty = base_col_ty.element if isinstance(base_col_ty, (ArrayType, VecType)) else I32
        idx_var = self._new_temp(USIZE)
        self._emit(IRConst(idx_var, 0, USIZE))
        len_var = self._new_temp(USIZE)
        if isinstance(base_col_ty, ArrayType):
            self._emit(IRConst(len_var, base_col_ty.length, USIZE))
        else:
            self._emit(IRMethodCall(len_var, col, base_col_ty, "len", [], [], USIZE))

        cond_bb = self._new_block("for_cond")
        body_bb = self._new_block("for_body")
        step_bb = self._new_block("for_step")
        exit_bb = self._new_block("for_exit")
        self._emit(IRJump(cond_bb.label))

        self._cur_bb = cond_bb
        cond = self._new_temp(BOOL)
        self._emit(IRBinOp(cond, "<", idx_var, len_var, BOOL))
        self._emit(IRBranch(cond, body_bb.label, exit_bb.label))

        self._loop_stack.append((step_bb.label, exit_bb.label, None))
        self._loop_drop_depths.append(len(self._drop_scopes))
        self._cur_bb = body_bb
        self._push_vars()
        self._push_drop_scope()
        item_val = self._new_temp(el_ty)
        self._emit(IRIndexGet(item_val, col, base_col_ty, idx_var, el_ty))
        self._bind_pattern_ir(expr.pattern, item_val, el_ty, initialized=not isinstance(col_ty, RefType))
        self._lower_block(expr.body, consume_tail=False)
        self._pop_drop_scope()
        self._pop_vars()
        if not self._cur_bb.is_terminated():
            self._emit(IRJump(step_bb.label))
        self._loop_drop_depths.pop()
        self._loop_stack.pop()

        self._cur_bb = step_bb
        one = self._new_temp(USIZE)
        self._emit(IRConst(one, 1, USIZE))
        nxt = self._new_temp(USIZE)
        self._emit(IRBinOp(nxt, "+", idx_var, one, USIZE))
        self._emit(IRCopy(idx_var, nxt, USIZE))
        self._emit(IRJump(cond_bb.label))

        self._cur_bb = exit_bb
        return self._zero_val(UNIT)

    def _lower_match(self, expr: MatchExpr, ty: RustType) -> str:
        scrut = self._lower_expr(expr.scrutinee)
        scrut_ty = self._expr_ty(expr.scrutinee)
        if not isinstance(scrut_ty, RefType):
            self._mark_moved(expr.scrutinee, scrut)
        while isinstance(scrut_ty, RefType):
            d_scrut = self._new_temp(scrut_ty.inner)
            self._emit(IRLoad(d_scrut, scrut, scrut_ty.inner))
            scrut = d_scrut
            scrut_ty = scrut_ty.inner
        res = self._new_temp(ty)
        merge_bb = self._new_block("match_merge")

        for arm in expr.arms:
            arm_bb = self._new_block("match_arm")
            next_bb = self._new_block("match_next")
            cond = self._lower_pattern_cond(arm.pattern, scrut, scrut_ty)
            if cond is None:
                self._emit(IRJump(arm_bb.label))
            else:
                self._emit(IRBranch(cond, arm_bb.label, next_bb.label))

            self._cur_bb = arm_bb
            self._push_vars()
            self._push_drop_scope()
            is_ref_scrut = isinstance(self._expr_ty(expr.scrutinee), RefType)
            self._bind_pattern_ir_match(arm.pattern, scrut, scrut_ty, initialized=not is_ref_scrut)
            if arm.guard is not None:
                g = self._lower_expr(arm.guard)
                body_bb = self._new_block("match_guard_ok")
                guard_fail_bb = self._new_block("match_guard_fail")
                self._emit(IRBranch(g, body_bb.label, guard_fail_bb.label))
                self._cur_bb = guard_fail_bb
                self._emit_drops_to_depth(len(self._drop_scopes) - 1)
                self._emit(IRJump(next_bb.label))
                self._cur_bb = body_bb
            bv = self._lower_expr(arm.body)
            if not self._cur_bb.is_terminated():
                if ty != UNIT and ty != NEVER:
                    self._mark_moved(arm.body, bv)
                    self._emit(IRCopy(res, bv, ty))
                self._pop_drop_scope()
                self._emit(IRJump(merge_bb.label))
            else:
                self._drop_scopes.pop()
            self._pop_vars()

            self._cur_bb = next_bb

        if not self._cur_bb.is_terminated():
            self._emit(IRJump(merge_bb.label))
        self._cur_bb = merge_bb
        if ty != UNIT and ty != NEVER:
            self._register_temp_drop(res, ty)
        return res

    def _lower_pattern_cond(self, pat: Pattern, scrut: str, scrut_ty: RustType) -> Optional[str]:
        if isinstance(pat, (WildcardPattern, IdentPattern)):
            return None
        if isinstance(pat, LiteralPattern):
            c = self._new_temp(scrut_ty)
            self._emit(IRConst(c, pat.value, scrut_ty))
            cond = self._new_temp(BOOL)
            self._emit(IRBinOp(cond, "==", scrut, c, BOOL))
            return cond
        if isinstance(pat, RangePattern):
            lo = self._new_temp(scrut_ty)
            hi = self._new_temp(scrut_ty)
            self._emit(IRConst(lo, pat.start.value if pat.start else 0, scrut_ty))
            self._emit(IRConst(hi, pat.end.value if pat.end else 0, scrut_ty))
            c1 = self._new_temp(BOOL)
            c2 = self._new_temp(BOOL)
            self._emit(IRBinOp(c1, ">=", scrut, lo, BOOL))
            self._emit(IRBinOp(c2, "<=" if pat.inclusive else "<", scrut, hi, BOOL))
            cond = self._new_temp(BOOL)
            self._emit(IRBinOp(cond, "&&", c1, c2, BOOL))
            return cond
        if isinstance(pat, EnumPattern):
            v_name = pat.path[-1]
            tag_val = self._get_enum_tag(scrut_ty, v_name)
            actual_tag = self._new_temp(I32)
            self._emit(IREnumTag(actual_tag, scrut, scrut_ty))
            expected_tag = self._new_temp(I32)
            self._emit(IRConst(expected_tag, tag_val, I32))
            cond = self._new_temp(BOOL)
            self._emit(IRBinOp(cond, "==", actual_tag, expected_tag, BOOL))
            return cond
        return None

    def _bind_pattern_ir_match(self, pat: Pattern, scrut: str, scrut_ty: RustType, initialized: bool = True) -> None:
        if isinstance(pat, (IdentPattern, WildcardPattern)):
            self._bind_pattern_ir(pat, scrut, scrut_ty, initialized=initialized)
        elif isinstance(pat, EnumPattern):
            v_name = pat.path[-1]
            payload_tys = self._get_enum_payload_tys(scrut_ty, v_name)
            for idx, (sub_p, sub_t) in enumerate(zip(pat.args, payload_tys)):
                tmp = self._new_temp(sub_t)
                self._emit(IREnumPayload(tmp, scrut, scrut_ty, v_name, idx, sub_t))
                self._bind_pattern_ir_match(sub_p, tmp, sub_t, initialized=initialized)
        elif isinstance(pat, TuplePattern) and isinstance(scrut_ty, TupleType):
            for idx, (sub_p, sub_t) in enumerate(zip(pat.elements, scrut_ty.elements)):
                tmp = self._new_temp(sub_t)
                self._emit(IRFieldGet(tmp, scrut, scrut_ty, str(idx), sub_t))
                self._bind_pattern_ir_match(sub_p, tmp, sub_t, initialized=initialized)

    def _get_enum_tag(self, ty: RustType, variant: str) -> int:
        if isinstance(ty, OptionType):
            return 0 if variant == "None" else 1
        if isinstance(ty, PollType):
            return 0 if variant == "Ready" else 1
        if isinstance(ty, ResultType):
            return 0 if variant == "Ok" else 1
        if isinstance(ty, EnumType):
            keys = list(ty.variants.keys()) + list(ty.struct_variants.keys())
            return keys.index(variant) if variant in keys else 0
        return 0

    def _get_enum_payload_tys(self, ty: RustType, variant: str) -> List[RustType]:
        if isinstance(ty, OptionType):
            return [ty.element] if variant == "Some" else []
        if isinstance(ty, PollType):
            return [ty.element] if variant == "Ready" else []
        if isinstance(ty, ResultType):
            return [ty.ok_type] if variant == "Ok" else [ty.err_type]
        if isinstance(ty, EnumType):
            return ty.variants.get(variant, [])
        return []

    def _lower_call(self, expr: CallExpr, ty: RustType) -> str:
        args = []
        for a in expr.args:
            av = self._lower_expr(a)
            self._mark_moved(a, av)
            args.append(av)
        if isinstance(expr.callee, IdentExpr):
            name = expr.callee.name
            if name == "block_on":
                return self._lower_block_on(expr, ty, args)
            if name == "yield_now":
                t = self._new_temp(ty)
                self._emit(IRFutureYieldNow(t))
                self._register_temp_drop(t, ty)
                return t
            if name == "ready":
                t = self._new_temp(ty)
                aty = self._expr_ty(expr.args[0]) if expr.args else UNIT
                aval = args[0] if args else self._zero_val(UNIT)
                self._emit(IRFutureReady(t, aval, aty))
                self._register_temp_drop(t, ty)
                return t
            if name == "drop" and args:
                aty = self._expr_ty(expr.args[0])
                self._emit(IRDrop(args[0], None, aty))
                return self._zero_val(UNIT)
            if name == "AssertUnwindSafe" and args:
                inner_ty = self._expr_ty(expr.args[0])
                t = self._new_temp(inner_ty)
                self._emit(IRCopy(t, args[0], inner_ty))
                self._register_temp_drop(t, inner_ty)
                return t
            if name == "catch_unwind" and args:
                arg0_val = args[0]
                arg0_ty = self._expr_ty(expr.args[0])
                if isinstance(arg0_ty, StructType) and arg0_ty.name == "AssertUnwindSafe" and arg0_ty.tuple_fields:
                    arg0_ty = self.tc.finalize_type(arg0_ty.tuple_fields[0])
                if isinstance(arg0_ty, FnType):
                    cl_ty = ClosureType(arg0_ty.params, arg0_ty.ret_type)
                    cl_val = self._new_temp(cl_ty)
                    self._emit(IRFnToClosure(cl_val, arg0_val, cl_ty))
                    arg0_val = cl_val
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__catch_unwind_closure", [arg0_val], ty))
                self._register_temp_drop(t, ty)
                return t
            if name == "Some":
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, "Option", "Some", 1, args, ty))
                self._register_temp_drop(t, ty)
                return t
            if name == "Ok":
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, "Result", "Ok", 0, args, ty))
                self._register_temp_drop(t, ty)
                return t
            if name == "Err":
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, "Result", "Err", 1, args, ty))
                self._register_temp_drop(t, ty)
                return t
            if name in self.module.structs and self.module.structs[name].is_tuple_struct:
                t = self._new_temp(ty)
                self._emit(IRStructInit(t, name, [(f"_{i}", a) for i, a in enumerate(args)], ty))
                self._register_temp_drop(t, ty)
                return t
            callee_ty = self._expr_ty(expr.callee)
            if callee_ty == UNIT:
                if self._has_var(name) and self._cur_fn is not None:
                    callee_ty = self._cur_fn.locals.get(self._lookup_var(name), callee_ty)
                elif name in self._closure_captures:
                    callee_ty = self._closure_captures[name][0]
            if isinstance(callee_ty, (BoxType, RefType)) and isinstance(self.tc.finalize_type(callee_ty.element if isinstance(callee_ty, BoxType) else callee_ty.inner), ClosureType):
                callee_var = self._lower_expr(expr.callee)
                while isinstance(callee_ty, (BoxType, RefType)) and isinstance(self.tc.finalize_type(callee_ty.element if isinstance(callee_ty, BoxType) else callee_ty.inner), ClosureType):
                    inner_cl = self.tc.finalize_type(callee_ty.element if isinstance(callee_ty, BoxType) else callee_ty.inner)
                    tmp_cl = self._new_temp(inner_cl)
                    self._emit(IRLoad(tmp_cl, callee_var, inner_cl))
                    callee_var = tmp_cl
                    callee_ty = inner_cl
                arg_tys = [self._expr_ty(a) for a in expr.args]
                t = self._new_temp(ty) if ty != UNIT else None
                self._emit(IRClosureCall(t, callee_var, args, arg_tys, ty))
                if t is not None:
                    self._register_temp_drop(t, ty)
                return t or self._zero_val(UNIT)
            if isinstance(callee_ty, ClosureType) or (
                isinstance(callee_ty, TypeParamType) and callee_ty.name in self._cur_fn_trait_bounds
            ):
                callee_var = self._lower_expr(expr.callee)
                arg_tys = [self._expr_ty(a) for a in expr.args]
                t = self._new_temp(ty) if ty != UNIT else None
                self._emit(IRClosureCall(t, callee_var, args, arg_tys, ty))
                if isinstance(callee_ty, ClosureType) and callee_ty.fn_kind == "FnOnce":
                    flag_name = self._var_drop_flags.get(getattr(callee_var, "name", ""))
                    self._emit(IRDrop(callee_var, flag_name, callee_ty))
                    self._mark_moved(expr.callee, callee_var)
                if t is not None:
                    self._register_temp_drop(t, ty)
                return t or self._zero_val(UNIT)
            if name in self.tc.fn_sigs:
                sig = self.tc.fn_sigs[name]
                wrapped_args = []
                for idx_a, (av, a_expr) in enumerate(zip(args, expr.args)):
                    aty = self._expr_ty(a_expr)
                    pty = sig.params[idx_a][1] if idx_a < len(sig.params) else None
                    if isinstance(aty, FnType) and pty is not None and (
                        isinstance(pty, ClosureType)
                        or (isinstance(pty, TypeParamType) and pty.name in sig.fn_trait_bounds)
                    ):
                        cl_ty = ClosureType(aty.params, aty.ret_type)
                        cl_val = self._new_temp(cl_ty)
                        self._emit(IRFnToClosure(cl_val, av, cl_ty))
                        wrapped_args.append(cl_val)
                    elif pty is not None:
                        av, _ = self._maybe_emit_unsize(av, aty, pty, register_temp=True)
                        wrapped_args.append(av)
                    else:
                        wrapped_args.append(av)
                args = wrapped_args
            sym = self.tc.resolver.resolutions.get(id(expr.callee))
            call_target = name
            if sym is not None and sym.kind == "fn" and len(sym.module_path) > 1:
                call_target = "__".join(sym.module_path[1:] + (sym.name,))
            t = self._new_temp(ty) if ty != UNIT else None
            self._emit(IRCall(t, call_target, args, ty))
            if t is not None:
                self._register_temp_drop(t, ty)
            return t or self._zero_val(UNIT)

        if isinstance(expr.callee, PathExpr):
            segs = [s.name for s in expr.callee.segments]
            if segs == ["String", "from"] or segs == ["String", "new"]:
                t = self._new_temp(STRING)
                self._emit(IRCall(t, "__str_to_string" if segs[1] == "from" else "__string_new", args, STRING))
                self._register_temp_drop(t, STRING)
                return t
            if segs == ["Vec", "new"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__vec_new", [], ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Box", "new"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__box_new", args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Rc", "new"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__rc_new", args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Rc", "clone"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__rc_clone", args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Rc", "strong_count"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__rc_strong_count", args, ty))
                return t
            if segs == ["Arc", "new"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__arc_new", args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Arc", "clone"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__arc_clone", args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Rc", "downgrade"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__rc_downgrade", args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Rc", "weak_count"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__rc_weak_count", args, ty))
                return t
            if segs == ["Arc", "strong_count"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__arc_strong_count", args, ty))
                return t
            if segs == ["Arc", "downgrade"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__arc_downgrade", args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Arc", "weak_count"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__arc_weak_count", args, ty))
                return t
            if segs == ["Weak", "new"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__weak_new", [], ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["Weak", "clone"]:
                t = self._new_temp(ty)
                fn_w = "__arc_weak_clone" if isinstance(ty, WeakType) and ty.is_sync else "__rc_weak_clone"
                self._emit(IRCall(t, fn_w, args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs in (["Weak", "strong_count"], ["Weak", "weak_count"]):
                t = self._new_temp(ty)
                fn_c = f"__{'arc' if args and isinstance(self._expr_ty(expr.args[0]), WeakType) and self._expr_ty(expr.args[0]).is_sync else 'rc'}_{segs[1]}"
                self._emit(IRCall(t, fn_c, args, ty))
                return t
            if segs in (["std", "panic", "AssertUnwindSafe"], ["panic", "AssertUnwindSafe"]) and args:
                inner_ty = self._expr_ty(expr.args[0])
                t = self._new_temp(inner_ty)
                self._emit(IRCopy(t, args[0], inner_ty))
                self._register_temp_drop(t, inner_ty)
                return t
            if segs in (["std", "panic", "catch_unwind"], ["panic", "catch_unwind"]):
                arg0_val = args[0] if args else self._zero_val(UNIT)
                arg0_ty = self._expr_ty(expr.args[0]) if expr.args else UNIT
                if isinstance(arg0_ty, StructType) and arg0_ty.name == "AssertUnwindSafe" and arg0_ty.tuple_fields:
                    arg0_ty = self.tc.finalize_type(arg0_ty.tuple_fields[0])
                if isinstance(arg0_ty, FnType):
                    cl_ty = ClosureType(arg0_ty.params, arg0_ty.ret_type)
                    cl_val = self._new_temp(cl_ty)
                    self._emit(IRFnToClosure(cl_val, arg0_val, cl_ty))
                    arg0_val = cl_val
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__catch_unwind_closure", [arg0_val], ty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["HashMap", "new"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__hashmap_new", [], ty))
                self._register_temp_drop(t, ty)
                return t
            if len(segs) >= 2 and segs[-2] == "Poll" and segs[-1] == "Ready":
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, "Poll", "Ready", 0, args, ty))
                self._register_temp_drop(t, ty)
                return t
            if segs in (["Pin", "new"], ["std", "pin", "Pin", "new"]):
                return args[0] if args else self._zero_val(UNIT)
            if segs in (["block_on"], ["std", "task", "block_on"], ["executor", "block_on"]):
                return self._lower_block_on(expr, ty, args)
            if segs in (["yield_now"], ["std", "task", "yield_now"]):
                t = self._new_temp(ty)
                self._emit(IRFutureYieldNow(t))
                self._register_temp_drop(t, ty)
                return t
            if segs in (["ready"], ["std", "future", "ready"]):
                t = self._new_temp(ty)
                aty = self._expr_ty(expr.args[0]) if expr.args else UNIT
                aval = args[0] if args else self._zero_val(UNIT)
                self._emit(IRFutureReady(t, aval, aty))
                self._register_temp_drop(t, ty)
                return t
            if segs == ["HashSet", "new"]:
                t = self._new_temp(ty)
                self._emit(IRCall(t, "__hashset_new", [], ty))
                self._register_temp_drop(t, ty)
                return t
            if len(segs) == 2 and segs[0] in self.module.enums:
                tag = self._get_enum_tag(self.module.enums[segs[0]], segs[1])
                t = self._new_temp(ty)
                self._emit(IREnumInit(t, segs[0], segs[1], tag, args, ty))
                self._register_temp_drop(t, ty)
                return t
            sym = self.tc.resolver.resolutions.get(id(expr.callee))
            if sym is not None and sym.kind == "fn":
                fn_name = "__".join(sym.module_path[1:] + (sym.name,))
            else:
                fn_name = "__".join(segs)
            t = self._new_temp(ty) if ty != UNIT else None
            self._emit(IRCall(t, fn_name, args, ty))
            if t is not None:
                self._register_temp_drop(t, ty)
            return t or self._zero_val(UNIT)

        callee_var = self._lower_expr(expr.callee)
        callee_ty = self._expr_ty(expr.callee)
        t = self._new_temp(ty) if ty != UNIT else None
        if isinstance(callee_ty, ClosureType) or (
            isinstance(callee_ty, TypeParamType) and callee_ty.name in self._cur_fn_trait_bounds
        ):
            arg_tys = [self._expr_ty(a) for a in expr.args]
            self._emit(IRClosureCall(t, callee_var, args, arg_tys, ty))
            if isinstance(callee_ty, ClosureType) and callee_ty.fn_kind == "FnOnce":
                self._mark_moved(expr.callee, callee_var)
        else:
            self._emit(IRCall(t, callee_var, args, ty))
        if t is not None:
            self._register_temp_drop(t, ty)
        return t or self._zero_val(UNIT)

    def _lower_method_call(self, expr: MethodCallExpr, ty: RustType) -> str:
        rec_ty = self._expr_ty(expr.receiver)
        if (
            isinstance(expr.receiver, IdentExpr)
            and not self._has_var(expr.receiver.name)
            and expr.receiver.name in self._closure_captures
            and expr.method in ("push", "pop", "clear", "insert", "remove", "truncate", "append", "push_str", "sort")
        ):
            cap_ty, mode = self._closure_captures[expr.receiver.name]
            ptr_ty = RefType(True, cap_ty)
            rec = self._new_temp(ptr_ty)
            self._emit(IRClosureEnvGetPtr(rec, "__env", expr.receiver.name, ptr_ty, mode))
            rec_ty = ptr_ty
        else:
            rec = self._lower_expr(expr.receiver)
        args = []
        for a in expr.args:
            av = self._lower_expr(a)
            self._mark_moved(a, av)
            aty = self._expr_ty(a)
            if expr.method in ("map", "filter", "fold", "any", "all") and isinstance(aty, FnType):
                cl_ty = ClosureType(aty.params, aty.ret_type)
                cl_val = self._new_temp(cl_ty)
                self._emit(IRFnToClosure(cl_val, av, cl_ty))
                av = cl_val
            args.append(av)
        arg_tys = [self._expr_ty(a) for a in expr.args]

        base_ty = rec_ty
        while isinstance(base_ty, RefType):
            base_ty = base_ty.inner
        if expr.method == "push" and isinstance(base_ty, VecType) and args:
            args[0], arg_tys[0] = self._maybe_emit_unsize(args[0], arg_tys[0], base_ty.element, register_temp=False)
        is_smart_ptr_dyn = (
            isinstance(base_ty, (BoxType, RcType, ArcType))
            and isinstance(self.tc.finalize_type(base_ty.element), DynTraitType)
        )
        if expr.method not in ("clone", "downgrade", "strong_count", "weak_count", "upgrade"):
            if is_smart_ptr_dyn:
                if isinstance(rec_ty, RefType):
                    d_tmp = self._new_temp(base_ty)
                    self._emit(IRLoad(d_tmp, rec, base_ty))
                    rec = d_tmp
                    rec_ty = base_ty
                dyn_ty = self.tc.finalize_type(base_ty.element)
                assert isinstance(dyn_ty, DynTraitType)
                t = self._new_temp(ty) if ty != UNIT else None
                self._emit(IRDynCall(t, rec, rec_ty, dyn_ty, expr.method, args, arg_tys, ty))
                if t is not None:
                    self._register_temp_drop(t, ty)
                return t or self._zero_val(UNIT)
            if isinstance(base_ty, DynTraitType):
                t = self._new_temp(ty) if ty != UNIT else None
                self._emit(IRDynCall(t, rec, rec_ty, base_ty, expr.method, args, arg_tys, ty))
                if t is not None:
                    self._register_temp_drop(t, ty)
                return t or self._zero_val(UNIT)
            while isinstance(base_ty, (BoxType, RcType, ArcType)):
                d_tmp = self._new_temp(base_ty.element)
                self._emit(IRLoad(d_tmp, rec, base_ty.element))
                rec = d_tmp
                base_ty = base_ty.element
        tkey = self.tc._type_key(base_ty)
        if tkey in self.tc.methods and expr.method in self.tc.methods[tkey]:
            fn_name = f"{tkey}__{expr.method}"
            sig = self.tc.methods[tkey][expr.method]
            if sig.has_self and sig.self_ref and (not isinstance(rec_ty, RefType) or isinstance(rec_ty.inner, (BoxType, RcType, ArcType))):
                ptr = self._new_temp(RefType(sig.self_mut, base_ty))
                if isinstance(rec_ty, (BoxType, RcType, ArcType)) or (isinstance(rec_ty, RefType) and isinstance(rec_ty.inner, (BoxType, RcType, ArcType))):
                    self._emit(IRAddrOf(ptr, rec, sig.self_mut, RefType(sig.self_mut, base_ty)))
                    rec = ptr
                elif isinstance(expr.receiver, IdentExpr):
                    self._emit(IRAddrOf(ptr, self._lookup_var(expr.receiver.name), sig.self_mut, RefType(sig.self_mut, base_ty)))
                    rec = ptr
            if sig.has_self and not sig.self_ref:
                self._mark_moved(expr.receiver, rec)
            new_args = []
            for idx_a, (av, aty) in enumerate(zip(args, arg_tys)):
                if idx_a < len(sig.params):
                    av, _ = self._maybe_emit_unsize(av, aty, sig.params[idx_a][1], register_temp=True)
                new_args.append(av)
            args = new_args
            t = self._new_temp(ty) if ty != UNIT else None
            self._emit(IRCall(t, fn_name, [rec] + args, ty))
            if t is not None:
                self._register_temp_drop(t, ty)
            return t or self._zero_val(UNIT)

        t = self._new_temp(ty) if ty != UNIT else None
        self._emit(IRMethodCall(t, rec, base_ty, expr.method, args, arg_tys, ty))
        if t is not None:
            self._register_temp_drop(t, ty)
        return t or self._zero_val(UNIT)

    def _lower_closure(self, expr: ClosureExpr, ty: RustType) -> str:
        c_name = f"__closure_{self._closure_id}"
        self._closure_id += 1
        c_ty = self.tc.closure_info.get(id(expr))
        if not isinstance(c_ty, ClosureType):
            c_ty = ty if isinstance(ty, ClosureType) else ClosureType((), UNIT)
        params = [
            (p.pattern.name if isinstance(p.pattern, IdentPattern) else f"_p{i}", self.tc.finalize_type(pt))
            for i, (p, pt) in enumerate(zip(expr.params, c_ty.params))
        ]

        ir_captures: List[Tuple[str, str, RustType, str]] = []
        for cap_name, raw_cap_ty, mode in c_ty.captures:
            cap_ty = self.tc.finalize_type(raw_cap_ty)
            if mode in ("ref", "mut_ref"):
                ptr_ty = RefType(mode == "mut_ref", cap_ty)
                ptr_tmp = self._new_temp(ptr_ty)
                if not self._has_var(cap_name) and cap_name in self._closure_captures:
                    _, outer_mode = self._closure_captures[cap_name]
                    self._emit(IRClosureEnvGetPtr(ptr_tmp, "__env", cap_name, ptr_ty, outer_mode))
                else:
                    outer_var = self._lookup_var(cap_name)
                    self._emit(IRAddrOf(ptr_tmp, outer_var, mode == "mut_ref", ptr_ty))
                ir_captures.append((cap_name, ptr_tmp, cap_ty, mode))
            else:
                if not self._has_var(cap_name) and cap_name in self._closure_captures:
                    _, outer_mode = self._closure_captures[cap_name]
                    val_tmp = self._new_temp(cap_ty)
                    self._emit(IRClosureEnvGet(val_tmp, "__env", cap_name, cap_ty, outer_mode))
                    if outer_mode == "move" and not cap_ty.is_copy():
                        self._emit(IRClosureEnvConsumed("__env", cap_name))
                else:
                    val_tmp = self._lookup_var(cap_name)
                    if val_tmp in self._var_drop_flags and not cap_ty.is_copy():
                        self._emit(IRConst(self._var_drop_flags[val_tmp], False, BOOL))
                ir_captures.append((cap_name, val_tmp, cap_ty, "move"))

        ret_ty = self.tc.finalize_type(c_ty.ret_type)
        ir_fn = IRFunction(
            name=c_name,
            params=params,
            ret_type=ret_ty,
            is_closure=True,
            closure_captures=tuple((cn, self.tc.finalize_type(ct), cm) for cn, ct, cm in c_ty.captures),
        )
        prev_fn, prev_bb, prev_vars, prev_tid, prev_bid = (
            self._cur_fn, self._cur_bb, self._var_map, self._temp_id, self._block_id
        )
        prev_drops, prev_flags, prev_ldepths, prev_tdrops = (
            self._drop_scopes, self._var_drop_flags, self._loop_drop_depths, self._temp_drops
        )
        prev_caps, prev_bounds, prev_lstack = (
            self._closure_captures, self._cur_fn_trait_bounds, self._loop_stack
        )

        self._cur_fn = ir_fn
        self._temp_id = 0
        self._block_id = 0
        self._var_map = [{}]
        self._drop_scopes = []
        self._var_drop_flags = {}
        self._loop_drop_depths = []
        self._temp_drops = []
        self._loop_stack = []
        self._closure_captures = {
            cn: (self.tc.finalize_type(ct), cm) for cn, ct, cm in c_ty.captures
        }
        self._cur_fn_trait_bounds = {}

        entry = self._new_block("entry")
        self._cur_bb = entry
        self._push_drop_scope()
        for pname, pty in params:
            self._bind_var(pname, pname, pty)
            self._register_drop_var(pname, pty, initialized=True)

        res = self._lower_expr(expr.body)
        if not isinstance(expr.body, BlockExpr):
            self._mark_moved(expr.body, res)
        self._pop_drop_scope()
        if not self._cur_bb.is_terminated():
            self._emit(IRReturn(res if ret_ty != UNIT else None, ret_ty))
        self.module.functions.append(ir_fn)

        self._cur_fn, self._cur_bb, self._var_map, self._temp_id, self._block_id = (
            prev_fn, prev_bb, prev_vars, prev_tid, prev_bid
        )
        self._drop_scopes, self._var_drop_flags, self._loop_drop_depths, self._temp_drops = (
            prev_drops, prev_flags, prev_ldepths, prev_tdrops
        )
        self._closure_captures, self._cur_fn_trait_bounds, self._loop_stack = (
            prev_caps, prev_bounds, prev_lstack
        )

        t = self._new_temp(c_ty)
        self._emit(IRClosureInit(t, c_name, ir_captures, c_ty))
        self._register_temp_drop(t, c_ty)
        return t

    def _lower_try(self, expr: TryExpr, ty: RustType) -> str:
        val = self._lower_expr(expr.expr)
        val_ty = self._expr_ty(expr.expr)
        tag = self._new_temp(I32)
        self._emit(IREnumTag(tag, val, val_ty))
        ok_bb = self._new_block("try_ok")
        err_bb = self._new_block("try_err")
        merge_bb = self._new_block("try_merge")

        if isinstance(val_ty, OptionType):
            one = self._new_temp(I32)
            self._emit(IRConst(one, 1, I32))
            cond = self._new_temp(BOOL)
            self._emit(IRBinOp(cond, "==", tag, one, BOOL))
            self._emit(IRBranch(cond, ok_bb.label, err_bb.label))
        else:
            zero = self._new_temp(I32)
            self._emit(IRConst(zero, 0, I32))
            cond = self._new_temp(BOOL)
            self._emit(IRBinOp(cond, "==", tag, zero, BOOL))
            self._emit(IRBranch(cond, ok_bb.label, err_bb.label))

        self._cur_bb = err_bb
        self._mark_moved(expr.expr, val)
        self._emit_drops_for_return()
        self._emit(IRReturn(val, val_ty))

        self._cur_bb = ok_bb
        res = self._new_temp(ty)
        v_name = "Some" if isinstance(val_ty, OptionType) else "Ok"
        self._emit(IREnumPayload(res, val, val_ty, v_name, 0, ty))
        self._emit(IRJump(merge_bb.label))

        self._cur_bb = merge_bb
        return res

    def _lower_macro(self, expr: MacroCallExpr, ty: RustType) -> str:
        if expr.name in ("println", "print", "eprintln"):
            fmt: Optional[str] = None
            arg_exprs = expr.args
            if arg_exprs and isinstance(arg_exprs[0], LiteralExpr) and arg_exprs[0].kind == "str":
                fmt = str(arg_exprs[0].value)
                arg_exprs = arg_exprs[1:]
            lowered = [(self._lower_expr(a), self._expr_ty(a)) for a in arg_exprs]
            self._emit(IRPrint(fmt, lowered, newline=(expr.name != "print")))
            return self._zero_val(UNIT)
        if expr.name == "format":
            fmt = None
            arg_exprs = expr.args
            if arg_exprs and isinstance(arg_exprs[0], LiteralExpr) and arg_exprs[0].kind == "str":
                fmt = str(arg_exprs[0].value)
                arg_exprs = arg_exprs[1:]
            lowered = [(self._lower_expr(a), self._expr_ty(a)) for a in arg_exprs]
            t = self._new_temp(STRING)
            self._emit(IRFormat(t, fmt, lowered))
            self._register_temp_drop(t, STRING)
            return t
        if expr.name == "vec":
            t = self._new_temp(ty)
            self._emit(IRCall(t, "__vec_new", [], ty))
            elem_ty = ty.element if isinstance(ty, VecType) else None
            for a in expr.args:
                av = self._lower_expr(a)
                aty = self._expr_ty(a)
                self._mark_moved(a, av)
                if elem_ty is not None:
                    av, aty = self._maybe_emit_unsize(av, aty, elem_ty, register_temp=False)
                self._emit(IRMethodCall(None, t, ty, "push", [av], [aty], UNIT))
            self._register_temp_drop(t, ty)
            return t
        if expr.name == "assert" and expr.args:
            cond = self._lower_expr(expr.args[0])
            self._emit(IRAssert(cond, "assertion failed"))
            return self._zero_val(UNIT)
        if expr.name == "assert_eq" and len(expr.args) >= 2:
            l = self._lower_expr(expr.args[0])
            r = self._lower_expr(expr.args[1])
            cond = self._new_temp(BOOL)
            self._emit(IRBinOp(cond, "==", l, r, BOOL))
            self._emit(IRAssert(cond, "assertion `left == right` failed"))
            return self._zero_val(UNIT)
        if expr.name == "assert_ne" and len(expr.args) >= 2:
            l = self._lower_expr(expr.args[0])
            r = self._lower_expr(expr.args[1])
            cond = self._new_temp(BOOL)
            self._emit(IRBinOp(cond, "!=", l, r, BOOL))
            self._emit(IRAssert(cond, "assertion `left != right` failed"))
            return self._zero_val(UNIT)
        if expr.name == "panic":
            msg = str(expr.args[0].value) if expr.args and isinstance(expr.args[0], LiteralExpr) else "explicit panic"
            self._emit(IRPanic(msg))
            return self._zero_val(NEVER)
        return self._zero_val(ty)

    def _lower_block_on(self, expr: CallExpr, ty: RustType, args: List[str]) -> str:
        if not args:
            return self._zero_val(ty)
        fut_val = args[0]
        fut_ty = self._expr_ty(expr.args[0])
        if isinstance(fut_ty, StructType) and self.tc._type_implements_trait(fut_ty, "Future"):
            packed = self._new_temp(FutureType(ty))
            poll_m = f"{fut_ty.name}__poll"
            self._emit(IRFuturePack(packed, fut_val, fut_ty, poll_m, ty))
            fut_val = packed
        t = self._new_temp(ty) if ty != UNIT else None
        self._emit(IRFutureBlockOn(t, fut_val, ty))
        if t is not None:
            self._register_temp_drop(t, ty)
        return t or self._zero_val(UNIT)

    def _lower_await(self, expr: AwaitExpr, ty: RustType) -> str:
        sub_fut = self._lower_expr(expr.expr)
        sub_ty = self._expr_ty(expr.expr)
        if isinstance(sub_ty, StructType) and self.tc._type_implements_trait(sub_ty, "Future"):
            packed = self._new_temp(FutureType(ty))
            poll_m = f"{sub_ty.name}__poll"
            self._emit(IRFuturePack(packed, sub_fut, sub_ty, poll_m, ty))
            sub_fut = packed
            sub_ty = FutureType(ty)
        sub_slot = f"__sub_{self._temp_id}"
        self._temp_id += 1
        if self._cur_fn is not None:
            self._cur_fn.locals[sub_slot] = sub_ty
        self._emit(IRCopy(sub_slot, sub_fut, sub_ty))
        self._register_drop_var(sub_slot, sub_ty, initialized=True)
        if self._temp_drops:
            for scope_td in reversed(self._temp_drops):
                found_td = False
                for ti in range(len(scope_td) - 1, -1, -1):
                    if scope_td[ti][0] == sub_fut:
                        _, tf, _ = scope_td.pop(ti)
                        self._emit(IRConst(tf, False, BOOL))
                        found_td = True
                        break
                if found_td:
                    break

        state_id = len(self._cur_fn.async_resume_blocks) + 1
        poll_bb = self._new_block(f"await_poll_{state_id}")
        ready_bb = self._new_block(f"await_ready_{state_id}")
        pending_bb = self._new_block(f"await_pending_{state_id}")
        self._cur_fn.async_resume_blocks.append((state_id, poll_bb.label))
        self._emit(IRJump(poll_bb.label))

        self._cur_bb = poll_bb
        is_ready = self._new_temp(BOOL)
        res_val = self._new_temp(ty) if ty != UNIT else None
        self._emit(IRFuturePoll(is_ready, res_val, sub_slot, ty))
        self._emit(IRBranch(is_ready, ready_bb.label, pending_bb.label))

        self._cur_bb = pending_bb
        self._emit(IRAsyncSuspend(state_id, self._cur_fn.name))

        self._cur_bb = ready_bb
        flag_sub = self._var_drop_flags.get(sub_slot)
        self._emit(IRDrop(sub_slot, flag_sub, sub_ty))
        if res_val is not None:
            self._register_temp_drop(res_val, ty)
            return res_val
        return self._zero_val(UNIT)

    def _lower_async_block(self, expr: AsyncBlockExpr, ty: RustType) -> str:
        out_ty = ty.output if isinstance(ty, FutureType) else UNIT
        poll_name = f"__async_block_{self._closure_id}"
        self._closure_id += 1

        bound_in_body: set = set()
        used_in_body: List[str] = []
        def _scan(node) -> None:
            if node is None:
                return
            if isinstance(node, IdentExpr):
                if node.name not in bound_in_body and node.name not in used_in_body:
                    used_in_body.append(node.name)
            elif isinstance(node, LetStmt):
                _scan(node.init)
                if isinstance(node.pattern, IdentPattern):
                    bound_in_body.add(node.pattern.name)
            elif isinstance(node, BlockExpr):
                for s in node.stmts:
                    _scan(s)
                _scan(node.tail_expr)
            elif hasattr(node, "__dataclass_fields__"):
                for fn_ in node.__dataclass_fields__:
                    v = getattr(node, fn_)
                    if isinstance(v, list):
                        for x in v:
                            _scan(x)
                    elif hasattr(v, "__dataclass_fields__"):
                        _scan(v)
        _scan(expr.body)

        caps: List[Tuple[str, str, RustType, str]] = []
        init_vars: List[Tuple[str, str, RustType]] = []
        cap_bindings: List[Tuple[str, str, RustType, str]] = []
        for uname in used_in_body:
            if self._has_var(uname):
                outer_ir = self._lookup_var(uname)
                outer_ty = self._cur_fn.locals.get(outer_ir, UNIT) if self._cur_fn else UNIT
                ir_c = f"{uname}_cap"
                flag_c = f"__drop_{ir_c}"
                caps.append((ir_c, outer_ir, outer_ty, "move"))
                init_vars.append((ir_c, flag_c, outer_ty))
                cap_bindings.append((uname, ir_c, outer_ty, flag_c))
                if not outer_ty.is_copy():
                    self._mark_moved(IdentExpr(span=expr.span, name=uname), outer_ir)

        ir_fn = IRFunction(
            name=poll_name,
            params=[],
            ret_type=PollType(out_ty),
            is_async_poll=True,
            async_output_ty=out_ty,
            async_init_vars=init_vars,
        )
        prev_fn, prev_bb, prev_vars = self._cur_fn, self._cur_bb, self._var_map
        prev_drops, prev_flags, prev_ldepths, prev_tdrops = (
            self._drop_scopes, self._var_drop_flags, self._loop_drop_depths, self._temp_drops
        )
        prev_caps, prev_bounds = self._closure_captures, self._cur_fn_trait_bounds
        self._cur_fn = ir_fn
        self._var_map = [{}]
        self._drop_scopes = []
        self._var_drop_flags = {}
        self._loop_drop_depths = []
        self._temp_drops = []
        self._closure_captures = {}
        self._cur_fn_trait_bounds = {}

        entry = self._new_block("entry")
        self._cur_bb = entry
        self._emit(IRAsyncDispatch(ir_fn.name))
        start_bb = self._new_block("async_start")
        self._emit(IRJump(start_bb.label))
        self._cur_bb = start_bb
        self._push_drop_scope()
        for uname, ir_c, cty, flag_c in cap_bindings:
            ir_fn.locals[ir_c] = cty
            self._bind_var(uname, ir_c, cty)
            self._register_drop_var(ir_c, cty, initialized=True)
            old_f = self._var_drop_flags.get(ir_c)
            if old_f and old_f != flag_c:
                self._var_drop_flags[ir_c] = flag_c
                ir_fn.drop_order = [(vn, flag_c if vn == ir_c else fn2, ft) for vn, fn2, ft in ir_fn.drop_order]
                for scope in self._drop_scopes:
                    for si, (vn, fn2, ft) in enumerate(scope):
                        if vn == ir_c:
                            scope[si] = (vn, flag_c, ft)

        res = self._lower_block(expr.body, consume_tail=True)
        if not self._cur_bb.is_terminated():
            self._pop_drop_scope()
            if out_ty == UNIT:
                self._emit(IRReturn(None, UNIT))
            else:
                self._emit(IRReturn(res, out_ty))
        self.module.functions.append(ir_fn)

        self._cur_fn, self._cur_bb, self._var_map = prev_fn, prev_bb, prev_vars
        self._drop_scopes, self._var_drop_flags, self._loop_drop_depths, self._temp_drops = (
            prev_drops, prev_flags, prev_ldepths, prev_tdrops
        )
        self._closure_captures, self._cur_fn_trait_bounds = prev_caps, prev_bounds

        dest = self._new_temp(ty)
        self._emit(IRFutureInit(dest, poll_name, caps, ty if isinstance(ty, FutureType) else FutureType(out_ty)))
        self._register_temp_drop(dest, ty)
        return dest
