"""Pure-Python IR Virtual Machine / Interpreter for executing compiled Rust IR."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .ir import (
    BasicBlock,
    IRAddrOf,
    IRArrayInit,
    IRAssert,
    IRBinOp,
    IRBranch,
    IRCall,
    IRCast,
    IRClosureCall,
    IRClosureEnvConsumed,
    IRClosureEnvGet,
    IRClosureEnvGetPtr,
    IRClosureEnvSet,
    IRClosureInit,
    IRFutureInit,
    IRFuturePoll,
    IRFuturePack,
    IRFutureBlockOn,
    IRFutureYieldNow,
    IRFutureReady,
    IRAsyncDispatch,
    IRAsyncSuspend,
    IRConst,
    IRCopy,
    IRDrop,
    IRDynCall,
    IRDynPack,
    IRVtable,
    IREnumInit,
    IREnumPayload,
    IREnumTag,
    IRFieldGet,
    IRFieldSet,
    IRFnToClosure,
    IRFormat,
    IRFunction,
    IRIndexGet,
    IRIndexSet,
    IRJump,
    IRLoad,
    IRMethodCall,
    IRModule,
    IRPanic,
    IRPrint,
    IRReturn,
    IRStore,
    IRStructInit,
    IRTupleInit,
    IRUnOp,
    IRZeroField,
)
from .types import (
    ArcType,
    ArrayType,
    BoxType,
    DynTraitType,
    EnumType,
    HashMapType,
    HashSetType,
    OptionType,
    PollType,
    FutureType,
    RcType,
    RefType,
    ResultType,
    RustType,
    StructType,
    TupleType,
    VecType,
    WeakType,
)


@dataclass
class EnumVal:
    enum_name: str
    variant: str
    tag: int
    payload: List[Any]


@dataclass
class RefCell:
    env: Dict[str, Any]
    key: str

    def get(self) -> Any:
        return self.env[self.key]

    def set(self, val: Any) -> None:
        self.env[self.key] = val


@dataclass
class ClosureVal:
    fn_name: str
    env: Dict[str, Any]
    capture_modes: Dict[str, str]
    capture_types: Dict[str, RustType]
    consumed: set
    fn_kind: str = "Fn"


class RcBox:
    """Reference-counted heap cell for Rc<T> and Arc<T>."""

    def __init__(self, val: Any) -> None:
        self.val = val
        self.strong_count = 1
        self.weak_count = 0

    def clone_ref(self) -> "RcBox":
        self.strong_count += 1
        return self



@dataclass
class DynObj:
    data: Any
    concrete_ty: RustType
    vtable: IRVtable
    kind: str  # "ref", "mut_ref", "box", "rc", "arc", "weak"


@dataclass
class FutureObj:
    kind: str  # "sm", "yield_now", "ready", "custom"
    poll_fn_name: str = ""
    env: Dict[str, Any] = field(default_factory=dict)
    state: int = 0
    drop_order: List[Tuple[str, str, RustType]] = field(default_factory=list)
    obj_val: Any = None
    obj_ty: Optional[RustType] = None
    ready_val: Any = None
    yielded: bool = False
    dropped: bool = False



@dataclass
class WeakRef:
    box: Optional[RcBox] = None


class RustPanicError(RuntimeError):
    pass


class IRInterpreter:
    """Executes an IRModule directly in Python."""

    def __init__(self, module: IRModule, stdout: Optional[io.StringIO] = None, panic_mode: str = "unwind") -> None:
        self.module = module
        self.functions: Dict[str, IRFunction] = {f.name: f for f in module.functions}
        self.stdout = stdout
        self.panic_mode = panic_mode

    def run(self, entry: str = "main", args: Optional[List[Any]] = None) -> Any:
        if entry not in self.functions:
            raise RuntimeError(f"entry function `{entry}` not found")
        return self._exec_fn(self.functions[entry], args or [])

    def _write_out(self, text: str) -> None:
        if self.stdout is not None:
            self.stdout.write(text)
        else:
            print(text, end="")

    def _exec_closure(self, cl: Any, args: List[Any]) -> Any:
        if isinstance(cl, ClosureVal):
            return self._exec_fn(self.functions[cl.fn_name], args, closure_env=cl)
        if isinstance(cl, str) and cl in self.functions:
            return self._exec_fn(self.functions[cl], args)
        raise RuntimeError(f"invalid closure target `{cl}`")

    def _exec_fn(self, fn: IRFunction, args: List[Any], closure_env: Optional[ClosureVal] = None) -> Any:
        env: Dict[str, Any] = {}
        if closure_env is not None:
            env["__env"] = closure_env
        for (pname, _), aval in zip(fn.params, args):
            env[pname] = aval

        bb_map: Dict[str, BasicBlock] = {bb.label: bb for bb in fn.blocks}
        if not fn.blocks:
            return None
        cur_bb = fn.blocks[0]

        try:
            return self._exec_blocks(fn, env, bb_map, cur_bb)
        except RustPanicError:
            if self.panic_mode == "unwind":
                for var_name, flag_name, ty in reversed(fn.drop_order):
                    if env.get(flag_name, False):
                        env[flag_name] = False
                        self._drop_value(env.get(var_name), ty)
            raise

    def _exec_blocks(self, fn: IRFunction, env: Dict[str, Any], bb_map: Dict[str, BasicBlock], cur_bb: BasicBlock) -> Any:
        while True:
            jumped = False
            for ins in cur_bb.instrs:
                if isinstance(ins, IRConst):
                    env[ins.dest] = ins.value
                elif isinstance(ins, IRCopy):
                    env[ins.dest] = env.get(ins.src)
                elif isinstance(ins, IRUnOp):
                    v = env[ins.operand]
                    env[ins.dest] = -v if ins.op == "-" else (not v if isinstance(v, bool) else ~v)
                elif isinstance(ins, IRBinOp):
                    l, r = env[ins.left], env[ins.right]
                    env[ins.dest] = self._eval_binop(ins.op, l, r, ins.ty)
                elif isinstance(ins, IRCast):
                    v = env[ins.src]
                    tname = str(ins.target_ty)
                    if tname in ("f32", "f64"):
                        env[ins.dest] = float(v)
                    elif tname == "bool":
                        env[ins.dest] = bool(v)
                    elif tname == "char":
                        env[ins.dest] = chr(v) if isinstance(v, int) else v
                    else:
                        env[ins.dest] = int(v) if not isinstance(v, str) else ord(v[0])
                elif isinstance(ins, IRAddrOf):
                    env[ins.dest] = RefCell(env, ins.var_name)
                elif isinstance(ins, IRLoad):
                    ptr = env[ins.ptr]
                    if isinstance(ptr, RefCell):
                        ptr = ptr.get()
                    env[ins.dest] = ptr.val if isinstance(ptr, RcBox) else ptr
                elif isinstance(ins, IRStore):
                    ptr = env[ins.ptr]
                    val = env[ins.value]
                    if isinstance(ptr, RefCell):
                        ptr.set(val)
                elif isinstance(ins, IRStructInit):
                    obj = {k: env[v] for k, v in ins.fields}
                    env[ins.dest] = obj
                elif isinstance(ins, IRFieldGet):
                    obj = env[ins.obj]
                    if isinstance(obj, RefCell):
                        obj = obj.get()
                    if isinstance(obj, RcBox):
                        obj = obj.val
                    if isinstance(obj, dict):
                        if ins.field_name in obj:
                            env[ins.dest] = obj[ins.field_name]
                        elif f"_{ins.field_name}" in obj:
                            env[ins.dest] = obj[f"_{ins.field_name}"]
                    elif isinstance(obj, (list, tuple)) and ins.field_name.isdigit():
                        env[ins.dest] = obj[int(ins.field_name)]
                elif isinstance(ins, IRFieldSet):
                    obj = env[ins.obj]
                    if isinstance(obj, RefCell):
                        obj = obj.get()
                    if isinstance(obj, dict):
                        obj[ins.field_name] = env[ins.value]
                elif isinstance(ins, IRTupleInit):
                    env[ins.dest] = tuple(env[e] for e in ins.elements)
                elif isinstance(ins, IRArrayInit):
                    env[ins.dest] = [env[e] for e in ins.elements]
                elif isinstance(ins, IRIndexGet):
                    obj = env[ins.obj]
                    if isinstance(obj, RefCell):
                        obj = obj.get()
                    idx = env[ins.index]
                    env[ins.dest] = obj[idx]
                elif isinstance(ins, IRIndexSet):
                    obj = env[ins.obj]
                    if isinstance(obj, RefCell):
                        obj = obj.get()
                    obj[env[ins.index]] = env[ins.value]
                elif isinstance(ins, IREnumInit):
                    env[ins.dest] = EnumVal(ins.enum_name, ins.variant, ins.tag, [env[p] for p in ins.payload])
                elif isinstance(ins, IREnumTag):
                    ev = env[ins.obj]
                    env[ins.dest] = ev.tag if isinstance(ev, EnumVal) else 0
                elif isinstance(ins, IREnumPayload):
                    ev = env[ins.obj]
                    env[ins.dest] = ev.payload[ins.index] if isinstance(ev, EnumVal) else None
                elif isinstance(ins, IRCall):
                    c_args = [env[a] for a in ins.args]
                    res = self._call_fn(ins.func_name, c_args, env)
                    if ins.dest is not None:
                        env[ins.dest] = res
                elif isinstance(ins, IRClosureInit):
                    c_env: Dict[str, Any] = {}
                    c_modes: Dict[str, str] = {}
                    c_types: Dict[str, RustType] = {}
                    for cap_name, val_or_ptr, cap_ty, mode in ins.captures:
                        c_env[cap_name] = env[val_or_ptr]
                        c_modes[cap_name] = mode
                        c_types[cap_name] = cap_ty
                    env[ins.dest] = ClosureVal(
                        ins.fn_name, c_env, c_modes, c_types, set(), ins.ty.fn_kind
                    )
                elif isinstance(ins, IRFnToClosure):
                    env[ins.dest] = ClosureVal(ins.fn_name, {}, {}, {}, set(), "Fn")
                elif isinstance(ins, IRClosureCall):
                    cl = env[ins.closure_var]
                    c_args = [env[a] for a in ins.args]
                    res = self._exec_closure(cl, c_args)
                    if ins.dest is not None:
                        env[ins.dest] = res
                elif isinstance(ins, IRClosureEnvGet):
                    cl = env[ins.env_var]
                    if ins.mode in ("ref", "mut_ref"):
                        rc = cl.env[ins.cap_name]
                        env[ins.dest] = rc.get() if isinstance(rc, RefCell) else rc
                    else:
                        env[ins.dest] = cl.env[ins.cap_name]
                elif isinstance(ins, IRClosureEnvGetPtr):
                    cl = env[ins.env_var]
                    if ins.mode in ("ref", "mut_ref"):
                        env[ins.dest] = cl.env[ins.cap_name]
                    else:
                        env[ins.dest] = RefCell(cl.env, ins.cap_name)
                elif isinstance(ins, IRClosureEnvSet):
                    cl = env[ins.env_var]
                    val = env[ins.value]
                    if ins.mode in ("ref", "mut_ref"):
                        rc = cl.env[ins.cap_name]
                        if isinstance(rc, RefCell):
                            rc.set(val)
                        else:
                            cl.env[ins.cap_name] = val
                    else:
                        cl.env[ins.cap_name] = val
                elif isinstance(ins, IRClosureEnvConsumed):
                    cl = env[ins.env_var]
                    cl.consumed.add(ins.cap_name)
                elif isinstance(ins, IRDynPack):
                    src_val = env[ins.src]
                    dt = ins.dyn_ty
                    if isinstance(dt, RefType):
                        dt = dt.inner
                    elif isinstance(dt, (BoxType, RcType, ArcType, WeakType)):
                        dt = dt.element
                    tname = dt.trait_name if isinstance(dt, DynTraitType) else ""
                    vt = self.module.vtables[(tname, ins.concrete_key)]
                    env[ins.dest] = DynObj(data=src_val, concrete_ty=ins.concrete_ty, vtable=vt, kind=ins.kind)
                elif isinstance(ins, IRDynCall):
                    rec = env[ins.receiver]
                    if isinstance(rec, RefCell):
                        rec = rec.get()
                    assert isinstance(rec, DynObj), f"expected DynObj, got {type(rec)}"
                    m_entry = next((m for m in rec.vtable.methods if m.name == ins.method), None)
                    assert m_entry is not None, f"method `{ins.method}` not found in vtable for `{rec.vtable.trait_name}`"
                    if rec.kind in ("ref", "mut_ref", "box"):
                        if m_entry.takes_self_by_value:
                            self_arg = rec.data.get() if isinstance(rec.data, RefCell) else rec.data
                        else:
                            self_arg = rec.data
                    elif rec.kind in ("rc", "arc"):
                        if m_entry.takes_self_by_value:
                            self_arg = rec.data.val if isinstance(rec.data, RcBox) else rec.data
                        else:
                            self_arg = RefCell({"val": rec.data.val}, "val") if isinstance(rec.data, RcBox) else rec.data
                    else:
                        self_arg = rec.data
                    call_args = [self_arg] + [env[a] for a in ins.args]
                    res = self._exec_fn(self.functions[m_entry.impl_fn_name], call_args)
                    if ins.dest is not None:
                        env[ins.dest] = res
                elif isinstance(ins, IRMethodCall):
                    rec = env[ins.receiver]
                    if isinstance(rec, RefCell):
                        rec = rec.get()
                    m_args = [env[a] for a in ins.args]
                    if ins.method == "clear" and isinstance(ins.rec_ty, VecType) and isinstance(rec, list):
                        for el in rec:
                            self._drop_value(el, ins.rec_ty.element)
                    res = self._call_method(rec, ins.method, m_args)
                    if ins.dest is not None:
                        env[ins.dest] = res
                elif isinstance(ins, IRPrint):
                    txt = self._format_rust(ins.fmt, [(env[a], t) for a, t in ins.args])
                    if ins.newline:
                        txt += "\n"
                    self._write_out(txt)
                elif isinstance(ins, IRFormat):
                    env[ins.dest] = self._format_rust(ins.fmt, [(env[a], t) for a, t in ins.args])
                elif isinstance(ins, IRAssert):
                    if not env[ins.cond]:
                        raise RustPanicError(ins.message)
                elif isinstance(ins, IRPanic):
                    raise RustPanicError(ins.message)
                elif isinstance(ins, IRFutureInit):
                    f_env: Dict[str, Any] = {}
                    for cap_ir, val_or_ptr, cap_ty, mode in ins.captures:
                        f_env[cap_ir] = env[val_or_ptr]
                        f_env[f"__drop_{cap_ir}"] = True
                    poll_fn = self.functions[ins.poll_fn_name]
                    env[ins.dest] = FutureObj(
                        kind="sm",
                        poll_fn_name=ins.poll_fn_name,
                        env=f_env,
                        state=0,
                        drop_order=list(poll_fn.drop_order),
                    )
                elif isinstance(ins, IRFutureYieldNow):
                    env[ins.dest] = FutureObj(kind="yield_now")
                elif isinstance(ins, IRFutureReady):
                    env[ins.dest] = FutureObj(kind="ready", ready_val=env[ins.val])
                elif isinstance(ins, IRFuturePack):
                    env[ins.dest] = FutureObj(
                        kind="custom",
                        poll_fn_name=ins.poll_method,
                        obj_val=env[ins.obj_var],
                        obj_ty=ins.obj_ty,
                    )
                elif isinstance(ins, IRFuturePoll):
                    fobj = env[ins.fut_var]
                    is_ready, out_v = self._poll_future(fobj)
                    env[ins.is_ready_dest] = is_ready
                    if ins.val_dest is not None:
                        env[ins.val_dest] = out_v
                elif isinstance(ins, IRFutureBlockOn):
                    fobj = env[ins.fut_var]
                    while True:
                        is_ready, out_v = self._poll_future(fobj)
                        if is_ready:
                            if ins.dest is not None:
                                env[ins.dest] = out_v
                            break
                    self._drop_value(fobj, FutureType(ins.out_ty))
                elif isinstance(ins, IRAsyncDispatch):
                    fobj = env.get("__future_obj")
                    if fobj is not None and fobj.state != 0:
                        for sid, lbl in fn.async_resume_blocks:
                            if sid == fobj.state:
                                cur_bb = bb_map[lbl]
                                jumped = True
                                break
                        if jumped:
                            break
                elif isinstance(ins, IRAsyncSuspend):
                    fobj = env.get("__future_obj")
                    if fobj is not None:
                        fobj.state = ins.state_id
                    return ("__PENDING__", None)
                elif isinstance(ins, IRDrop):
                    if ins.flag_name is not None:
                        if not env.get(ins.flag_name, False):
                            continue
                        env[ins.flag_name] = False
                    self._drop_value(env.get(ins.var_name), ins.ty)
                elif isinstance(ins, IRZeroField):
                    cur = env.get(ins.obj)
                    for fname in ins.field_path[:-1]:
                        if isinstance(cur, dict):
                            cur = cur.get(fname)
                        elif isinstance(cur, (list, tuple)) and fname.isdigit():
                            cur = cur[int(fname)]
                    last = ins.field_path[-1]
                    if isinstance(cur, dict):
                        cur[last] = None
                elif isinstance(ins, IRJump):
                    cur_bb = bb_map[ins.target]
                    jumped = True
                    break
                elif isinstance(ins, IRBranch):
                    nxt = ins.true_target if env[ins.cond] else ins.false_target
                    cur_bb = bb_map[nxt]
                    jumped = True
                    break
                elif isinstance(ins, IRReturn):
                    ret_v = env[ins.value] if ins.value is not None else None
                    if fn.is_async_poll:
                        fobj = env.get("__future_obj")
                        if fobj is not None:
                            fobj.state = -1
                        return ("__READY__", ret_v)
                    return ret_v
            if not jumped:
                return None

    def _drop_value(self, val: Any, ty: RustType) -> None:
        if val is None:
            return
        if isinstance(val, FutureObj):
            if val.dropped:
                return
            val.dropped = True
            if val.kind == "sm":
                for vname, fname, fty in reversed(val.drop_order):
                    if val.env.get(fname):
                        val.env[fname] = False
                        self._drop_value(val.env.get(vname), fty)
            elif val.kind == "custom" and val.obj_ty is not None:
                self._drop_value(val.obj_val, val.obj_ty)
            return
        if isinstance(val, DynObj):
            if val.kind == "box":
                if isinstance(val.data, RefCell):
                    self._drop_value(val.data.get(), val.concrete_ty)
                    val.data.set(None)
            elif val.kind in ("rc", "arc"):
                if isinstance(val.data, RcBox):
                    val.data.strong_count -= 1
                    if val.data.strong_count == 0:
                        self._drop_value(val.data.val, val.concrete_ty)
                        val.data.val = None
            elif val.kind == "weak":
                if isinstance(val.data, WeakRef) and val.data.box is not None:
                    if val.data.box.weak_count > 0:
                        val.data.box.weak_count -= 1
                    val.data.box = None
            return
        if isinstance(ty, StructType):
            drop_fn = f"{ty.name}__drop"
            if drop_fn not in self.functions:
                drop_fn = f"{ty}__drop"
            if drop_fn in self.functions:
                self._exec_fn(self.functions[drop_fn], [RefCell({"self": val}, "self")])
            if ty.is_tuple_struct:
                for i, ft in enumerate(ty.tuple_fields):
                    if isinstance(val, dict):
                        self._drop_value(val.get(f"_{i}"), ft)
            else:
                for fname, ft in ty.fields.items():
                    if isinstance(val, dict):
                        self._drop_value(val.get(fname), ft)
        elif isinstance(ty, EnumType):
            drop_fn = f"{ty.name}__drop"
            if drop_fn not in self.functions:
                drop_fn = f"{ty}__drop"
            if drop_fn in self.functions:
                self._exec_fn(self.functions[drop_fn], [RefCell({"self": val}, "self")])
            if isinstance(val, EnumVal):
                vfields = ty.variants.get(val.variant, [])
                for p, vt in zip(val.payload, vfields):
                    self._drop_value(p, vt)
        elif isinstance(ty, OptionType):
            if isinstance(val, EnumVal) and val.variant == "Some" and val.payload:
                self._drop_value(val.payload[0], ty.element)
        elif isinstance(ty, ResultType):
            if isinstance(val, EnumVal) and val.payload:
                sub_ty = ty.ok_type if val.variant == "Ok" else ty.err_type
                self._drop_value(val.payload[0], sub_ty)
        elif isinstance(ty, TupleType):
            if isinstance(val, (tuple, list)):
                for el, et in zip(val, ty.elements):
                    self._drop_value(el, et)
        elif isinstance(ty, (ArrayType, VecType)):
            if isinstance(val, list):
                for el in val:
                    self._drop_value(el, ty.element)
        elif isinstance(ty, BoxType):
            if isinstance(val, RefCell):
                self._drop_value(val.get(), ty.element)
                val.set(None)
        elif isinstance(ty, (RcType, ArcType)):
            if isinstance(val, RcBox):
                val.strong_count -= 1
                if val.strong_count == 0:
                    self._drop_value(val.val, ty.element)
                    val.val = None
        elif isinstance(ty, WeakType):
            if isinstance(val, WeakRef) and val.box is not None:
                if val.box.weak_count > 0:
                    val.box.weak_count -= 1
                val.box = None
        elif isinstance(ty, HashMapType):
            if isinstance(val, dict):
                for k, v in list(val.items()):
                    self._drop_value(k, ty.key)
                    self._drop_value(v, ty.value)
        elif isinstance(ty, HashSetType):
            if isinstance(val, set):
                for el in list(val):
                    self._drop_value(el, ty.element)
        elif isinstance(val, ClosureVal):
            for cap_name, mode in reversed(list(val.capture_modes.items())):
                if mode == "move" and cap_name not in val.consumed:
                    val.consumed.add(cap_name)
                    self._drop_value(val.env.get(cap_name), val.capture_types[cap_name])

    def _call_fn(self, name: str, args: List[Any], env: Dict[str, Any]) -> Any:
        if name == "__str_to_string":
            return str(args[0]) if args else ""
        if name == "__string_new":
            return ""
        if name == "__vec_new":
            return []
        if name == "__box_new":
            return RefCell({"val": args[0] if args else None}, "val")
        if name in ("__rc_new", "__arc_new"):
            return RcBox(args[0] if args else None)
        if name in ("__rc_clone", "__arc_clone"):
            box = args[0]
            if isinstance(box, RefCell):
                box = box.get()
            if isinstance(box, DynObj) and isinstance(box.data, RcBox):
                return DynObj(box.data.clone_ref(), box.concrete_ty, box.vtable, box.kind)
            return box.clone_ref() if isinstance(box, RcBox) else box
        if name in ("__rc_strong_count", "__arc_strong_count"):
            box = args[0]
            if isinstance(box, RefCell):
                box = box.get()
            if isinstance(box, DynObj):
                box = box.data
            if isinstance(box, WeakRef):
                return box.box.strong_count if box.box is not None else 0
            return box.strong_count if isinstance(box, RcBox) else 1
        if name in ("__rc_weak_count", "__arc_weak_count"):
            box = args[0]
            if isinstance(box, RefCell):
                box = box.get()
            if isinstance(box, DynObj):
                box = box.data
            if isinstance(box, WeakRef):
                return box.box.weak_count if (box.box is not None and box.box.strong_count > 0) else 0
            return box.weak_count if isinstance(box, RcBox) else 0
        if name in ("__rc_downgrade", "__arc_downgrade"):
            box = args[0]
            if isinstance(box, RefCell):
                box = box.get()
            if isinstance(box, DynObj) and isinstance(box.data, RcBox):
                if box.data.strong_count > 0:
                    box.data.weak_count += 1
                    return DynObj(WeakRef(box.data), box.concrete_ty, box.vtable, "weak")
                return DynObj(WeakRef(None), box.concrete_ty, box.vtable, "weak")
            if isinstance(box, RcBox) and box.strong_count > 0:
                box.weak_count += 1
                return WeakRef(box)
            return WeakRef(None)
        if name == "__weak_new":
            return WeakRef(None)
        if name in ("__rc_weak_clone", "__arc_weak_clone"):
            w = args[0]
            if isinstance(w, RefCell):
                w = w.get()
            if isinstance(w, WeakRef) and w.box is not None and w.box.strong_count > 0:
                w.box.weak_count += 1
                return WeakRef(w.box)
            return WeakRef(None)
        if name in ("__catch_unwind", "__catch_unwind_closure"):
            target = args[0]
            if self.panic_mode == "abort":
                res = self._exec_closure(target, [])
                if isinstance(target, ClosureVal):
                    self._drop_value(target, target.capture_types.get("", None) or RustType)
                return EnumVal("Result", "Ok", 0, [res])
            try:
                res = self._exec_closure(target, [])
                return EnumVal("Result", "Ok", 0, [res])
            except RustPanicError as exc:
                return EnumVal("Result", "Err", 1, [str(exc)])
            finally:
                if isinstance(target, ClosureVal):
                    for cap_name, mode in reversed(list(target.capture_modes.items())):
                        if mode == "move" and cap_name not in target.consumed:
                            target.consumed.add(cap_name)
                            self._drop_value(target.env.get(cap_name), target.capture_types[cap_name])
        if name == "__hashmap_new":
            return {}
        if name == "__hashset_new":
            return set()
        target = name
        if target not in self.functions and target in env and isinstance(env[target], str):
            target = env[target]
        if target in self.functions:
            return self._exec_fn(self.functions[target], args)
        raise RuntimeError(f"undefined function `{target}`")

    @staticmethod
    def _value_from_ref(value: Any) -> Any:
        while isinstance(value, RefCell):
            value = value.get()
        return value

    def _call_method(self, rec: Any, method: str, args: List[Any]) -> Any:
        if isinstance(rec, DynObj):
            if method == "clone":
                if rec.kind in ("rc", "arc") and isinstance(rec.data, RcBox):
                    return DynObj(rec.data.clone_ref(), rec.concrete_ty, rec.vtable, rec.kind)
                if rec.kind == "weak" and isinstance(rec.data, WeakRef):
                    if rec.data.box is not None and rec.data.box.strong_count > 0:
                        rec.data.box.weak_count += 1
                        return DynObj(WeakRef(rec.data.box), rec.concrete_ty, rec.vtable, "weak")
                    return DynObj(WeakRef(None), rec.concrete_ty, rec.vtable, "weak")
            if method == "downgrade" and isinstance(rec.data, RcBox):
                if rec.data.strong_count > 0:
                    rec.data.weak_count += 1
                    return DynObj(WeakRef(rec.data), rec.concrete_ty, rec.vtable, "weak")
                return DynObj(WeakRef(None), rec.concrete_ty, rec.vtable, "weak")
            if method == "upgrade" and isinstance(rec.data, WeakRef):
                if rec.data.box is not None and rec.data.box.strong_count > 0:
                    return EnumVal("Option", "Some", 1, [DynObj(rec.data.box.clone_ref(), rec.concrete_ty, rec.vtable, "rc")])
                return EnumVal("Option", "None", 0, [])
            if method == "strong_count":
                if isinstance(rec.data, RcBox):
                    return rec.data.strong_count
                if isinstance(rec.data, WeakRef):
                    return rec.data.box.strong_count if rec.data.box is not None else 0
            if method == "weak_count":
                if isinstance(rec.data, RcBox):
                    return rec.data.weak_count
                if isinstance(rec.data, WeakRef):
                    return rec.data.box.weak_count if (rec.data.box is not None and rec.data.box.strong_count > 0) else 0
        if method == "clone":
            if isinstance(rec, RcBox):
                return rec.clone_ref()
            if isinstance(rec, WeakRef):
                if rec.box is not None and rec.box.strong_count > 0:
                    rec.box.weak_count += 1
                    return WeakRef(rec.box)
                return WeakRef(None)
            return list(rec) if isinstance(rec, list) else (dict(rec) if isinstance(rec, dict) else rec)
        if isinstance(rec, RcBox):
            if method == "downgrade":
                rec.weak_count += 1
                return WeakRef(rec)
            if method == "strong_count":
                return rec.strong_count
            if method == "weak_count":
                return rec.weak_count
        if isinstance(rec, WeakRef):
            if method == "upgrade":
                if rec.box is not None and rec.box.strong_count > 0:
                    return EnumVal("Option", "Some", 1, [rec.clone_ref() if hasattr(rec, "clone_ref") else rec.box.clone_ref()])
                return EnumVal("Option", "None", 0, [])
            if method == "strong_count":
                return rec.box.strong_count if rec.box is not None else 0
            if method == "weak_count":
                return rec.box.weak_count if (rec.box is not None and rec.box.strong_count > 0) else 0
        if method == "to_string":
            return str(rec)
        if isinstance(rec, list):
            if method == "push":
                rec.append(args[0])
                return None
            if method == "pop":
                return EnumVal("Option", "Some", 1, [rec.pop()]) if rec else EnumVal("Option", "None", 0, [])
            if method == "len":
                return len(rec)
            if method == "is_empty":
                return len(rec) == 0
            if method == "clear":
                rec.clear()
                return None
            if method == "contains":
                return args[0] in rec
            if method in ("iter", "into_iter"):
                return list(rec)
            if method == "map" and args:
                fn_obj = args[0]
                return [self._exec_closure(fn_obj, [x]) for x in rec]
            if method == "filter" and args:
                fn_obj = args[0]
                return [x for x in rec if self._exec_closure(fn_obj, [x])]
            if method == "collect":
                return list(rec)
            if method == "sum":
                return sum(rec)
            if method == "count":
                return len(rec)
            if method == "any" and args:
                fn_obj = args[0]
                return any(self._exec_closure(fn_obj, [x]) for x in rec)
            if method == "all" and args:
                fn_obj = args[0]
                return all(self._exec_closure(fn_obj, [x]) for x in rec)
            if method == "fold" and len(args) >= 2:
                acc = args[0]
                fn_obj = args[1]
                for x in rec:
                    acc = self._exec_closure(fn_obj, [acc, x])
                return acc
        if isinstance(rec, dict):
            if method == "insert" and len(args) >= 2:
                k, v = self._value_from_ref(args[0]), args[1]
                prev = EnumVal("Option", "Some", 1, [rec[k]]) if k in rec else EnumVal("Option", "None", 0, [])
                rec[k] = v
                return prev
            if method == "get" and args:
                k = self._value_from_ref(args[0])
                return EnumVal("Option", "Some", 1, [rec[k]]) if k in rec else EnumVal("Option", "None", 0, [])
            if method == "contains_key" and args:
                return self._value_from_ref(args[0]) in rec
            if method == "remove" and args:
                k = self._value_from_ref(args[0])
                if k in rec:
                    return EnumVal("Option", "Some", 1, [rec.pop(k)])
                return EnumVal("Option", "None", 0, [])
            if method == "len":
                return len(rec)
            if method == "is_empty":
                return len(rec) == 0
        if isinstance(rec, set):
            if method == "insert" and args:
                value = self._value_from_ref(args[0])
                added = value not in rec
                rec.add(value)
                return added
            if method == "contains" and args:
                return self._value_from_ref(args[0]) in rec
            if method == "remove" and args:
                existed = args[0] in rec
                rec.discard(args[0])
                return existed
            if method == "len":
                return len(rec)
            if method == "is_empty":
                return len(rec) == 0
        if isinstance(rec, str):
            if method == "len":
                return len(rec)
            if method == "is_empty":
                return len(rec) == 0
            if method == "as_str":
                return rec
            if method == "contains":
                return args[0] in rec
            if method == "starts_with":
                return rec.startswith(args[0])
            if method == "ends_with":
                return rec.endswith(args[0])
            if method == "to_uppercase":
                return rec.upper()
            if method == "to_lowercase":
                return rec.lower()
            if method == "trim":
                return rec.strip()
        if isinstance(rec, EnumVal):
            if method == "unwrap":
                if rec.variant in ("Some", "Ok"):
                    return rec.payload[0]
                raise RustPanicError(f"called `unwrap()` on `{rec.variant}`")
            if method == "unwrap_or":
                return rec.payload[0] if rec.variant in ("Some", "Ok") else args[0]
            if method in ("is_some", "is_ok"):
                return rec.variant in ("Some", "Ok")
            if method in ("is_none", "is_err"):
                return rec.variant in ("None", "Err")
            if method == "map" and args:
                if rec.variant == "Some":
                    return EnumVal("Option", "Some", 1, [self._exec_closure(args[0], [rec.payload[0]])])
                if rec.variant == "Ok":
                    return EnumVal("Result", "Ok", 0, [self._exec_closure(args[0], [rec.payload[0]])])
                return rec
        return None

    @staticmethod
    def _eval_binop(op: str, l: Any, r: Any, ty: Any) -> Any:
        if op == "+":
            return l + r
        if op == "-":
            return l - r
        if op == "*":
            return l * r
        if op == "/":
            return int(l / r) if isinstance(l, int) and isinstance(r, int) else l / r
        if op == "%":
            return l % r
        if op == "==":
            return l == r
        if op == "!=":
            return l != r
        if op == "<":
            return l < r
        if op == ">":
            return l > r
        if op == "<=":
            return l <= r
        if op == ">=":
            return l >= r
        if op == "&":
            return l & r
        if op == "|":
            return l | r
        if op == "^":
            return l ^ r
        if op == "<<":
            return l << r
        if op == ">>":
            return l >> r
        return None

    @staticmethod
    def _format_rust(fmt: Optional[str], args: List[Any]) -> str:
        if fmt is None:
            return ""
        out = fmt
        for val, _ in args:
            if isinstance(val, bool):
                s = "true" if val else "false"
            elif isinstance(val, EnumVal):
                s = f"{val.variant}({', '.join(str(p) for p in val.payload)})" if val.payload else val.variant
            else:
                s = str(val)
            if "{}" in out:
                out = out.replace("{}", s, 1)
            elif "{:?}" in out:
                out = out.replace("{:?}", repr(val) if isinstance(val, str) else s, 1)
        return out

    def _poll_future(self, fobj: FutureObj) -> Tuple[bool, Any]:
        if fobj.kind == "yield_now":
            if not fobj.yielded:
                fobj.yielded = True
                return (False, None)
            return (True, None)
        if fobj.kind == "ready":
            return (True, fobj.ready_val)
        if fobj.kind == "custom":
            res = self._call_fn(fobj.poll_fn_name, [RefCell(fobj.__dict__, "obj_val"), None], {})
            if isinstance(res, EnumVal) and res.variant == "Ready":
                return (True, res.payload[0] if res.payload else None)
            return (False, None)
        if fobj.kind == "sm":
            if fobj.state == -1:
                raise RustPanic("async fn polled after completion")
            poll_fn = self.functions[fobj.poll_fn_name]
            fobj.env["__future_obj"] = fobj
            bb_map = {b.label: b for b in poll_fn.blocks}
            status, val = self._exec_blocks(poll_fn, fobj.env, bb_map, poll_fn.blocks[0])
            return (status == "__READY__", val)
        return (True, None)
