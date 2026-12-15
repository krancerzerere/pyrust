"""Rust type system representation, Copy semantics, and substitution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class RustType:
    def is_copy(self) -> bool:
        return False

    def is_integer(self) -> bool:
        return False

    def is_signed(self) -> bool:
        return False

    def is_float(self) -> bool:
        return False

    def is_numeric(self) -> bool:
        return self.is_integer() or self.is_float()

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return self

    def __str__(self) -> str:
        return repr(self)


@dataclass(frozen=True)
class UnitType(RustType):
    def is_copy(self) -> bool:
        return True

    def __str__(self) -> str:
        return "()"


@dataclass(frozen=True)
class NeverType(RustType):
    def is_copy(self) -> bool:
        return True

    def __str__(self) -> str:
        return "!"


@dataclass(frozen=True)
class ErrorType(RustType):
    def is_copy(self) -> bool:
        return True

    def __str__(self) -> str:
        return "<error>"


INT_KINDS = {
    "i8": True, "i16": True, "i32": True, "i64": True, "i128": True, "isize": True,
    "u8": False, "u16": False, "u32": False, "u64": False, "u128": False, "usize": False,
}
FLOAT_KINDS = {"f32", "f64"}


@dataclass(frozen=True)
class PrimitiveType(RustType):
    name: str  # "i32", "u64", "f64", "bool", "char", "str"

    def is_copy(self) -> bool:
        return self.name != "str"

    def is_integer(self) -> bool:
        return self.name in INT_KINDS

    def is_signed(self) -> bool:
        return INT_KINDS.get(self.name, False)

    def is_float(self) -> bool:
        return self.name in FLOAT_KINDS

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class StringType(RustType):
    def is_copy(self) -> bool:
        return False

    def __str__(self) -> str:
        return "String"


@dataclass(frozen=True)
class RefType(RustType):
    mutable: bool
    inner: RustType
    lifetime: Optional[str] = None

    def is_copy(self) -> bool:
        # Shared references &T are Copy; mutable references &mut T are Move!
        return not self.mutable

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return RefType(self.mutable, self.inner.substitute(mapping), self.lifetime)

    def __str__(self) -> str:
        lt = f"{self.lifetime} " if self.lifetime else ""
        mut = "mut " if self.mutable else ""
        return f"&{lt}{mut}{self.inner}"


@dataclass(frozen=True)
class TupleType(RustType):
    elements: Tuple[RustType, ...]

    def is_copy(self) -> bool:
        return all(e.is_copy() for e in self.elements)

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return TupleType(tuple(e.substitute(mapping) for e in self.elements))

    def __str__(self) -> str:
        inner = ", ".join(str(e) for e in self.elements)
        if len(self.elements) == 1:
            inner += ","
        return f"({inner})"


@dataclass(frozen=True)
class ArrayType(RustType):
    element: RustType
    length: int

    def is_copy(self) -> bool:
        return self.element.is_copy()

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return ArrayType(self.element.substitute(mapping), self.length)

    def __str__(self) -> str:
        return f"[{self.element}; {self.length}]"


@dataclass(frozen=True)
class SliceType(RustType):
    element: RustType

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return SliceType(self.element.substitute(mapping))

    def __str__(self) -> str:
        return f"[{self.element}]"


@dataclass(frozen=True)
class VecType(RustType):
    element: RustType

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return VecType(self.element.substitute(mapping))

    def __str__(self) -> str:
        return f"Vec<{self.element}>"


@dataclass(frozen=True)
class BoxType(RustType):
    element: RustType

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return BoxType(self.element.substitute(mapping))

    def __str__(self) -> str:
        return f"Box<{self.element}>"


@dataclass(frozen=True)
class RcType(RustType):
    element: RustType

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return RcType(self.element.substitute(mapping))

    def __str__(self) -> str:
        return f"Rc<{self.element}>"


@dataclass(frozen=True)
class ArcType(RustType):
    element: RustType

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return ArcType(self.element.substitute(mapping))

    def __str__(self) -> str:
        return f"Arc<{self.element}>"



@dataclass(frozen=True)
class WeakType(RustType):
    element: RustType
    is_sync: bool = False

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return WeakType(self.element.substitute(mapping), self.is_sync)

    def __str__(self) -> str:
        return f"Weak<{self.element}>"


@dataclass(frozen=True)
class HashMapType(RustType):
    key: RustType
    value: RustType

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return HashMapType(self.key.substitute(mapping), self.value.substitute(mapping))

    def __str__(self) -> str:
        return f"HashMap<{self.key}, {self.value}>"


@dataclass(frozen=True)
class HashSetType(RustType):
    element: RustType

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return HashSetType(self.element.substitute(mapping))

    def __str__(self) -> str:
        return f"HashSet<{self.element}>"


@dataclass(frozen=True)
class OptionType(RustType):
    element: RustType

    def is_copy(self) -> bool:
        return self.element.is_copy()

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return OptionType(self.element.substitute(mapping))

    def __str__(self) -> str:
        return f"Option<{self.element}>"


@dataclass(frozen=True)
class PollType(RustType):
    element: RustType

    def is_copy(self) -> bool:
        return self.element.is_copy()

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return PollType(self.element.substitute(mapping))

    def __str__(self) -> str:
        return f"Poll<{self.element}>"


@dataclass(frozen=True)
class FutureType(RustType):
    output: RustType
    is_send: bool = True

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return FutureType(self.output.substitute(mapping), self.is_send)

    def __str__(self) -> str:
        return f"impl Future<Output = {self.output}>"


@dataclass(frozen=True)
class ResultType(RustType):
    ok_type: RustType
    err_type: RustType

    def is_copy(self) -> bool:
        return self.ok_type.is_copy() and self.err_type.is_copy()

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return ResultType(self.ok_type.substitute(mapping), self.err_type.substitute(mapping))

    def __str__(self) -> str:
        return f"Result<{self.ok_type}, {self.err_type}>"


@dataclass(frozen=True)
class RangeType(RustType):
    element: RustType
    inclusive: bool = False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return RangeType(self.element.substitute(mapping), self.inclusive)

    def __str__(self) -> str:
        return f"Range<{self.element}>"


@dataclass
class StructType(RustType):
    name: str
    fields: Dict[str, RustType] = field(default_factory=dict)
    tuple_fields: List[RustType] = field(default_factory=list)
    type_args: Tuple[RustType, ...] = ()
    derives_copy: bool = False
    is_tuple_struct: bool = False
    is_unit_struct: bool = False

    def is_copy(self) -> bool:
        return self.derives_copy

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return StructType(
            name=self.name,
            fields={k: v.substitute(mapping) for k, v in self.fields.items()},
            tuple_fields=[t.substitute(mapping) for t in self.tuple_fields],
            type_args=tuple(t.substitute(mapping) for t in self.type_args),
            derives_copy=self.derives_copy,
            is_tuple_struct=self.is_tuple_struct,
            is_unit_struct=self.is_unit_struct,
        )

    def __str__(self) -> str:
        if self.type_args:
            args = ", ".join(str(a) for a in self.type_args)
            return f"{self.name}<{args}>"
        return self.name


@dataclass
class EnumType(RustType):
    name: str
    variants: Dict[str, List[RustType]] = field(default_factory=dict)
    struct_variants: Dict[str, Dict[str, RustType]] = field(default_factory=dict)
    type_args: Tuple[RustType, ...] = ()
    derives_copy: bool = False

    def is_copy(self) -> bool:
        return self.derives_copy

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return EnumType(
            name=self.name,
            variants={k: [t.substitute(mapping) for t in v] for k, v in self.variants.items()},
            struct_variants={
                k: {fk: fv.substitute(mapping) for fk, fv in v.items()}
                for k, v in self.struct_variants.items()
            },
            type_args=tuple(t.substitute(mapping) for t in self.type_args),
            derives_copy=self.derives_copy,
        )

    def __str__(self) -> str:
        if self.type_args:
            args = ", ".join(str(a) for a in self.type_args)
            return f"{self.name}<{args}>"
        return self.name


@dataclass(frozen=True)
class FnType(RustType):
    params: Tuple[RustType, ...]
    ret_type: RustType

    def is_copy(self) -> bool:
        return True

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return FnType(tuple(p.substitute(mapping) for p in self.params), self.ret_type.substitute(mapping))

    def __str__(self) -> str:
        p = ", ".join(str(x) for x in self.params)
        return f"fn({p}) -> {self.ret_type}"


@dataclass(frozen=True)
class DynTraitType(RustType):
    trait_name: str
    assoc_bindings: Tuple[Tuple[str, RustType], ...] = ()
    auto_traits: Tuple[str, ...] = ()
    lifetime: Optional[str] = None

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return DynTraitType(
            self.trait_name,
            tuple((k, v.substitute(mapping)) for k, v in self.assoc_bindings),
            self.auto_traits,
            self.lifetime,
        )

    def __str__(self) -> str:
        parts = []
        if self.assoc_bindings:
            bs = ", ".join(f"{k} = {v}" for k, v in self.assoc_bindings)
            parts.append(f"{self.trait_name}<{bs}>")
        else:
            parts.append(self.trait_name)
        parts.extend(self.auto_traits)
        if self.lifetime:
            parts.append(self.lifetime)
        return "dyn " + " + ".join(parts)


@dataclass(frozen=True)
class ClosureType(RustType):
    params: Tuple[RustType, ...]
    ret_type: RustType
    captures: Tuple[Tuple[str, RustType, str], ...] = ()  # (name, ty, mode: "ref"|"mut_ref"|"move")
    fn_kind: str = "Fn"  # "Fn", "FnMut", "FnOnce"

    def is_copy(self) -> bool:
        return False

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return ClosureType(
            tuple(p.substitute(mapping) for p in self.params),
            self.ret_type.substitute(mapping),
            tuple((n, t.substitute(mapping), m) for n, t, m in self.captures),
            self.fn_kind,
        )

    def __str__(self) -> str:
        p = ", ".join(str(x) for x in self.params)
        return f"impl {self.fn_kind}({p}) -> {self.ret_type}"


@dataclass(frozen=True)
class TypeParamType(RustType):
    name: str
    bounds: Tuple[str, ...] = ()

    def substitute(self, mapping: Dict[str, RustType]) -> RustType:
        return mapping.get(self.name, self)

    def __str__(self) -> str:
        return self.name


@dataclass
class TypeVar(RustType):
    id: int
    kind: str = "any"  # "any", "int", "float"
    resolved: Optional[RustType] = None

    def is_integer(self) -> bool:
        if self.resolved is not None:
            return self.resolved.is_integer()
        return self.kind == "int"

    def is_float(self) -> bool:
        if self.resolved is not None:
            return self.resolved.is_float()
        return self.kind == "float"

    def is_numeric(self) -> bool:
        return self.is_integer() or self.is_float()

    def is_copy(self) -> bool:
        if self.resolved is not None:
            return self.resolved.is_copy()
        return self.kind in ("int", "float")

    def __str__(self) -> str:
        if self.resolved is not None:
            return str(self.resolved)
        return f"?{self.kind}{self.id}"


# Common singleton primitives
UNIT = UnitType()
NEVER = NeverType()
ERR_TYPE = ErrorType()
BOOL = PrimitiveType("bool")
CHAR = PrimitiveType("char")
STR = PrimitiveType("str")
STRING = StringType()
I8 = PrimitiveType("i8")
I16 = PrimitiveType("i16")
I32 = PrimitiveType("i32")
I64 = PrimitiveType("i64")
I128 = PrimitiveType("i128")
ISIZE = PrimitiveType("isize")
U8 = PrimitiveType("u8")
U16 = PrimitiveType("u16")
U32 = PrimitiveType("u32")
U64 = PrimitiveType("u64")
U128 = PrimitiveType("u128")
USIZE = PrimitiveType("usize")
F32 = PrimitiveType("f32")
F64 = PrimitiveType("f64")

PRIMITIVE_MAP: Dict[str, RustType] = {
    "bool": BOOL,
    "char": CHAR,
    "str": STR,
    "String": STRING,
    "i8": I8, "i16": I16, "i32": I32, "i64": I64, "i128": I128, "isize": ISIZE,
    "u8": U8, "u16": U16, "u32": U32, "u64": U64, "u128": U128, "usize": USIZE,
    "f32": F32, "f64": F64,
}
