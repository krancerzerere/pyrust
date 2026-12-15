"""C99 native code generator for py-rust IR, compiled to native binaries via gcc/cc."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    BOOL,
    CHAR,
    F32,
    F64,
    I16,
    I32,
    I64,
    I8,
    ISIZE,
    NEVER,
    STR,
    STRING,
    U16,
    U32,
    U64,
    U8,
    UNIT,
    USIZE,
    ArrayType,
    ClosureType,
    EnumType,
    FnType,
    OptionType,
    PollType,
    FutureType,
    PrimitiveType,
    RefType,
    ResultType,
    RustType,
    StructType,
    TupleType,
    TypeParamType,
    ArcType,
    BoxType,
    DynTraitType,
    HashMapType,
    RcType,
    HashSetType,
    VecType,
    WeakType,
)


C_RUNTIME_HEADER = r"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>
#include <setjmp.h>

typedef struct {
    void* data;
    const void* vtable;
} PyRustDyn;

typedef struct {
    int64_t* data;
    size_t len;
    size_t cap;
} PyRustVec;

static inline PyRustVec pyrust_vec_new(void) {
    PyRustVec v;
    v.cap = 8;
    v.len = 0;
    v.data = (int64_t*)malloc(v.cap * sizeof(int64_t));
    return v;
}

static inline void pyrust_vec_push(PyRustVec* v, int64_t val) {
    if (v->len >= v->cap) {
        v->cap *= 2;
        v->data = (int64_t*)realloc(v->data, v->cap * sizeof(int64_t));
    }
    v->data[v->len++] = val;
}

static inline int64_t pyrust_vec_pop(PyRustVec* v) {
    if (v->len == 0) return 0;
    return v->data[--v->len];
}

static inline size_t pyrust_vec_len(const PyRustVec* v) {
    return v->len;
}

static inline const char* pyrust_str_clone(const char* s) {
    size_t n = strlen(s);
    char* buf = (char*)malloc(n + 1);
    memcpy(buf, s, n + 1);
    return buf;
}


static inline PyRustVec pyrust_vec_clone(PyRustVec v) {
    PyRustVec out;
    out.cap = v.cap > 0 ? v.cap : 8;
    out.len = v.len;
    out.data = (int64_t*)malloc(out.cap * sizeof(int64_t));
    if (v.len > 0) memcpy(out.data, v.data, v.len * sizeof(int64_t));
    return out;
}

static inline void pyrust_vec_clear(PyRustVec* v) { v->len = 0; }

static inline bool pyrust_vec_contains(const PyRustVec* v, int64_t val) {
    for (size_t i = 0; i < v->len; i++) if (v->data[i] == val) return true;
    return false;
}

static inline int64_t pyrust_vec_sum(const PyRustVec* v) {
    int64_t s = 0;
    for (size_t i = 0; i < v->len; i++) s += v->data[i];
    return s;
}

static inline PyRustVec pyrust_vec_map(const PyRustVec* v, int64_t (*fn)(int64_t)) {
    PyRustVec out = pyrust_vec_new();
    for (size_t i = 0; i < v->len; i++) pyrust_vec_push(&out, fn(v->data[i]));
    return out;
}

static inline PyRustVec pyrust_vec_filter(const PyRustVec* v, bool (*fn)(int64_t)) {
    PyRustVec out = pyrust_vec_new();
    for (size_t i = 0; i < v->len; i++) if (fn(v->data[i])) pyrust_vec_push(&out, v->data[i]);
    return out;
}

static inline bool pyrust_vec_any(const PyRustVec* v, bool (*fn)(int64_t)) {
    for (size_t i = 0; i < v->len; i++) if (fn(v->data[i])) return true;
    return false;
}

static inline bool pyrust_vec_all(const PyRustVec* v, bool (*fn)(int64_t)) {
    for (size_t i = 0; i < v->len; i++) if (!fn(v->data[i])) return false;
    return true;
}

static inline int64_t pyrust_vec_fold(const PyRustVec* v, int64_t init, int64_t (*fn)(int64_t, int64_t)) {
    int64_t acc = init;
    for (size_t i = 0; i < v->len; i++) acc = fn(acc, v->data[i]);
    return acc;
}

typedef struct {
    union {
        struct { size_t strong_count; size_t weak_count; } rc;
        long double _align_ld; int64_t _align_i64; void* _align_ptr;
    } hdr;
    char data[];
} PyRustRcBox;

static inline PyRustRcBox* pyrust_rc_new(size_t sz, const void* val) {
    PyRustRcBox* b = (PyRustRcBox*)malloc(sizeof(PyRustRcBox) + sz);
    b->hdr.rc.strong_count = 1;
    b->hdr.rc.weak_count = 0;
    memcpy(b->data, val, sz);
    return b;
}

static inline PyRustRcBox* pyrust_rc_clone(PyRustRcBox* b) {
    if (b) b->hdr.rc.strong_count++;
    return b;
}

static inline size_t pyrust_rc_strong_count(const PyRustRcBox* b) {
    return b ? b->hdr.rc.strong_count : 0;
}

static inline size_t pyrust_rc_weak_count(const PyRustRcBox* b) {
    return (b && b->hdr.rc.strong_count > 0) ? b->hdr.rc.weak_count : 0;
}

static inline PyRustRcBox* pyrust_rc_downgrade(PyRustRcBox* b) {
    if (b && b->hdr.rc.strong_count > 0) {
        b->hdr.rc.weak_count++;
        return b;
    }
    return NULL;
}

static inline PyRustRcBox* pyrust_rc_upgrade(PyRustRcBox* b) {
    if (b && b->hdr.rc.strong_count > 0) {
        b->hdr.rc.strong_count++;
        return b;
    }
    return NULL;
}

static inline bool pyrust_rc_dec(PyRustRcBox* b) {
    if (!b) return false;
    return --b->hdr.rc.strong_count == 0;
}

static inline void pyrust_rc_weak_dec(PyRustRcBox* b) {
    if (!b) return;
    if (b->hdr.rc.weak_count > 0) b->hdr.rc.weak_count--;
    if (b->hdr.rc.strong_count == 0 && b->hdr.rc.weak_count == 0) free(b);
}

typedef struct {
    union {
        struct { size_t strong_count; size_t weak_count; } rc;
        long double _align_ld; int64_t _align_i64; void* _align_ptr;
    } hdr;
    char data[];
} PyRustArcBox;

static inline PyRustArcBox* pyrust_arc_new(size_t sz, const void* val) {
    PyRustArcBox* b = (PyRustArcBox*)malloc(sizeof(PyRustArcBox) + sz);
    b->hdr.rc.strong_count = 1;
    b->hdr.rc.weak_count = 0;
    memcpy(b->data, val, sz);
    return b;
}

static inline PyRustArcBox* pyrust_arc_clone(PyRustArcBox* b) {
    if (b) {
#if defined(__GNUC__) || defined(__clang__)
        __atomic_add_fetch(&b->hdr.rc.strong_count, 1, __ATOMIC_SEQ_CST);
#else
        b->hdr.rc.strong_count++;
#endif
    }
    return b;
}

static inline size_t pyrust_arc_strong_count(const PyRustArcBox* b) {
    if (!b) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&b->hdr.rc.strong_count, __ATOMIC_SEQ_CST);
#else
    return b->hdr.rc.strong_count;
#endif
}

static inline size_t pyrust_arc_weak_count(const PyRustArcBox* b) {
    if (!b || pyrust_arc_strong_count(b) == 0) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&b->hdr.rc.weak_count, __ATOMIC_SEQ_CST);
#else
    return b->hdr.rc.weak_count;
#endif
}

static inline PyRustArcBox* pyrust_arc_downgrade(PyRustArcBox* b) {
    if (b && pyrust_arc_strong_count(b) > 0) {
#if defined(__GNUC__) || defined(__clang__)
        __atomic_add_fetch(&b->hdr.rc.weak_count, 1, __ATOMIC_SEQ_CST);
#else
        b->hdr.rc.weak_count++;
#endif
        return b;
    }
    return NULL;
}

static inline PyRustArcBox* pyrust_arc_upgrade(PyRustArcBox* b) {
    if (!b) return NULL;
#if defined(__GNUC__) || defined(__clang__)
    size_t c = __atomic_load_n(&b->hdr.rc.strong_count, __ATOMIC_SEQ_CST);
    while (c > 0) {
        if (__atomic_compare_exchange_n(&b->hdr.rc.strong_count, &c, c + 1, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            return b;
        }
    }
    return NULL;
#else
    if (b->hdr.rc.strong_count > 0) { b->hdr.rc.strong_count++; return b; }
    return NULL;
#endif
}

static inline bool pyrust_arc_dec(PyRustArcBox* b) {
    if (!b) return false;
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_sub_fetch(&b->hdr.rc.strong_count, 1, __ATOMIC_SEQ_CST) == 0;
#else
    return --b->hdr.rc.strong_count == 0;
#endif
}

static inline size_t pyrust_arc_raw_weak_count(const PyRustArcBox* b) {
    if (!b) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&b->hdr.rc.weak_count, __ATOMIC_SEQ_CST);
#else
    return b->hdr.rc.weak_count;
#endif
}

static inline void pyrust_arc_weak_dec(PyRustArcBox* b) {
    if (!b) return;
#if defined(__GNUC__) || defined(__clang__)
    size_t wc = __atomic_sub_fetch(&b->hdr.rc.weak_count, 1, __ATOMIC_SEQ_CST);
    if (wc == 0 && __atomic_load_n(&b->hdr.rc.strong_count, __ATOMIC_SEQ_CST) == 0) free(b);
#else
    if (b->hdr.rc.weak_count > 0) b->hdr.rc.weak_count--;
    if (b->hdr.rc.strong_count == 0 && b->hdr.rc.weak_count == 0) free(b);
#endif
}

typedef struct { int64_t key; int64_t val; unsigned char state; } PyRustKV;
typedef struct { PyRustKV* entries; size_t len; size_t cap; bool str_keys; } PyRustHashMap;

static inline bool pyrust_key_eq(int64_t a, int64_t b, bool is_str) {
    if (!is_str) return a == b;
    return strcmp((const char*)(uintptr_t)a, (const char*)(uintptr_t)b) == 0;
}

static inline uint64_t pyrust_hashmap_hash(int64_t key, bool is_str) {
    uint64_t hash = UINT64_C(1469598103934665603);
    if (is_str) {
        const unsigned char* text = (const unsigned char*)(uintptr_t)key;
        if (!text) return hash;
        while (*text) { hash ^= (uint64_t)*text++; hash *= UINT64_C(1099511628211); }
        return hash;
    }
    hash = (uint64_t)key;
    hash ^= hash >> 30; hash *= UINT64_C(0xbf58476d1ce4e5b9);
    hash ^= hash >> 27; hash *= UINT64_C(0x94d049bb133111eb);
    hash ^= hash >> 31;
    return hash;
}

static inline size_t pyrust_hashmap_find(const PyRustHashMap* m, int64_t key, bool* found) {
    *found = false;
    if (!m->entries || m->cap == 0) return 0;
    size_t index = (size_t)(pyrust_hashmap_hash(key, m->str_keys) & (uint64_t)(m->cap - 1));
    size_t deleted = m->cap;
    for (size_t probe = 0; probe < m->cap; probe++) {
        unsigned char state = m->entries[index].state;
        if (state == 0) return deleted < m->cap ? deleted : index;
        if (state == 2) {
            if (deleted == m->cap) deleted = index;
        } else if (pyrust_key_eq(m->entries[index].key, key, m->str_keys)) {
            *found = true;
            return index;
        }
        index = (index + 1) & (m->cap - 1);
    }
    return deleted;
}

static inline bool pyrust_hashmap_resize(PyRustHashMap* m, size_t new_cap) {
    PyRustKV* entries = (PyRustKV*)calloc(new_cap, sizeof(PyRustKV));
    if (!entries) return false;
    PyRustKV* old_entries = m->entries;
    size_t old_cap = m->cap;
    m->entries = entries;
    m->cap = new_cap;
    m->len = 0;
    for (size_t i = 0; old_entries && i < old_cap; i++) {
        if (old_entries[i].state != 1) continue;
        size_t index = (size_t)(pyrust_hashmap_hash(old_entries[i].key, m->str_keys) & (uint64_t)(new_cap - 1));
        while (entries[index].state == 1) index = (index + 1) & (new_cap - 1);
        entries[index] = old_entries[i];
        m->len++;
    }
    free(old_entries);
    return true;
}

static inline PyRustHashMap pyrust_hashmap_new_impl(bool str_keys) {
    PyRustHashMap m;
    m.cap = 16; m.len = 0; m.str_keys = str_keys;
    m.entries = (PyRustKV*)calloc(m.cap, sizeof(PyRustKV));
    return m;
}
static inline PyRustHashMap pyrust_hashmap_new(void) { return pyrust_hashmap_new_impl(false); }
static inline PyRustHashMap pyrust_hashmap_new_str(void) { return pyrust_hashmap_new_impl(true); }

static inline void pyrust_hashmap_insert(PyRustHashMap* m, int64_t k, int64_t v) {
    if (!m->entries || (m->len + 1) * 10 >= m->cap * 7) {
        size_t new_cap = m->cap ? m->cap * 2 : 16;
        if (!pyrust_hashmap_resize(m, new_cap)) return;
    }
    bool found = false;
    size_t index = pyrust_hashmap_find(m, k, &found);
    if (index >= m->cap) {
        if (!pyrust_hashmap_resize(m, m->cap * 2)) return;
        index = pyrust_hashmap_find(m, k, &found);
    }
    if (index >= m->cap) return;
    if (found) {
        m->entries[index].val = v;
        return;
    }
    m->entries[index].key = k;
    m->entries[index].val = v;
    m->entries[index].state = 1;
    m->len++;
}

static inline bool pyrust_hashmap_contains(const PyRustHashMap* m, int64_t k) {
    bool found = false;
    (void)pyrust_hashmap_find(m, k, &found);
    return found;
}

static inline int64_t pyrust_hashmap_get_raw(const PyRustHashMap* m, int64_t k, bool* found) {
    size_t index = pyrust_hashmap_find(m, k, found);
    return *found ? m->entries[index].val : 0;
}

static inline bool pyrust_hashmap_remove_raw(PyRustHashMap* m, int64_t k, int64_t* out) {
    bool found = false;
    size_t index = pyrust_hashmap_find(m, k, &found);
    if (!found) return false;
    *out = m->entries[index].val;
    if (m->str_keys) free((void*)(uintptr_t)m->entries[index].key);
    m->entries[index].key = 0;
    m->entries[index].val = 0;
    m->entries[index].state = 2;
    m->len--;
    return true;
}

typedef struct { int64_t* items; size_t len; size_t cap; bool str_items; } PyRustHashSet;

static inline PyRustHashSet pyrust_hashset_new_impl(bool str_items) {
    PyRustHashSet s;
    s.cap = 16; s.len = 0; s.str_items = str_items;
    s.items = (int64_t*)malloc(s.cap * sizeof(int64_t));
    return s;
}
static inline PyRustHashSet pyrust_hashset_new(void) { return pyrust_hashset_new_impl(false); }
static inline PyRustHashSet pyrust_hashset_new_str(void) { return pyrust_hashset_new_impl(true); }

static inline bool pyrust_hashset_insert(PyRustHashSet* s, int64_t v) {
    for (size_t i = 0; i < s->len; i++) if (pyrust_key_eq(s->items[i], v, s->str_items)) return false;
    if (s->len >= s->cap) {
        s->cap *= 2;
        s->items = (int64_t*)realloc(s->items, s->cap * sizeof(int64_t));
    }
    s->items[s->len++] = v;
    return true;
}

static inline bool pyrust_hashset_contains(const PyRustHashSet* s, int64_t v) {
    for (size_t i = 0; i < s->len; i++) if (pyrust_key_eq(s->items[i], v, s->str_items)) return true;
    return false;
}

static inline bool pyrust_hashset_remove(PyRustHashSet* s, int64_t v) {
    for (size_t i = 0; i < s->len; i++) {
        if (pyrust_key_eq(s->items[i], v, s->str_items)) { s->items[i] = s->items[--s->len]; return true; }
    }
    return false;
}

static inline bool pyrust_str_contains(const char* s, const char* pat) { return strstr(s, pat) != NULL; }
static inline bool pyrust_str_starts_with(const char* s, const char* p) { return strncmp(s, p, strlen(p)) == 0; }
static inline bool pyrust_str_ends_with(const char* s, const char* p) {
    size_t sl = strlen(s), pl = strlen(p);
    return sl >= pl && strcmp(s + sl - pl, p) == 0;
}
static inline const char* pyrust_str_upper(const char* s) {
    size_t n = strlen(s); char* b = (char*)malloc(n + 1);
    for (size_t i = 0; i <= n; i++) b[i] = (char)toupper((unsigned char)s[i]);
    return b;
}
static inline const char* pyrust_str_lower(const char* s) {
    size_t n = strlen(s); char* b = (char*)malloc(n + 1);
    for (size_t i = 0; i <= n; i++) b[i] = (char)tolower((unsigned char)s[i]);
    return b;
}
static inline const char* pyrust_str_trim(const char* s) {
    while (*s && isspace((unsigned char)*s)) s++;
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) n--;
    char* b = (char*)malloc(n + 1);
    memcpy(b, s, n); b[n] = '\0';
    return b;
}

typedef struct PyRustUnwindFrame {
    jmp_buf buf;
    struct PyRustUnwindFrame* prev;
} PyRustUnwindFrame;

static PyRustUnwindFrame* pyrust_unwind_top = NULL;
static char pyrust_panic_msg[512] = {0};

static inline void pyrust_panic(const char* msg) {
    if (PYRUST_PANIC_ABORT || pyrust_unwind_top == NULL) {
        fprintf(stderr, "thread 'main' panicked at '%s'\n", msg);
        exit(101);
    }
    snprintf(pyrust_panic_msg, sizeof(pyrust_panic_msg), "%s", msg);
    longjmp(pyrust_unwind_top->buf, 1);
}

typedef struct {
    void* fn;
    void* env;
    void (*drop_env)(void*);
    bool owns_env;
} PyRustClosure;

static inline void pyrust_closure_drop(PyRustClosure* c) {
    if (c && c->owns_env && c->env) {
        if (c->drop_env) c->drop_env(c->env);
        else free(c->env);
        c->env = NULL;
        c->owns_env = false;
    }
}

typedef struct {
    int32_t (*poll)(void* env, void* out_val);
    void* env;
    void (*drop_env)(void*);
    bool owns_env;
} PyRustFuture;

static inline void pyrust_future_drop(PyRustFuture* f) {
    if (f && f->owns_env && f->env) {
        if (f->drop_env) f->drop_env(f->env);
        else free(f->env);
        f->env = NULL;
        f->owns_env = false;
    }
}

static inline int32_t pyrust_yield_now_poll(void* env, void* out_val) {
    (void)out_val;
    int32_t* st = (int32_t*)env;
    if (*st == 0) { *st = 1; return 0; }
    return 1;
}

typedef struct { size_t sz; unsigned char data[]; } PyRustReadyEnv;
static inline int32_t pyrust_ready_poll(void* raw, void* out_val) {
    PyRustReadyEnv* e = (PyRustReadyEnv*)raw;
    if (out_val && e->sz > 0) memcpy(out_val, e->data, e->sz);
    return 1;
}

struct Waker { int32_t _dummy; };
struct Context { int32_t _dummy; };
"""


class CCodeGenerator:
    """Emits C99 source code from an IRModule and optionally compiles it with gcc/cc."""

    def __init__(self, module: IRModule, panic_mode: str = "unwind") -> None:
        self.module = module
        self.panic_mode = panic_mode
        self._tuple_defs: Dict[str, TupleType] = {}
        self._option_defs: Dict[str, OptionType] = {}
        self._poll_defs: Dict[str, PollType] = {}
        self._result_defs: Dict[str, ResultType] = {}
        self._generic_structs: Dict[str, StructType] = {}
        self._cur_fn_trait_bounds: Dict[str, ClosureType] = {}
        self._fn_trampolines: Dict[Tuple[str, Tuple[str, ...], str], str] = {}

    def _sanitize(self, name: str) -> str:
        if name.startswith("%"):
            return "t_" + name[1:]
        return name.replace("::", "__")

    def _is_dyn_wrapper(self, ty: RustType) -> Optional[DynTraitType]:
        if isinstance(ty, DynTraitType):
            return ty
        if isinstance(ty, RefType) and isinstance(ty.inner, DynTraitType):
            return ty.inner
        if isinstance(ty, (BoxType, RcType, ArcType, WeakType)) and isinstance(ty.element, DynTraitType):
            return ty.element
        return None

    def _c_type(self, ty: RustType) -> str:
        if ty in (UNIT, NEVER):
            return "void"
        if ty == BOOL:
            return "bool"
        if ty == CHAR:
            return "char"
        if ty == I8:
            return "int8_t"
        if ty == I16:
            return "int16_t"
        if ty == I32:
            return "int32_t"
        if ty in (I64, ISIZE):
            return "int64_t"
        if ty == U8:
            return "uint8_t"
        if ty == U16:
            return "uint16_t"
        if ty == U32:
            return "uint32_t"
        if ty in (U64, USIZE):
            return "uint64_t"
        if ty == F32:
            return "float"
        if ty == F64:
            return "double"
        if ty == STRING or ty == STR:
            return "const char*"
        if isinstance(ty, DynTraitType):
            return "PyRustDyn"
        if isinstance(ty, RefType):
            if isinstance(ty.inner, DynTraitType):
                return "PyRustDyn"
            if ty.inner == STR:
                return "const char*"
            return f"{self._c_type(ty.inner)}*"
        if isinstance(ty, VecType):
            return "PyRustVec"
        if isinstance(ty, BoxType):
            if isinstance(ty.element, DynTraitType):
                return "PyRustDyn"
            return f"{self._c_type(ty.element)}*"
        if isinstance(ty, RcType):
            if isinstance(ty.element, DynTraitType):
                return "PyRustDyn"
            return "PyRustRcBox*"
        if isinstance(ty, ArcType):
            if isinstance(ty.element, DynTraitType):
                return "PyRustDyn"
            return "PyRustArcBox*"
        if isinstance(ty, WeakType):
            if isinstance(ty.element, DynTraitType):
                return "PyRustDyn"
            return "PyRustArcBox*" if ty.is_sync else "PyRustRcBox*"
        if isinstance(ty, HashMapType):
            return "PyRustHashMap"
        if isinstance(ty, HashSetType):
            return "PyRustHashSet"
        if isinstance(ty, StructType):
            if ty.name == "AssertUnwindSafe" and ty.tuple_fields:
                return self._c_type(ty.tuple_fields[0])
            if ty.type_args and not any(str(a) == a.name if hasattr(a, "name") and type(a).__name__ == "TypeParamType" else False for a in ty.type_args):
                gname = f"{ty.name}_{'_'.join(self._mangle(a) for a in ty.type_args)}"
                self._generic_structs[gname] = ty
                return f"struct {gname}"
            return f"struct {ty.name}"
        if isinstance(ty, EnumType):
            return f"struct {ty.name}"
        if isinstance(ty, OptionType):
            key = f"Option_{self._mangle(ty.element)}"
            self._option_defs[key] = ty
            return f"struct {key}"
        if isinstance(ty, PollType):
            key = f"Poll_{self._mangle(ty.element)}"
            self._poll_defs[key] = ty
            return f"struct {key}"
        if isinstance(ty, FutureType):
            return "PyRustFuture"
        if isinstance(ty, ResultType):
            key = f"Result_{self._mangle(ty.ok_type)}_{self._mangle(ty.err_type)}"
            self._result_defs[key] = ty
            return f"struct {key}"
        if isinstance(ty, TupleType):
            key = "Tuple_" + "_".join(self._mangle(e) for e in ty.elements)
            self._tuple_defs[key] = ty
            return f"struct {key}"
        if isinstance(ty, ArrayType):
            return f"{self._c_type(ty.element)}*"
        if isinstance(ty, FnType):
            return "void*"
        if isinstance(ty, ClosureType):
            return "PyRustClosure"
        if isinstance(ty, TypeParamType) and ty.name in self._cur_fn_trait_bounds:
            return "PyRustClosure"
        return "int64_t"

    def _mangle(self, ty: RustType) -> str:
        if isinstance(ty, StructType) and ty.name == "AssertUnwindSafe" and ty.tuple_fields:
            return self._mangle(ty.tuple_fields[0])
        if isinstance(ty, ClosureType) or (isinstance(ty, TypeParamType) and ty.name in self._cur_fn_trait_bounds):
            return "PyRustClosure"
        if isinstance(ty, FutureType):
            return "PyRustFuture"
        if isinstance(ty, PollType):
            return f"Poll_{self._mangle(ty.element)}"
        if isinstance(ty, DynTraitType):
            return f"Dyn_{self._sanitize(ty.trait_name)}"
        if isinstance(ty, BoxType):
            return f"Box_{self._mangle(ty.element)}"
        if isinstance(ty, RcType):
            return f"Rc_{self._mangle(ty.element)}"
        if isinstance(ty, ArcType):
            return f"Arc_{self._mangle(ty.element)}"
        if isinstance(ty, RefType):
            return f"{'mutref' if ty.mutable else 'ref'}_{self._mangle(ty.inner)}"
        if isinstance(ty, WeakType):
            prefix = "SyncWeak" if ty.is_sync else "RcWeak"
            return f"{prefix}_{self._mangle(ty.element)}"
        return (
            str(ty)
            .replace("&mut ", "mutref_")
            .replace("&", "ref_")
            .replace("<", "_")
            .replace(">", "")
            .replace(", ", "_")
            .replace("(", "T_")
            .replace(")", "")
            .replace(" ", "_")
            .replace("'", "").replace("!", "never").replace("+", "_").replace("=", "_").replace(":", "_")
        )

    def generate(self) -> str:
        # Pre-scan all types so auxiliary structs (Tuple, Option, Result) are registered
        for fn in self.module.functions:
            self._cur_fn_trait_bounds = dict(getattr(fn, "fn_trait_bounds", {}) or {})
            self._c_type(fn.ret_type)
            for _, pt in fn.params:
                self._c_type(pt)
            for lt in fn.locals.values():
                self._c_type(lt)
            for _, cty, _ in getattr(fn, "closure_captures", ()):
                self._c_type(cty)
            for bb in fn.blocks:
                for ins in bb.instrs:
                    if isinstance(ins, IRFnToClosure):
                        if isinstance(ins.ty, (FnType, ClosureType)):
                            p_c = tuple(self._c_type(pt) for pt in ins.ty.params)
                            r_c = self._c_type(ins.ty.ret_type)
                        else:
                            p_c, r_c = (), "void"
                        key = (self._sanitize(ins.fn_name), p_c, r_c)
                        if key not in self._fn_trampolines:
                            self._fn_trampolines[key] = f"__fn_wrap_{len(self._fn_trampolines)}"
        self._cur_fn_trait_bounds = {}

        abort_val = 1 if self.panic_mode == "abort" else 0
        out: List[str] = [f"#define PYRUST_PANIC_ABORT {abort_val}", C_RUNTIME_HEADER]

        # Emit struct definitions
        all_structs = dict(self.module.structs)
        all_structs.update(self._generic_structs)
        for sname, st in all_structs.items():
            out.append(f"struct {sname} {{")
            out.append("    bool _moved;")
            if st.is_tuple_struct:
                for i, tf in enumerate(st.tuple_fields):
                    out.append(f"    {self._c_type(tf)} _{i};")
            elif st.fields:
                for fn_name, ft in st.fields.items():
                    out.append(f"    {self._c_type(ft)} {fn_name};")
            else:
                out.append("    int _dummy;")
            out.append("};")

        # Emit enum definitions
        for ename, et in self.module.enums.items():
            out.append(f"struct {ename} {{")
            out.append("    bool _moved;")
            out.append("    int tag;")
            out.append("    union {")
            for vname, vfields in et.variants.items():
                if vfields:
                    out.append(f"        struct {{")
                    for idx, vt in enumerate(vfields):
                        out.append(f"            {self._c_type(vt)} f{idx};")
                    out.append(f"        }} {vname};")
            out.append("    } data;")
            out.append("};")

        # Emit Option/Result/Tuple helper structs
        for key, ot in self._option_defs.items():
            ct = self._c_type(ot.element)
            if ct == "void":
                ct = "int"
            out.append(f"struct {key} {{ int tag; {ct} val; }};")
        for key, rt in self._result_defs.items():
            ok_ct = self._c_type(rt.ok_type)
            err_ct = self._c_type(rt.err_type)
            if ok_ct == "void":
                ok_ct = "int"
            if err_ct == "void":
                err_ct = "int"
            out.append(f"struct {key} {{ int tag; union {{ {ok_ct} ok; {err_ct} err; }} data; }};")
        for key, tt in self._tuple_defs.items():
            out.append(f"struct {key} {{")
            for idx, et in enumerate(tt.elements):
                out.append(f"    {self._c_type(et)} _{idx};")
            out.append("};")
        for pkey, pty in list(self._poll_defs.items()):
            out.append(f"struct {pkey} {{")
            out.append("    int32_t tag;")
            if pty.element not in (UNIT, NEVER):
                out.append(f"    {self._c_type(pty.element)} val;")
            out.append("};")

        out.append("")

        # Closure environment structs
        for fn in self.module.functions:
            if getattr(fn, "is_closure", False) and getattr(fn, "closure_captures", ()):
                out.append(f"struct __ClosureEnv_{self._sanitize(fn.name)} {{")
                for cap_name, cap_ty, mode in fn.closure_captures:
                    ct = self._c_type(cap_ty)
                    if mode in ("ref", "mut_ref"):
                        out.append(f"    {ct}* {cap_name};")
                    else:
                        out.append(f"    {ct} {cap_name};")
                        out.append(f"    bool _alive_{cap_name};")
                out.append("};")
        if any(getattr(fn, "is_closure", False) and getattr(fn, "closure_captures", ()) for fn in self.module.functions):
            out.append("")

        # Forward declarations
        for fn in self.module.functions:
            out.append(self._fn_signature(fn) + ";")
        out.append("")

        # Collect and emit Drop helpers
        drop_types: Dict[str, RustType] = {}
        for fn in self.module.functions:
            self._cur_fn_trait_bounds = dict(getattr(fn, "fn_trait_bounds", {}) or {})
            for _, _, dty in fn.drop_order:
                self._collect_drop_types(dty, drop_types)
            for _, cty, mode in getattr(fn, "closure_captures", ()):
                if mode == "move":
                    self._collect_drop_types(cty, drop_types)
            for bb in fn.blocks:
                for ins in bb.instrs:
                    if isinstance(ins, IRDrop):
                        self._collect_drop_types(ins.ty, drop_types)
                    elif isinstance(ins, IRMethodCall) and ins.method == "clear" and isinstance(ins.rec_ty, VecType):
                        self._collect_drop_types(ins.rec_ty.element, drop_types)
                    elif isinstance(ins, (IRClosureInit, IRFnToClosure)):
                        self._collect_drop_types(ClosureType((), UNIT), drop_types)
        self._cur_fn_trait_bounds = {}
        fn_names = {self._sanitize(fn.name) for fn in self.module.functions}
        # Vtable struct typedefs
        _emitted_vt_traits = set()
        for vt in self.module.vtables.values():
            tname = self._sanitize(vt.trait_name)
            if tname in _emitted_vt_traits:
                continue
            _emitted_vt_traits.add(tname)
            out.append("typedef struct {")
            out.append("    void (*_drop)(void*);")
            for m in vt.methods:
                rc = self._c_type(m.ret_ty)
                p_list = ["void*"] + [self._c_type(pt) for pt in m.param_tys]
                out.append(f"    {rc} (*{self._sanitize(m.name)})({', '.join(p_list)});")
            out.append(f"}} PyRustVTable_{tname};")
            out.append("")

        for key, dty in drop_types.items():
            out.append(self._drop_helper_sig(key, dty) + ";")
        if drop_types:
            out.append("")
        for key, dty in drop_types.items():
            out.extend(self._emit_drop_helper(key, dty, fn_names))
            out.append("")

        # Closure env destructors
        for fn in self.module.functions:
            if getattr(fn, "is_closure", False) and getattr(fn, "closure_captures", ()):
                sname = self._sanitize(fn.name)
                out.append(f"static void __closure_drop_{sname}(void* raw_env) {{")
                out.append(f"    struct __ClosureEnv_{sname}* e = (struct __ClosureEnv_{sname}*)raw_env;")
                out.append("    if (!e) return;")
                for cap_name, cap_ty, mode in reversed(fn.closure_captures):
                    if mode == "move" and self._needs_drop(cap_ty):
                        arg = f"e->{cap_name}" if isinstance(cap_ty, ArrayType) else f"&e->{cap_name}"
                        out.append(f"    if (e->_alive_{cap_name}) {{ e->_alive_{cap_name} = false; {self._drop_call(arg, cap_ty)}; }}")
                out.append("    free(e);")
                out.append("}")
                out.append("")

        for fn in self.module.functions:
            if getattr(fn, "is_async_poll", False):
                sname = self._sanitize(fn.name)
                out.append(f"struct __AsyncEnv_{sname} {{")
                out.append("    int32_t _state;")
                emitted_f = {"_state"}
                for lname, lty in fn.locals.items():
                    ls = self._sanitize(lname)
                    if ls in emitted_f or lty in (UNIT, NEVER):
                        continue
                    emitted_f.add(ls)
                    if isinstance(lty, ArrayType):
                        out.append(f"    {self._c_type(lty.element)} {ls}[{max(1, lty.length)}];")
                    else:
                        out.append(f"    {self._c_type(lty)} {ls};")
                for _, dflag, _ in fn.drop_order:
                    fs = self._sanitize(dflag)
                    if fs not in emitted_f:
                        emitted_f.add(fs)
                        out.append(f"    bool {fs};")
                out.append("};")
                out.append(f"static void __async_drop_{sname}(void* raw_env) {{")
                out.append("    if (!raw_env) return;")
                out.append(f"    struct __AsyncEnv_{sname}* e = (struct __AsyncEnv_{sname}*)raw_env;")
                for dvar, dflag, dty in reversed(fn.drop_order):
                    if self._needs_drop(dty):
                        v_s = self._sanitize(dvar)
                        f_s = self._sanitize(dflag)
                        arg = f"e->{v_s}" if isinstance(dty, ArrayType) else f"&e->{v_s}"
                        out.append(f"    if (e->{f_s}) {{ e->{f_s} = false; {self._drop_call(arg, dty)}; }}")
                out.append("    free(e);")
                out.append("}")
        seen_custom_futs = set()
        for fn in self.module.functions:
            for bb in fn.blocks:
                for ins in bb.instrs:
                    if isinstance(ins, IRFuturePack):
                        sn = self._sanitize(ins.obj_ty.name) if isinstance(ins.obj_ty, StructType) else self._mangle(ins.obj_ty)
                        if sn in seen_custom_futs:
                            continue
                        seen_custom_futs.add(sn)
                        ct_obj = self._c_type(ins.obj_ty)
                        poll_c = self._sanitize(ins.poll_method)
                        out.append(f"static int32_t __custom_fut_poll_{sn}(void* raw_env, void* out_val) {{")
                        out.append(f"    {ct_obj}* s = ({ct_obj}*)raw_env;")
                        out.append(f"    {self._c_type(PollType(ins.out_ty))} p = {poll_c}(s, NULL);")
                        out.append("    if (p.tag == 0) {")
                        if ins.out_ty not in (UNIT, NEVER):
                            out.append(f"        if (out_val) *({self._c_type(ins.out_ty)}*)out_val = p.val;")
                        else:
                            out.append("        (void)out_val;")
                        out.append("        return 1;")
                        out.append("    }")
                        out.append("    return 0;")
                        out.append("}")
                        out.append(f"static void __custom_fut_drop_{sn}(void* raw_env) {{")
                        out.append("    if (!raw_env) return;")
                        if self._needs_drop(ins.obj_ty):
                            out.append(f"    {self._drop_call(f'({ct_obj}*)raw_env', ins.obj_ty)};")
                        out.append("    free(raw_env);")
                        out.append("}")
        # FnToClosure trampolines
        for (fn_c, p_c, r_c), wname in self._fn_trampolines.items():
            params_decl = ", ".join(["void* _env_unused"] + [f"{pt} _a{i}" for i, pt in enumerate(p_c)])
            args_pass = ", ".join(f"_a{i}" for i in range(len(p_c)))
            out.append(f"static {r_c} {wname}({params_decl}) {{")
            out.append("    (void)_env_unused;")
            if r_c == "void":
                out.append(f"    {fn_c}({args_pass});")
            else:
                out.append(f"    return {fn_c}({args_pass});")
            out.append("}")
            out.append("")

        # Vtable wrapper functions and static instances
        for vt in self.module.vtables.values():
            tname = self._sanitize(vt.trait_name)
            ckey = self._sanitize(vt.concrete_key)
            concrete_c = self._c_type(vt.concrete_ty)
            drop_fn_name = f"_vt_drop_{tname}_{ckey}"
            out.append(f"static void {drop_fn_name}(void* data_raw) {{")
            if self._needs_drop(vt.concrete_ty):
                out.append(f"    if (data_raw) {{ {self._drop_call(f'(({concrete_c}*)data_raw)', vt.concrete_ty)}; }}")
            else:
                out.append("    (void)data_raw;")
            out.append("}")
            for m in vt.methods:
                rc = self._c_type(m.ret_ty)
                wname = f"_vt_{tname}_{ckey}__{self._sanitize(m.name)}"
                p_decls = ["void* _self_raw"] + [f"{self._c_type(pt)} _a{i}" for i, pt in enumerate(m.param_tys)]
                out.append(f"static {rc} {wname}({', '.join(p_decls)}) {{")
                self_arg = f"*(({concrete_c}*)_self_raw)" if m.takes_self_by_value else f"({concrete_c}*)_self_raw"
                call_args = [self_arg] + [f"_a{i}" for i in range(len(m.param_tys))]
                impl_fn = self._sanitize(m.impl_fn_name)
                if rc == "void":
                    out.append(f"    {impl_fn}({', '.join(call_args)});")
                else:
                    out.append(f"    return {impl_fn}({', '.join(call_args)});")
                out.append("}")
            out.append(f"static const PyRustVTable_{tname} _vtable_{tname}_{ckey} = {{")
            out.append(f"    ._drop = {drop_fn_name},")
            for m in vt.methods:
                mname = self._sanitize(m.name)
                out.append(f"    .{mname} = _vt_{tname}_{ckey}__{mname},")
            out.append("};")
            out.append("")

        # Function bodies
        for fn in self.module.functions:
            out.extend(self._emit_fn(fn))
            out.append("")

        return "\n".join(out)


    def _needs_drop(self, ty: RustType, seen: Optional[set] = None) -> bool:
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
            seen = set() if seen is None else set(seen)
            if ty.name in seen:
                return False
            seen.add(ty.name)
            has_drop_fn = any(f.name == f"{ty.name}__drop" for f in self.module.functions)
            return has_drop_fn or any(self._needs_drop(ft, seen) for ft in ty.fields.values()) or any(
                self._needs_drop(ft, seen) for ft in ty.tuple_fields
            )
        if isinstance(ty, EnumType):
            seen = set() if seen is None else set(seen)
            if ty.name in seen:
                return False
            seen.add(ty.name)
            has_drop_fn = any(f.name == f"{ty.name}__drop" for f in self.module.functions)
            return has_drop_fn or any(
                self._needs_drop(vt, seen)
                for vfields in ty.variants.values()
                for vt in vfields
            )
        return False

    def _collect_drop_types(self, ty: RustType, out: Dict[str, RustType]) -> None:
        if not self._needs_drop(ty):
            return
        key = self._mangle(ty)
        if key in out:
            return
        out[key] = ty
        if isinstance(ty, (BoxType, RcType, ArcType, WeakType, VecType, ArrayType, HashSetType, OptionType, PollType)):
            self._collect_drop_types(ty.element, out)
        elif isinstance(ty, ResultType):
            self._collect_drop_types(ty.ok_type, out)
            self._collect_drop_types(ty.err_type, out)
        elif isinstance(ty, TupleType):
            for e in ty.elements:
                self._collect_drop_types(e, out)
        elif isinstance(ty, HashMapType):
            self._collect_drop_types(ty.key, out)
            self._collect_drop_types(ty.value, out)
        elif isinstance(ty, StructType):
            for ft in ty.fields.values():
                self._collect_drop_types(ft, out)
            for ft in ty.tuple_fields:
                self._collect_drop_types(ft, out)
        elif isinstance(ty, EnumType):
            for vfields in ty.variants.values():
                for vt in vfields:
                    self._collect_drop_types(vt, out)

    def _drop_helper_sig(self, key: str, ty: RustType) -> str:
        if key == "PyRustClosure" or isinstance(ty, ClosureType):
            return f"static void __pyrust_drop_{key}(PyRustClosure* p)"
        if key == "PyRustFuture" or isinstance(ty, FutureType):
            return f"static void __pyrust_drop_{key}(PyRustFuture* p)"
        if isinstance(ty, ArrayType):
            return f"static void __pyrust_drop_{key}({self._c_type(ty.element)}* p)"
        return f"static void __pyrust_drop_{key}({self._c_type(ty)}* p)"

    def _drop_call(self, expr_ptr: str, ty: RustType) -> str:
        return f"__pyrust_drop_{self._mangle(ty)}({expr_ptr})"

    def _emit_drop_helper(self, key: str, ty: RustType, fn_names: set) -> List[str]:
        lines = [self._drop_helper_sig(key, ty) + " {", "    if (!p) return;"]
        if key == "PyRustClosure" or isinstance(ty, ClosureType):
            lines.append("    pyrust_closure_drop(p);")
        elif key == "PyRustFuture" or isinstance(ty, FutureType):
            lines.append("    pyrust_future_drop(p);")
        elif ty == STRING:
            lines.append("    if (*p) { free((void*)*p); *p = NULL; }")
        elif isinstance(ty, BoxType) and isinstance(ty.element, DynTraitType):
            tname = self._sanitize(ty.element.trait_name)
            lines.append("    if (p->data) {")
            lines.append("        if (p->vtable) {")
            lines.append(f"            const PyRustVTable_{tname}* _vt = (const PyRustVTable_{tname}*)p->vtable;")
            lines.append("            if (_vt->_drop) _vt->_drop(p->data);")
            lines.append("        }")
            lines.append("        free(p->data);")
            lines.append("        p->data = NULL;")
            lines.append("    }")
        elif isinstance(ty, BoxType):
            lines.append("    if (*p) {")
            if self._needs_drop(ty.element):
                arg = "*p" if isinstance(ty.element, ArrayType) else "*p"
                lines.append(f"        {self._drop_call(arg, ty.element)};")
            lines.append("        free(*p);")
            lines.append("        *p = NULL;")
            lines.append("    }")
        elif isinstance(ty, (RcType, ArcType)) and isinstance(ty.element, DynTraitType):
            is_arc = isinstance(ty, ArcType)
            tname = self._sanitize(ty.element.trait_name)
            box_c = "PyRustArcBox*" if is_arc else "PyRustRcBox*"
            dec_fn = "pyrust_arc_dec" if is_arc else "pyrust_rc_dec"
            wc_expr = "pyrust_arc_raw_weak_count(_b)" if is_arc else "_b->hdr.rc.weak_count"
            lines.append("    if (p->data) {")
            lines.append(f"        {box_c} _b = ({box_c})p->data;")
            lines.append(f"        if ({dec_fn}(_b)) {{")
            lines.append("            if (p->vtable) {")
            lines.append(f"                const PyRustVTable_{tname}* _vt = (const PyRustVTable_{tname}*)p->vtable;")
            lines.append("                if (_vt->_drop) _vt->_drop(_b->data);")
            lines.append("            }")
            lines.append(f"            if ({wc_expr} == 0) {{")
            lines.append("                free(_b);")
            lines.append("            }")
            lines.append("        }")
            lines.append("        p->data = NULL;")
            lines.append("    }")
        elif isinstance(ty, (RcType, ArcType)):
            is_arc = isinstance(ty, ArcType)
            dec_fn = "pyrust_arc_dec" if is_arc else "pyrust_rc_dec"
            wc_expr = "pyrust_arc_raw_weak_count(*p)" if is_arc else "(*p)->hdr.rc.weak_count"
            elem_c = self._c_type(ty.element)
            lines.append("    if (*p) {")
            lines.append(f"        if ({dec_fn}(*p)) {{")
            if self._needs_drop(ty.element):
                lines.append(f"            {self._drop_call(f'(({elem_c}*)((*p)->data))', ty.element)};")
            lines.append(f"            if ({wc_expr} == 0) {{")
            lines.append("                free(*p);")
            lines.append("            }")
            lines.append("        }")
            lines.append("        *p = NULL;")
            lines.append("    }")
        elif isinstance(ty, WeakType) and isinstance(ty.element, DynTraitType):
            wdec_fn = "pyrust_arc_weak_dec" if ty.is_sync else "pyrust_rc_weak_dec"
            box_c = "PyRustArcBox*" if ty.is_sync else "PyRustRcBox*"
            lines.append("    if (p->data) {")
            lines.append(f"        {wdec_fn}(({box_c})p->data);")
            lines.append("        p->data = NULL;")
            lines.append("    }")
        elif isinstance(ty, WeakType):
            wdec_fn = "pyrust_arc_weak_dec" if ty.is_sync else "pyrust_rc_weak_dec"
            lines.append("    if (*p) {")
            lines.append(f"        {wdec_fn}(*p);")
            lines.append("        *p = NULL;")
            lines.append("    }")
        elif isinstance(ty, VecType):
            lines.append("    if (p->data) {")
            if self._is_dyn_wrapper(ty.element) is not None:
                lines.append("        for (size_t _i = 0; _i < p->len; _i++) {")
                lines.append("            PyRustDyn* _el = (PyRustDyn*)(uintptr_t)p->data[_i];")
                lines.append("            if (_el) {")
                if self._needs_drop(ty.element):
                    lines.append(f"                {self._drop_call('_el', ty.element)};")
                lines.append("                free(_el);")
                lines.append("            }")
                lines.append("        }")
            elif self._needs_drop(ty.element):
                elem_c = self._c_type(ty.element)
                cast_expr = f"({elem_c})(uintptr_t)p->data[_i]" if elem_c.endswith("*") else f"({elem_c})p->data[_i]"
                lines.append("        for (size_t _i = 0; _i < p->len; _i++) {")
                lines.append(f"            {elem_c} _el = {cast_expr};")
                lines.append(f"            {self._drop_call('&_el', ty.element)};")
                lines.append("        }")
            lines.append("        free(p->data);")
            lines.append("        p->data = NULL;")
            lines.append("    }")
            lines.append("    p->len = 0;")
            lines.append("    p->cap = 0;")
        elif isinstance(ty, HashMapType):
            lines.append("    if (p->entries) {")
            if self._needs_drop(ty.key) or self._needs_drop(ty.value):
                lines.append("        for (size_t _i = 0; _i < p->cap; _i++) {")
                lines.append("            if (p->entries[_i].state != 1) continue;")
                if self._needs_drop(ty.key):
                    kc = self._c_type(ty.key)
                    kcast = f"({kc})(uintptr_t)p->entries[_i].key" if kc.endswith("*") else f"({kc})p->entries[_i].key"
                    lines.append(f"            {kc} _k = {kcast};")
                    lines.append(f"            {self._drop_call('&_k', ty.key)};")
                if self._needs_drop(ty.value):
                    vc = self._c_type(ty.value)
                    vcast = f"({vc})(uintptr_t)p->entries[_i].val" if vc.endswith("*") else f"({vc})p->entries[_i].val"
                    lines.append(f"            {vc} _v = {vcast};")
                    lines.append(f"            {self._drop_call('&_v', ty.value)};")
                lines.append("        }")
            lines.append("        free(p->entries);")
            lines.append("        p->entries = NULL;")
            lines.append("    }")
            lines.append("    p->len = 0;")
            lines.append("    p->cap = 0;")
        elif isinstance(ty, HashSetType):
            lines.append("    if (p->items) {")
            if self._needs_drop(ty.element):
                ec = self._c_type(ty.element)
                ecast = f"({ec})(uintptr_t)p->items[_i]" if ec.endswith("*") else f"({ec})p->items[_i]"
                lines.append("        for (size_t _i = 0; _i < p->len; _i++) {")
                lines.append(f"            {ec} _el = {ecast};")
                lines.append(f"            {self._drop_call('&_el', ty.element)};")
                lines.append("        }")
            lines.append("        free(p->items);")
            lines.append("        p->items = NULL;")
            lines.append("    }")
            lines.append("    p->len = 0;")
            lines.append("    p->cap = 0;")
        elif isinstance(ty, StructType):
            lines.append("    if (p->_moved) return;")
            drop_fn = self._sanitize(f"{ty.name}__drop")
            if drop_fn in fn_names:
                cast_p = f"(struct {ty.name}*)p" if ty.type_args else "p"
                lines.append(f"    {drop_fn}({cast_p});")
            if ty.is_tuple_struct:
                for i, ft in enumerate(ty.tuple_fields):
                    if self._needs_drop(ft):
                        arg = f"p->_{i}" if isinstance(ft, ArrayType) else f"&p->_{i}"
                        lines.append(f"    {self._drop_call(arg, ft)};")
            else:
                for fname, ft in ty.fields.items():
                    if self._needs_drop(ft):
                        arg = f"p->{fname}" if isinstance(ft, ArrayType) else f"&p->{fname}"
                        lines.append(f"    {self._drop_call(arg, ft)};")
            lines.append("    p->_moved = true;")
        elif isinstance(ty, EnumType):
            lines.append("    if (p->_moved) return;")
            drop_fn = self._sanitize(f"{ty.name}__drop")
            if drop_fn in fn_names:
                lines.append(f"    {drop_fn}(p);")
            cases = []
            for idx, (vname, vfields) in enumerate(ty.variants.items()):
                if any(self._needs_drop(vt) for vt in vfields):
                    case_lines = [f"        case {idx}:"]
                    for fi, vt in enumerate(vfields):
                        if self._needs_drop(vt):
                            arg = f"p->data.{vname}.f{fi}" if isinstance(vt, ArrayType) else f"&p->data.{vname}.f{fi}"
                            case_lines.append(f"            {self._drop_call(arg, vt)};")
                    case_lines.append("            break;")
                    cases.extend(case_lines)
            if cases:
                lines.append("    switch (p->tag) {")
                lines.extend(cases)
                lines.append("        default: break;")
                lines.append("    }")
            lines.append("    p->tag = -1;")
            lines.append("    p->_moved = true;")
        elif isinstance(ty, OptionType):
            if self._needs_drop(ty.element):
                arg = "p->val" if isinstance(ty.element, ArrayType) else "&p->val"
                lines.append(f"    if (p->tag == 1) {{ {self._drop_call(arg, ty.element)}; p->tag = 0; }}")
        elif isinstance(ty, PollType):
            if ty.element not in (UNIT, NEVER) and self._needs_drop(ty.element):
                arg = "p->val" if isinstance(ty.element, ArrayType) else "&p->val"
                lines.append(f"    if (p->tag == 0) {{ {self._drop_call(arg, ty.element)}; p->tag = 1; }}")
        elif isinstance(ty, ResultType):
            lines.append("    if (p->tag == 0) {")
            if self._needs_drop(ty.ok_type):
                arg = "p->data.ok" if isinstance(ty.ok_type, ArrayType) else "&p->data.ok"
                lines.append(f"        {self._drop_call(arg, ty.ok_type)};")
            lines.append("    } else if (p->tag == 1) {")
            if self._needs_drop(ty.err_type):
                arg = "p->data.err" if isinstance(ty.err_type, ArrayType) else "&p->data.err"
                lines.append(f"        {self._drop_call(arg, ty.err_type)};")
            lines.append("    }")
            lines.append("    p->tag = -1;")
        elif isinstance(ty, TupleType):
            for idx, et in enumerate(ty.elements):
                if self._needs_drop(et):
                    arg = f"p->_{idx}" if isinstance(et, ArrayType) else f"&p->_{idx}"
                    lines.append(f"    {self._drop_call(arg, et)};")
        elif isinstance(ty, ArrayType):
            if self._needs_drop(ty.element):
                lines.append(f"    for (size_t _i = 0; _i < {ty.length}; _i++) {{")
                arg = "p[_i]" if isinstance(ty.element, ArrayType) else "&p[_i]"
                lines.append(f"        {self._drop_call(arg, ty.element)};")
                lines.append("    }")
        lines.append("}")
        return lines

    def _fn_signature(self, fn: IRFunction) -> str:
        if getattr(fn, "is_async_poll", False):
            return f"static int32_t {self._sanitize(fn.name)}(void* __env_raw, void* __out_val)" 
        prev_bounds = self._cur_fn_trait_bounds
        self._cur_fn_trait_bounds = dict(getattr(fn, "fn_trait_bounds", {}) or {})
        is_main = fn.name == "main"
        ret = "int" if is_main else self._c_type(fn.ret_type)
        p_parts = []
        if getattr(fn, "is_closure", False):
            p_parts.append("void* __env_raw")
        p_parts.extend(f"{self._c_type(pt)} {self._sanitize(pn)}" for pn, pt in fn.params)
        params = ", ".join(p_parts) if p_parts else "void"
        self._cur_fn_trait_bounds = prev_bounds
        return f"{ret} {self._sanitize(fn.name)}({params})"

    def _emit_fn(self, fn: IRFunction) -> List[str]:
        self._cur_fn_trait_bounds = dict(getattr(fn, "fn_trait_bounds", {}) or {})
        self._cur_fn_obj = fn
        self._cur_locals = dict(fn.locals)
        for pn, pt in fn.params:
            self._cur_locals[pn] = pt
        is_main = fn.name == "main"
        has_catch_unwind = self.panic_mode == "unwind" and any(
            isinstance(ins, IRCall)
            and ins.func_name in ("__catch_unwind", "__catch_unwind_closure")
            for bb in fn.blocks
            for ins in bb.instrs
        )
        addressed_locals = {
            ins.var_name
            for bb in fn.blocks
            for ins in bb.instrs
            if isinstance(ins, IRAddrOf)
        }
        lines = [self._fn_signature(fn) + " {"]
        param_names = {self._sanitize(pn) for pn, _ in fn.params}
        # Declare locals
        declared = set(param_names)
        if getattr(fn, "is_async_poll", False):
            sname = self._sanitize(fn.name)
            lines.append(f"    struct __AsyncEnv_{sname}* __env = (struct __AsyncEnv_{sname}*)__env_raw; (void)__env; (void)__out_val;")
            declared_async = set()
            for lname, lty in fn.locals.items():
                ls = self._sanitize(lname)
                if ls in declared_async or lty in (UNIT, NEVER):
                    continue
                declared_async.add(ls)
                declared.add(ls)
                ct = self._c_type(lty)
                if isinstance(lty, ArrayType):
                    lines.append(f"    {self._c_type(lty.element)} {ls}_buf[{max(1, lty.length)}];")
                    lines.append(f"    memcpy({ls}_buf, __env->{ls}, sizeof({ls}_buf));")
                    lines.append(f"    {ct} {ls} = {ls}_buf; (void){ls};")
                else:
                    lines.append(f"    {ct} {ls} = __env->{ls}; (void){ls};")
            for _, dflag, _ in fn.drop_order:
                fs = self._sanitize(dflag)
                if fs not in declared_async:
                    declared_async.add(fs)
                    declared.add(fs)
                    vol = "volatile " if self.panic_mode == "unwind" else ""
                    lines.append(f"    {vol}bool {fs} = __env->{fs}; (void){fs};")
        if getattr(fn, "is_closure", False):
            if getattr(fn, "closure_captures", ()):
                sname = self._sanitize(fn.name)
                lines.append(f"    struct __ClosureEnv_{sname}* __env = (struct __ClosureEnv_{sname}*)__env_raw; (void)__env;")
            else:
                lines.append("    (void)__env_raw;")
        for pn, _ in fn.params:
            lines.append(f"    (void){self._sanitize(pn)};")
        for lname, lty in fn.locals.items():
            sname = self._sanitize(lname)
            if sname in declared or lty in (UNIT, NEVER):
                continue
            declared.add(sname)
            ct = self._c_type(lty)
            if isinstance(lty, ArrayType):
                lines.append(f"    {self._c_type(lty.element)} {sname}_buf[{max(1, lty.length)}] = {{0}};")
                lines.append(f"    {ct} {sname} = {sname}_buf; (void){sname};")
            elif ct.startswith("struct ") or ct.startswith("PyRust"):
                lines.append(f"    {ct} {sname} = {{0}}; (void){sname};")
            else:
                vol = "volatile " if (self.panic_mode == "unwind" and (sname.startswith("__drop_") or sname.startswith("__tdrop_"))) else ""
                if has_catch_unwind and lname not in addressed_locals and isinstance(lty, PrimitiveType):
                    # C makes modified non-volatile locals indeterminate after longjmp.
                    vol = "volatile "
                lines.append(f"    {vol}{ct} {sname} = 0; (void){sname};")

        self._has_unwind_frame = (self.panic_mode == "unwind")
        if self._has_unwind_frame:
            lines.append("    PyRustUnwindFrame _uw;")
            lines.append("    _uw.prev = pyrust_unwind_top;")
            lines.append("    pyrust_unwind_top = &_uw;")
            lines.append("    if (setjmp(_uw.buf) != 0) {")
            lines.append("        pyrust_unwind_top = _uw.prev;")
            for dvar, dflag, dty in reversed(fn.drop_order):
                if self._needs_drop(dty):
                    v_s = self._sanitize(dvar)
                    f_s = self._sanitize(dflag)
                    arg = v_s if isinstance(dty, ArrayType) else f"&{v_s}"
                    if getattr(fn, "is_async_poll", False):
                        lines.append(f"        if ({f_s}) {{ {f_s} = false; __env->{f_s} = false; {self._drop_call(arg, dty)}; }}")
                    else:
                        lines.append(f"        if ({f_s}) {{ {f_s} = false; {self._drop_call(arg, dty)}; }}")
            lines.append("        if (pyrust_unwind_top) longjmp(pyrust_unwind_top->buf, 1);")
            lines.append(r'        fprintf(stderr, "thread \'main\' panicked at \'%s\'\n", pyrust_panic_msg);')
            lines.append("        exit(101);")
            lines.append("    }")

        used_labels = set()
        for bb in fn.blocks:
            for ins in bb.instrs:
                if isinstance(ins, IRJump):
                    used_labels.add(ins.target)
                elif isinstance(ins, IRBranch):
                    used_labels.add(ins.true_target)
                    used_labels.add(ins.false_target)

        for bb in fn.blocks:
            if bb.label in used_labels:
                lines.append(f"{bb.label}: ;")
            for ins in bb.instrs:
                lines.extend(self._emit_instr(ins, is_main))
        if is_main:
            if self._has_unwind_frame:
                lines.append("    pyrust_unwind_top = _uw.prev;")
            lines.append("    return 0;")
        elif getattr(fn, "is_async_poll", False):
            lines.append("    return 0;")
        elif fn.ret_type not in (UNIT, NEVER):
            last_bb = fn.blocks[-1] if fn.blocks else None
            if last_bb is None or not last_bb.instrs or not isinstance(last_bb.instrs[-1], IRReturn):
                ret_c = self._c_type(fn.ret_type)
                if ret_c.startswith("struct ") or ret_c.startswith("PyRust"):
                    lines.append(f"    {ret_c} _ret_zero = {{0}}; return _ret_zero;")
                else:
                    lines.append("    return 0;")
        lines.append("}")
        return lines

    def _emit_instr(self, ins: object, is_main: bool) -> List[str]:
        if isinstance(ins, IRConst):
            if ins.ty in (UNIT, NEVER):
                return []
            d = self._sanitize(ins.dest)
            if isinstance(ins.ty, (ClosureType, FnType)) and isinstance(ins.value, str):
                return [f"    {d} = (void*){self._sanitize(ins.value)};"]
            ct = self._c_type(ins.ty)
            if (ct.startswith("struct ") or ct.startswith("PyRust")) and ins.value == 0:
                return [f"    memset(&{d}, 0, sizeof({d}));"]
            v = self._c_literal(ins.value, ins.ty)
            if ins.ty == STRING:
                return [f"    {d} = pyrust_str_clone({v});"]
            return [f"    {d} = {v};"]

        if isinstance(ins, IRCopy):
            if ins.ty in (UNIT, NEVER):
                return []
            return [f"    {self._sanitize(ins.dest)} = {self._sanitize(ins.src)};"]

        if isinstance(ins, IRUnOp):
            return [f"    {self._sanitize(ins.dest)} = {ins.op}{self._sanitize(ins.operand)};"]

        if isinstance(ins, IRBinOp):
            lty = getattr(self, "_cur_locals", {}).get(ins.left)
            if ins.op in ("==", "!=") and (lty == STRING or lty == STR or (isinstance(lty, RefType) and lty.inner == STR)):
                cmp_res = "== 0" if ins.op == "==" else "!= 0"
                return [f"    {self._sanitize(ins.dest)} = (strcmp({self._sanitize(ins.left)}, {self._sanitize(ins.right)}) {cmp_res});"]
            return [f"    {self._sanitize(ins.dest)} = ({self._sanitize(ins.left)} {ins.op} {self._sanitize(ins.right)});"]

        if isinstance(ins, IRCast):
            return [f"    {self._sanitize(ins.dest)} = ({self._c_type(ins.target_ty)}){self._sanitize(ins.src)};"]

        if isinstance(ins, IRAddrOf):
            return [f"    {self._sanitize(ins.dest)} = &{self._sanitize(ins.var_name)};"]

        if isinstance(ins, IRLoad):
            ptr_ty = self._cur_locals.get(ins.ptr)
            if isinstance(ptr_ty, (RcType, ArcType)):
                elem_c = self._c_type(ptr_ty.element)
                return [f"    {self._sanitize(ins.dest)} = *(({elem_c}*)({self._sanitize(ins.ptr)}->data));"]
            return [f"    {self._sanitize(ins.dest)} = *{self._sanitize(ins.ptr)};"]

        if isinstance(ins, IRStore):
            return [f"    *{self._sanitize(ins.ptr)} = {self._sanitize(ins.value)};"]

        if isinstance(ins, IRStructInit):
            d = self._sanitize(ins.dest)
            out = []
            for fname, fval in ins.fields:
                out.append(f"    {d}.{fname} = {self._sanitize(fval)};")
            return out

        if isinstance(ins, IRFieldGet):
            d = self._sanitize(ins.dest)
            obj = self._sanitize(ins.obj)
            fn = f"_{ins.field_name}" if ins.field_name.isdigit() else ins.field_name
            if isinstance(ins.obj_ty, (RcType, ArcType)):
                elem_c = self._c_type(ins.obj_ty.element)
                return [f"    {d} = (({elem_c}*)({obj}->data))->{fn};"]
            op = "->" if isinstance(ins.obj_ty, (RefType, BoxType)) else "."
            return [f"    {d} = {obj}{op}{fn};"]

        if isinstance(ins, IRFieldSet):
            obj = self._sanitize(ins.obj)
            op = "->" if isinstance(ins.obj_ty, RefType) else "."
            fn = f"_{ins.field_name}" if ins.field_name.isdigit() else ins.field_name
            return [f"    {obj}{op}{fn} = {self._sanitize(ins.value)};"]

        if isinstance(ins, IRTupleInit):
            d = self._sanitize(ins.dest)
            return [f"    {d}._{i} = {self._sanitize(el)};" for i, el in enumerate(ins.elements)]

        if isinstance(ins, IRArrayInit):
            d = self._sanitize(ins.dest)
            return [f"    {d}[{i}] = {self._sanitize(el)};" for i, el in enumerate(ins.elements)]

        if isinstance(ins, IRIndexGet):
            obj = self._sanitize(ins.obj)
            idx = self._sanitize(ins.index)
            if isinstance(ins.obj_ty, VecType):
                if self._is_dyn_wrapper(ins.ty) is not None:
                    return [f"    {self._sanitize(ins.dest)} = *((PyRustDyn*)(uintptr_t){obj}.data[{idx}]);"]
                return [f"    {self._sanitize(ins.dest)} = ({self._c_type(ins.ty)}){obj}.data[{idx}];"]
            return [f"    {self._sanitize(ins.dest)} = {obj}[{idx}];"]

        if isinstance(ins, IRIndexSet):
            obj = self._sanitize(ins.obj)
            idx = self._sanitize(ins.index)
            val = self._sanitize(ins.value)
            if isinstance(ins.obj_ty, VecType):
                if self._is_dyn_wrapper(ins.ty) is not None:
                    return [f"    *((PyRustDyn*)(uintptr_t){obj}.data[{idx}]) = {val};"]
                return [f"    {obj}.data[{idx}] = (int64_t){val};"]
            return [f"    {obj}[{idx}] = {val};"]

        if isinstance(ins, IREnumInit):
            d = self._sanitize(ins.dest)
            out = [f"    {d}.tag = {ins.tag};"]
            if isinstance(ins.ty, (OptionType, PollType)):
                if ins.payload:
                    out.append(f"    {d}.val = {self._sanitize(ins.payload[0])};")
            elif isinstance(ins.ty, ResultType):
                if ins.payload:
                    fld = "ok" if ins.variant == "Ok" else "err"
                    out.append(f"    {d}.data.{fld} = {self._sanitize(ins.payload[0])};")
            else:
                for idx, pv in enumerate(ins.payload):
                    out.append(f"    {d}.data.{ins.variant}.f{idx} = {self._sanitize(pv)};")
            return out

        if isinstance(ins, IREnumTag):
            return [f"    {self._sanitize(ins.dest)} = {self._sanitize(ins.obj)}.tag;"]

        if isinstance(ins, IREnumPayload):
            if ins.ty in (UNIT, NEVER):
                return []
            d = self._sanitize(ins.dest)
            obj = self._sanitize(ins.obj)
            if isinstance(ins.obj_ty, (OptionType, PollType)):
                return [f"    {d} = {obj}.val;"]
            if isinstance(ins.obj_ty, ResultType):
                fld = "ok" if ins.variant == "Ok" else "err"
                return [f"    {d} = {obj}.data.{fld};"]
            return [f"    {d} = {obj}.data.{ins.variant}.f{ins.index};"]

        if isinstance(ins, IRCall):
            args_s = ", ".join(self._sanitize(a) for a in ins.args)
            if ins.func_name == "__vec_new":
                return [f"    {self._sanitize(ins.dest)} = pyrust_vec_new();"] if ins.dest else []
            if ins.func_name == "__box_new":
                if ins.dest and isinstance(ins.ty, BoxType):
                    elem_c = self._c_type(ins.ty.element)
                    d = self._sanitize(ins.dest)
                    a0 = self._sanitize(ins.args[0]) if ins.args else "0"
                    return [f"    {d} = ({elem_c}*)malloc(sizeof({elem_c}));", f"    *{d} = {a0};"]
                return []
            if ins.func_name in ("__rc_new", "__arc_new"):
                if ins.dest and isinstance(ins.ty, (RcType, ArcType)):
                    elem_c = self._c_type(ins.ty.element)
                    d = self._sanitize(ins.dest)
                    a0 = self._sanitize(ins.args[0]) if ins.args else "0"
                    new_fn = "pyrust_arc_new" if ins.func_name == "__arc_new" else "pyrust_rc_new"
                    return [f"    {{ {elem_c} _rc_tmp = {a0}; {d} = {new_fn}(sizeof({elem_c}), &_rc_tmp); }}"]
                return []
            if ins.func_name in ("__rc_clone", "__arc_clone"):
                if ins.dest and ins.args:
                    a0 = self._sanitize(ins.args[0])
                    arg_ty = self._cur_locals.get(ins.args[0])
                    inner_arg_ty = arg_ty.inner if isinstance(arg_ty, RefType) else arg_ty
                    ptr_expr = f"(*{a0})" if isinstance(arg_ty, RefType) else a0
                    cl_fn = "pyrust_arc_clone" if ins.func_name == "__arc_clone" else "pyrust_rc_clone"
                    if isinstance(inner_arg_ty, (RcType, ArcType)) and isinstance(inner_arg_ty.element, DynTraitType):
                        box_c = "PyRustArcBox*" if ins.func_name == "__arc_clone" else "PyRustRcBox*"
                        return [f"    {self._sanitize(ins.dest)} = (PyRustDyn){{ (void*){cl_fn}(({box_c}){ptr_expr}.data), {ptr_expr}.vtable }};"]
                    return [f"    {self._sanitize(ins.dest)} = {cl_fn}({ptr_expr});"]
                return []
            if ins.func_name in ("__rc_strong_count", "__arc_strong_count"):
                if ins.dest and ins.args:
                    a0 = self._sanitize(ins.args[0])
                    arg_ty = self._cur_locals.get(ins.args[0])
                    inner_arg_ty = arg_ty.inner if isinstance(arg_ty, RefType) else arg_ty
                    ptr_expr = f"(*{a0})" if isinstance(arg_ty, RefType) else a0
                    sc_fn = "pyrust_arc_strong_count" if ins.func_name == "__arc_strong_count" else "pyrust_rc_strong_count"
                    if self._is_dyn_wrapper(inner_arg_ty) is not None:
                        box_c = "const PyRustArcBox*" if ins.func_name == "__arc_strong_count" else "const PyRustRcBox*"
                        return [f"    {self._sanitize(ins.dest)} = {sc_fn}(({box_c}){ptr_expr}.data);"]
                    return [f"    {self._sanitize(ins.dest)} = {sc_fn}({ptr_expr});"]
                return []
            if ins.func_name in ("__rc_downgrade", "__arc_downgrade"):
                if ins.dest and ins.args:
                    a0 = self._sanitize(ins.args[0])
                    arg_ty = self._cur_locals.get(ins.args[0])
                    inner_arg_ty = arg_ty.inner if isinstance(arg_ty, RefType) else arg_ty
                    ptr_expr = f"(*{a0})" if isinstance(arg_ty, RefType) else a0
                    fn_dg = "pyrust_arc_downgrade" if ins.func_name == "__arc_downgrade" else "pyrust_rc_downgrade"
                    if self._is_dyn_wrapper(inner_arg_ty) is not None:
                        box_c = "PyRustArcBox*" if ins.func_name == "__arc_downgrade" else "PyRustRcBox*"
                        return [f"    {self._sanitize(ins.dest)} = (PyRustDyn){{ (void*){fn_dg}(({box_c}){ptr_expr}.data), {ptr_expr}.vtable }};"]
                    return [f"    {self._sanitize(ins.dest)} = {fn_dg}({ptr_expr});"]
                return []
            if ins.func_name in ("__rc_weak_count", "__arc_weak_count"):
                if ins.dest and ins.args:
                    a0 = self._sanitize(ins.args[0])
                    arg_ty = self._cur_locals.get(ins.args[0])
                    inner_arg_ty = arg_ty.inner if isinstance(arg_ty, RefType) else arg_ty
                    ptr_expr = f"(*{a0})" if isinstance(arg_ty, RefType) else a0
                    fn_wc = "pyrust_arc_weak_count" if ins.func_name == "__arc_weak_count" else "pyrust_rc_weak_count"
                    if self._is_dyn_wrapper(inner_arg_ty) is not None:
                        box_c = "const PyRustArcBox*" if ins.func_name == "__arc_weak_count" else "const PyRustRcBox*"
                        return [f"    {self._sanitize(ins.dest)} = {fn_wc}(({box_c}){ptr_expr}.data);"]
                    return [f"    {self._sanitize(ins.dest)} = {fn_wc}({ptr_expr});"]
                return []
            if ins.func_name == "__weak_new":
                return [f"    {self._sanitize(ins.dest)} = NULL;"] if ins.dest else []
            if ins.func_name in ("__rc_weak_clone", "__arc_weak_clone"):
                if ins.dest and ins.args:
                    a0 = self._sanitize(ins.args[0])
                    arg_ty = self._cur_locals.get(ins.args[0])
                    ptr_expr = f"(*{a0})" if isinstance(arg_ty, RefType) else a0
                    fn_dg = "pyrust_arc_downgrade" if ins.func_name == "__arc_weak_clone" else "pyrust_rc_downgrade"
                    return [f"    {self._sanitize(ins.dest)} = {fn_dg}({ptr_expr});"]
                return []
            if ins.func_name in ("__catch_unwind", "__catch_unwind_closure"):
                if ins.dest and ins.args and isinstance(ins.ty, ResultType):
                    d = self._sanitize(ins.dest)
                    cl = self._sanitize(ins.args[0])
                    ok_ty = ins.ty.ok_type
                    ok_c = self._c_type(ok_ty)
                    out_cw = [
                        "    {",
                        "        PyRustUnwindFrame _cw;",
                        "        _cw.prev = pyrust_unwind_top;",
                        "        pyrust_unwind_top = &_cw;",
                        "        if (setjmp(_cw.buf) == 0) {",
                    ]
                    if ok_ty in (UNIT, NEVER):
                        out_cw.append(f"            ((void(*)(void*)){cl}.fn)({cl}.env);")
                        out_cw.append("            pyrust_unwind_top = _cw.prev;")
                        out_cw.append(f"            {d}.tag = 0;")
                    else:
                        out_cw.append(f"            {ok_c} _cw_res = (({ok_c}(*)(void*)){cl}.fn)({cl}.env);")
                        out_cw.append("            pyrust_unwind_top = _cw.prev;")
                        out_cw.append(f"            {d}.tag = 0;")
                        out_cw.append(f"            {d}.data.ok = _cw_res;")
                    out_cw.extend([
                        "        } else {",
                        "            pyrust_unwind_top = _cw.prev;",
                        f"            {d}.tag = 1;",
                        f"            {d}.data.err = {('pyrust_str_clone(pyrust_panic_msg)' if ins.ty.err_type == STRING else 'pyrust_panic_msg')};",
                        "        }",
                        f"        pyrust_closure_drop(&{cl});",
                        "    }",
                    ])
                    return out_cw
                return []
            if ins.func_name == "__hashmap_new":
                if ins.dest:
                    is_str = isinstance(ins.ty, HashMapType) and (
                        ins.ty.key == STRING or ins.ty.key == STR or (isinstance(ins.ty.key, RefType) and ins.ty.key.inner == STR)
                    )
                    fn_hm = "pyrust_hashmap_new_str" if is_str else "pyrust_hashmap_new"
                    return [f"    {self._sanitize(ins.dest)} = {fn_hm}();"]
                return []
            if ins.func_name == "__hashset_new":
                if ins.dest:
                    is_str = isinstance(ins.ty, HashSetType) and (
                        ins.ty.element == STRING or ins.ty.element == STR or (isinstance(ins.ty.element, RefType) and ins.ty.element.inner == STR)
                    )
                    fn_hs = "pyrust_hashset_new_str" if is_str else "pyrust_hashset_new"
                    return [f"    {self._sanitize(ins.dest)} = {fn_hs}();"]
                return []
            if ins.func_name == "__str_to_string":
                return [f"    {self._sanitize(ins.dest)} = pyrust_str_clone({args_s});"] if ins.dest else []
            if ins.func_name == "__string_new":
                return [f"    {self._sanitize(ins.dest)} = pyrust_str_clone(\"\");"] if ins.dest else []
            fn_c = self._sanitize(ins.func_name)
            if ins.dest and ins.ty not in (UNIT, NEVER):
                return [f"    {self._sanitize(ins.dest)} = {fn_c}({args_s});"]
            return [f"    {fn_c}({args_s});"]

        if isinstance(ins, IRClosureInit):
            d = self._sanitize(ins.dest)
            fn_c = self._sanitize(ins.fn_name)
            if ins.captures:
                lines_ci = ["    {", f"        struct __ClosureEnv_{fn_c}* _e = (struct __ClosureEnv_{fn_c}*)calloc(1, sizeof(struct __ClosureEnv_{fn_c}));"]
                for cap_name, val_or_ptr, cap_ty, mode in ins.captures:
                    vp_c = self._sanitize(val_or_ptr)
                    lines_ci.append(f"        _e->{cap_name} = {vp_c};")
                    if mode == "move":
                        lines_ci.append(f"        _e->_alive_{cap_name} = true;")
                lines_ci.append(f"        {d} = (PyRustClosure){{ (void*){fn_c}, (void*)_e, __closure_drop_{fn_c}, true }};")
                lines_ci.append("    }")
                return lines_ci
            return [f"    {d} = (PyRustClosure){{ (void*){fn_c}, NULL, NULL, false }};"]

        if isinstance(ins, IRFnToClosure):
            d = self._sanitize(ins.dest)
            if isinstance(ins.ty, (FnType, ClosureType)):
                p_c = tuple(self._c_type(pt) for pt in ins.ty.params)
                r_c = self._c_type(ins.ty.ret_type)
            else:
                p_c, r_c = (), "void"
            wname = self._fn_trampolines[(self._sanitize(ins.fn_name), p_c, r_c)]
            return [f"    {d} = (PyRustClosure){{ (void*){wname}, NULL, NULL, false }};"]

        if isinstance(ins, IRClosureCall):
            cl = self._sanitize(ins.closure_var)
            ret_c = self._c_type(ins.ty)
            p_types = ", ".join(["void*"] + [self._c_type(at) for at in ins.arg_tys])
            c_args = ", ".join([f"{cl}.env"] + [self._sanitize(a) for a in ins.args])
            call_expr = f"(({ret_c}(*)({p_types})){cl}.fn)({c_args})"
            if ins.dest and ins.ty not in (UNIT, NEVER):
                return [f"    {self._sanitize(ins.dest)} = {call_expr};"]
            return [f"    {call_expr};"]

        if isinstance(ins, IRClosureEnvGet):
            d = self._sanitize(ins.dest)
            if ins.mode in ("ref", "mut_ref"):
                return [f"    {d} = *(__env->{ins.cap_name});"]
            return [f"    {d} = __env->{ins.cap_name};"]

        if isinstance(ins, IRClosureEnvGetPtr):
            d = self._sanitize(ins.dest)
            if ins.mode in ("ref", "mut_ref"):
                return [f"    {d} = __env->{ins.cap_name};"]
            return [f"    {d} = &(__env->{ins.cap_name});"]

        if isinstance(ins, IRClosureEnvSet):
            v = self._sanitize(ins.value)
            if ins.mode in ("ref", "mut_ref"):
                return [f"    *(__env->{ins.cap_name}) = {v};"]
            return [f"    __env->{ins.cap_name} = {v};"]

        if isinstance(ins, IRClosureEnvConsumed):
            return [f"    __env->_alive_{ins.cap_name} = false;"]

        if isinstance(ins, IRDynPack):
            d = self._sanitize(ins.dest)
            s = self._sanitize(ins.src)
            dt = ins.dyn_ty
            if isinstance(dt, RefType):
                dt = dt.inner
            elif isinstance(dt, (BoxType, RcType, ArcType, WeakType)):
                dt = dt.element
            tname = self._sanitize(dt.trait_name) if isinstance(dt, DynTraitType) else ""
            ckey = self._sanitize(ins.concrete_key)
            return [
                f"    {d}.data = (void*)(uintptr_t){s};",
                f"    {d}.vtable = (const void*)&_vtable_{tname}_{ckey};",
            ]

        if isinstance(ins, IRDynCall):
            rec = self._sanitize(ins.receiver)
            tname = self._sanitize(ins.dyn_ty.trait_name)
            vt_expr = f"((const PyRustVTable_{tname}*){rec}.vtable)"
            if isinstance(ins.receiver_ty, RcType):
                self_ptr = f"(void*)(((PyRustRcBox*){rec}.data)->data)"
            elif isinstance(ins.receiver_ty, ArcType):
                self_ptr = f"(void*)(((PyRustArcBox*){rec}.data)->data)"
            else:
                self_ptr = f"{rec}.data"
            c_args = [self_ptr] + [self._sanitize(a) for a in ins.args]
            mname = self._sanitize(ins.method)
            if ins.dest:
                return [f"    {self._sanitize(ins.dest)} = {vt_expr}->{mname}({', '.join(c_args)});"]
            return [f"    {vt_expr}->{mname}({', '.join(c_args)});"]

        if isinstance(ins, IRMethodCall):
            rec = self._sanitize(ins.receiver)
            if isinstance(ins.rec_ty, RcType) and isinstance(ins.rec_ty.element, DynTraitType):
                d = self._sanitize(ins.dest) if ins.dest else ""
                if ins.method == "clone" and ins.dest:
                    return [f"    {d} = (PyRustDyn){{ (void*)pyrust_rc_clone((PyRustRcBox*){rec}.data), {rec}.vtable }};"]
                if ins.method == "downgrade" and ins.dest:
                    return [f"    {d} = (PyRustDyn){{ (void*)pyrust_rc_downgrade((PyRustRcBox*){rec}.data), {rec}.vtable }};"]
                if ins.method == "strong_count" and ins.dest:
                    return [f"    {d} = pyrust_rc_strong_count((const PyRustRcBox*){rec}.data);"]
                if ins.method == "weak_count" and ins.dest:
                    return [f"    {d} = pyrust_rc_weak_count((const PyRustRcBox*){rec}.data);"]
            if isinstance(ins.rec_ty, ArcType) and isinstance(ins.rec_ty.element, DynTraitType):
                d = self._sanitize(ins.dest) if ins.dest else ""
                if ins.method == "clone" and ins.dest:
                    return [f"    {d} = (PyRustDyn){{ (void*)pyrust_arc_clone((PyRustArcBox*){rec}.data), {rec}.vtable }};"]
                if ins.method == "downgrade" and ins.dest:
                    return [f"    {d} = (PyRustDyn){{ (void*)pyrust_arc_downgrade((PyRustArcBox*){rec}.data), {rec}.vtable }};"]
                if ins.method == "strong_count" and ins.dest:
                    return [f"    {d} = pyrust_arc_strong_count((const PyRustArcBox*){rec}.data);"]
                if ins.method == "weak_count" and ins.dest:
                    return [f"    {d} = pyrust_arc_weak_count((const PyRustArcBox*){rec}.data);"]
            if isinstance(ins.rec_ty, WeakType) and isinstance(ins.rec_ty.element, DynTraitType):
                d = self._sanitize(ins.dest) if ins.dest else ""
                box_c = "PyRustArcBox*" if ins.rec_ty.is_sync else "PyRustRcBox*"
                if ins.method == "clone" and ins.dest:
                    fn_dg = "pyrust_arc_downgrade" if ins.rec_ty.is_sync else "pyrust_rc_downgrade"
                    return [f"    {d} = (PyRustDyn){{ (void*){fn_dg}(({box_c}){rec}.data), {rec}.vtable }};"]
                if ins.method == "strong_count" and ins.dest:
                    fn_sc = "pyrust_arc_strong_count" if ins.rec_ty.is_sync else "pyrust_rc_strong_count"
                    return [f"    {d} = {fn_sc}(({box_c}){rec}.data);"]
                if ins.method == "weak_count" and ins.dest:
                    fn_wc = "pyrust_arc_weak_count" if ins.rec_ty.is_sync else "pyrust_rc_weak_count"
                    return [f"    {d} = {fn_wc}(({box_c}){rec}.data);"]
                if ins.method == "upgrade" and ins.dest:
                    up_fn = "pyrust_arc_upgrade" if ins.rec_ty.is_sync else "pyrust_rc_upgrade"
                    return [
                        f"    {{ {box_c} _up = {up_fn}(({box_c}){rec}.data); if (_up) {{ {d}.tag = 1; {d}.val = (PyRustDyn){{ (void*)_up, {rec}.vtable }}; }} else {{ {d}.tag = 0; }} }}"
                    ]
            if isinstance(ins.rec_ty, RcType) and ins.method == "clone" and ins.dest:
                return [f"    {self._sanitize(ins.dest)} = pyrust_rc_clone({rec});"]
            if isinstance(ins.rec_ty, ArcType) and ins.method == "clone" and ins.dest:
                return [f"    {self._sanitize(ins.dest)} = pyrust_arc_clone({rec});"]
            if isinstance(ins.rec_ty, RcType):
                if ins.method == "downgrade" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_rc_downgrade({rec});"]
                if ins.method == "strong_count" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_rc_strong_count({rec});"]
                if ins.method == "weak_count" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_rc_weak_count({rec});"]
            if isinstance(ins.rec_ty, ArcType):
                if ins.method == "downgrade" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_arc_downgrade({rec});"]
                if ins.method == "strong_count" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_arc_strong_count({rec});"]
                if ins.method == "weak_count" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_arc_weak_count({rec});"]
            if isinstance(ins.rec_ty, WeakType):
                if ins.method == "clone" and ins.dest:
                    fn_dg = "pyrust_arc_downgrade" if ins.rec_ty.is_sync else "pyrust_rc_downgrade"
                    return [f"    {self._sanitize(ins.dest)} = {fn_dg}({rec});"]
                if ins.method == "strong_count" and ins.dest:
                    fn_sc = "pyrust_arc_strong_count" if ins.rec_ty.is_sync else "pyrust_rc_strong_count"
                    return [f"    {self._sanitize(ins.dest)} = {fn_sc}({rec});"]
                if ins.method == "weak_count" and ins.dest:
                    fn_wc = "pyrust_arc_weak_count" if ins.rec_ty.is_sync else "pyrust_rc_weak_count"
                    return [f"    {self._sanitize(ins.dest)} = {fn_wc}({rec});"]
                if ins.method == "upgrade" and ins.dest:
                    d = self._sanitize(ins.dest)
                    up_fn = "pyrust_arc_upgrade" if ins.rec_ty.is_sync else "pyrust_rc_upgrade"
                    ptr_c = "PyRustArcBox*" if ins.rec_ty.is_sync else "PyRustRcBox*"
                    return [
                        f"    {{ {ptr_c} _up = {up_fn}({rec}); if (_up) {{ {d}.tag = 1; {d}.val = _up; }} else {{ {d}.tag = 0; }} }}"
                    ]
            vec_ty = ins.rec_ty.inner if (isinstance(ins.rec_ty, RefType) and isinstance(ins.rec_ty.inner, VecType)) else (ins.rec_ty if isinstance(ins.rec_ty, VecType) else None)
            if vec_ty is not None:
                v_ptr = rec if isinstance(ins.rec_ty, RefType) else f"&{rec}"
                v_val = f"(*{rec})" if isinstance(ins.rec_ty, RefType) else rec
                elem_c = self._c_type(vec_ty.element)
                elem_cast = f"({elem_c})(uintptr_t){v_val}.data[_i]" if elem_c.endswith("*") else f"({elem_c}){v_val}.data[_i]"
                if ins.method == "push" and ins.args:
                    if self._is_dyn_wrapper(vec_ty.element) is not None:
                        a0 = self._sanitize(ins.args[0])
                        return [f"    {{ PyRustDyn* _dyn_el = (PyRustDyn*)malloc(sizeof(PyRustDyn)); *_dyn_el = {a0}; pyrust_vec_push({v_ptr}, (int64_t)(uintptr_t)_dyn_el); }}"]
                    return [f"    pyrust_vec_push({v_ptr}, (int64_t){self._sanitize(ins.args[0])});"]
                if ins.method == "pop" and ins.dest:
                    d = self._sanitize(ins.dest)
                    if self._is_dyn_wrapper(vec_ty.element) is not None:
                        return [
                            f"    if ({v_val}.len == 0) {{ {d}.tag = 0; }} else {{ PyRustDyn* _dyn_el = (PyRustDyn*)(uintptr_t)pyrust_vec_pop({v_ptr}); {d}.tag = 1; {d}.val = *_dyn_el; free(_dyn_el); }}"
                        ]
                    return [
                        f"    if ({v_val}.len == 0) {{ {d}.tag = 0; }} else {{ {d}.tag = 1; {d}.val = ({elem_c})pyrust_vec_pop({v_ptr}); }}"
                    ]
                if ins.method == "len" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_vec_len({v_ptr});"]
                if ins.method == "is_empty" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = (pyrust_vec_len({v_ptr}) == 0);"]
                if ins.method == "clear":
                    if self._is_dyn_wrapper(vec_ty.element) is not None:
                        drop_line = f"{self._drop_call('_el', vec_ty.element)}; " if self._needs_drop(vec_ty.element) else ""
                        return [
                            f"    for (size_t _i = 0; _i < {v_val}.len; _i++) {{ PyRustDyn* _el = (PyRustDyn*)(uintptr_t){v_val}.data[_i]; if (_el) {{ {drop_line}free(_el); }} }}",
                            f"    pyrust_vec_clear({v_ptr});",
                        ]
                    if self._needs_drop(vec_ty.element):
                        return [
                            f"    for (size_t _i = 0; _i < {v_val}.len; _i++) {{ {elem_c} _el = {elem_cast}; {self._drop_call('&_el', vec_ty.element)}; }}",
                            f"    pyrust_vec_clear({v_ptr});",
                        ]
                    return [f"    pyrust_vec_clear({v_ptr});"]
                if ins.method == "contains" and ins.dest and ins.args:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_vec_contains({v_ptr}, (int64_t){self._sanitize(ins.args[0])});"]
                if ins.method in ("iter", "into_iter", "collect") and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_vec_clone({v_val});"]
                if ins.method == "sum" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = ({self._c_type(ins.ty)})pyrust_vec_sum({v_ptr});"]
                if ins.method == "count" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_vec_len({v_ptr});"]
                if ins.method == "map" and ins.dest and ins.args:
                    d = self._sanitize(ins.dest)
                    cl = self._sanitize(ins.args[0])
                    ret_elem_ty = ins.ty.element if isinstance(ins.ty, VecType) else I64
                    ret_c = self._c_type(ret_elem_ty)
                    push_expr = f"(int64_t)(uintptr_t)_r" if ret_c.endswith("*") else f"(int64_t)_r"
                    return [
                        f"    {{ PyRustVec _mv = pyrust_vec_new(); for (size_t _i = 0; _i < {v_val}.len; _i++) {{ {elem_c} _x = {elem_cast}; {ret_c} _r = (({ret_c}(*)(void*, {elem_c})){cl}.fn)({cl}.env, _x); pyrust_vec_push(&_mv, {push_expr}); }} {d} = _mv; pyrust_closure_drop(&{cl}); }}"
                    ]
                if ins.method == "filter" and ins.dest and ins.args:
                    d = self._sanitize(ins.dest)
                    cl = self._sanitize(ins.args[0])
                    return [
                        f"    {{ PyRustVec _fv = pyrust_vec_new(); for (size_t _i = 0; _i < {v_val}.len; _i++) {{ {elem_c} _x = {elem_cast}; if (((bool(*)(void*, {elem_c})){cl}.fn)({cl}.env, _x)) pyrust_vec_push(&_fv, {v_val}.data[_i]); }} {d} = _fv; pyrust_closure_drop(&{cl}); }}"
                    ]
                if ins.method == "any" and ins.dest and ins.args:
                    d = self._sanitize(ins.dest)
                    cl = self._sanitize(ins.args[0])
                    return [
                        f"    {{ bool _res = false; for (size_t _i = 0; _i < {v_val}.len; _i++) {{ {elem_c} _x = {elem_cast}; if (((bool(*)(void*, {elem_c})){cl}.fn)({cl}.env, _x)) {{ _res = true; break; }} }} {d} = _res; pyrust_closure_drop(&{cl}); }}"
                    ]
                if ins.method == "all" and ins.dest and ins.args:
                    d = self._sanitize(ins.dest)
                    cl = self._sanitize(ins.args[0])
                    return [
                        f"    {{ bool _res = true; for (size_t _i = 0; _i < {v_val}.len; _i++) {{ {elem_c} _x = {elem_cast}; if (!((bool(*)(void*, {elem_c})){cl}.fn)({cl}.env, _x)) {{ _res = false; break; }} }} {d} = _res; pyrust_closure_drop(&{cl}); }}"
                    ]
                if ins.method == "fold" and ins.dest and len(ins.args) >= 2:
                    d = self._sanitize(ins.dest)
                    init_v = self._sanitize(ins.args[0])
                    cl = self._sanitize(ins.args[1])
                    acc_c = self._c_type(ins.ty)
                    return [
                        f"    {{ {acc_c} _acc = {init_v}; for (size_t _i = 0; _i < {v_val}.len; _i++) {{ {elem_c} _x = {elem_cast}; _acc = (({acc_c}(*)(void*, {acc_c}, {elem_c})){cl}.fn)({cl}.env, _acc, _x); }} {d} = _acc; pyrust_closure_drop(&{cl}); }}"
                    ]
            if isinstance(ins.rec_ty, HashMapType):
                def key_arg(index: int) -> str:
                    name = self._sanitize(ins.args[index])
                    arg_ty = ins.arg_tys[index] if index < len(ins.arg_tys) else None
                    actual_ty = self._cur_locals.get(ins.args[index])
                    if (
                        isinstance(arg_ty, RefType)
                        and isinstance(actual_ty, RefType)
                        and arg_ty.inner not in (STRING, STR)
                    ):
                        return f"(*{name})"
                    return name

                if ins.method == "insert" and len(ins.args) >= 2:
                    k = key_arg(0)
                    v = self._sanitize(ins.args[1])
                    out_l = []
                    if ins.rec_ty.key == STRING:
                        out_l.append(f"    if (pyrust_hashmap_contains(&{rec}, (int64_t){k})) {{ /* key already owned */ }}")
                    if ins.dest:
                        d = self._sanitize(ins.dest)
                        out_l.append(f"    {{ bool _f=false; int64_t _old=pyrust_hashmap_get_raw(&{rec}, (int64_t){k}, &_f); {d}.tag = _f ? 1 : 0; {d}.val = ({self._c_type(ins.rec_ty.value)})_old; }}")
                    if ins.rec_ty.key == STRING:
                        out_l.append(f"    {{ bool _ex = pyrust_hashmap_contains(&{rec}, (int64_t){k}); pyrust_hashmap_insert(&{rec}, (int64_t){k}, (int64_t){v}); if (_ex) free((void*)(uintptr_t){k}); }}")
                    else:
                        out_l.append(f"    pyrust_hashmap_insert(&{rec}, (int64_t){k}, (int64_t){v});")
                    return out_l
                if ins.method == "get" and ins.dest and ins.args:
                    k = key_arg(0)
                    d = self._sanitize(ins.dest)
                    return [f"    {{ bool _f=false; int64_t _v=pyrust_hashmap_get_raw(&{rec}, (int64_t){k}, &_f); {d}.tag = _f ? 1 : 0; {d}.val = ({self._c_type(ins.rec_ty.value)})_v; }}"]
                if ins.method == "contains_key" and ins.dest and ins.args:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_hashmap_contains(&{rec}, (int64_t){key_arg(0)});"]
                if ins.method == "remove" and ins.args:
                    k = key_arg(0)
                    if ins.dest:
                        d = self._sanitize(ins.dest)
                        return [f"    {{ int64_t _v=0; bool _f=pyrust_hashmap_remove_raw(&{rec}, (int64_t){k}, &_v); {d}.tag = _f ? 1 : 0; {d}.val = ({self._c_type(ins.rec_ty.value)})_v; }}"]
                if ins.method == "len" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = {rec}.len;"]
                if ins.method == "is_empty" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = ({rec}.len == 0);"]
            if isinstance(ins.rec_ty, HashSetType):
                if ins.method == "insert" and ins.args:
                    a0 = self._sanitize(ins.args[0])
                    call = f"pyrust_hashset_insert(&{rec}, (int64_t){a0})"
                    if ins.rec_ty.element == STRING:
                        if ins.dest:
                            d = self._sanitize(ins.dest)
                            return [f"    {d} = {call};", f"    if (!{d}) free((void*)(uintptr_t){a0});"]
                        return [f"    if (!{call}) free((void*)(uintptr_t){a0});"]
                    return [f"    {self._sanitize(ins.dest)} = {call};"] if ins.dest else [f"    {call};"]
                if ins.method == "contains" and ins.dest and ins.args:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_hashset_contains(&{rec}, (int64_t){self._sanitize(ins.args[0])});"]
                if ins.method == "remove" and ins.args:
                    call = f"pyrust_hashset_remove(&{rec}, (int64_t){self._sanitize(ins.args[0])})"
                    return [f"    {self._sanitize(ins.dest)} = {call};"] if ins.dest else [f"    {call};"]
                if ins.method == "len" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = {rec}.len;"]
                if ins.method == "is_empty" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = ({rec}.len == 0);"]
            if ins.rec_ty == STRING or ins.rec_ty == STR:
                if ins.method == "len" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = strlen({rec});"]
                if ins.method == "is_empty" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = (strlen({rec}) == 0);"]
                if ins.method == "contains" and ins.dest and ins.args:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_str_contains({rec}, {self._sanitize(ins.args[0])});"]
                if ins.method == "starts_with" and ins.dest and ins.args:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_str_starts_with({rec}, {self._sanitize(ins.args[0])});"]
                if ins.method == "ends_with" and ins.dest and ins.args:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_str_ends_with({rec}, {self._sanitize(ins.args[0])});"]
                if ins.method == "to_uppercase" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_str_upper({rec});"]
                if ins.method == "to_lowercase" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_str_lower({rec});"]
                if ins.method == "trim" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = pyrust_str_trim({rec});"]
                if ins.method == "as_str" and ins.dest:
                    return [f"    {self._sanitize(ins.dest)} = {rec};"]
            if ins.method == "len" and ins.dest and isinstance(ins.rec_ty, ArrayType):
                return [f"    {self._sanitize(ins.dest)} = {ins.rec_ty.length};"]
            if ins.method == "unwrap" and ins.dest and isinstance(ins.rec_ty, (OptionType, ResultType)):
                if isinstance(ins.rec_ty, OptionType):
                    return [f"    if ({rec}.tag == 0) pyrust_panic(\"unwrap on None\");", f"    {self._sanitize(ins.dest)} = {rec}.val;"]
                return [f"    if ({rec}.tag != 0) pyrust_panic(\"unwrap on Err\");", f"    {self._sanitize(ins.dest)} = {rec}.data.ok;"]
            if ins.method == "unwrap_or" and ins.dest and ins.args and isinstance(ins.rec_ty, (OptionType, ResultType)):
                def_v = self._sanitize(ins.args[0])
                d = self._sanitize(ins.dest)
                if isinstance(ins.rec_ty, OptionType):
                    return [f"    {d} = ({rec}.tag == 1) ? {rec}.val : {def_v};"]
                return [f"    {d} = ({rec}.tag == 0) ? {rec}.data.ok : {def_v};"]
            if ins.method == "is_some" and ins.dest:
                return [f"    {self._sanitize(ins.dest)} = ({rec}.tag == 1);"]
            if ins.method == "is_none" and ins.dest:
                return [f"    {self._sanitize(ins.dest)} = ({rec}.tag == 0);"]
            if ins.method == "is_ok" and ins.dest:
                return [f"    {self._sanitize(ins.dest)} = ({rec}.tag == 0);"]
            if ins.method == "is_err" and ins.dest:
                return [f"    {self._sanitize(ins.dest)} = ({rec}.tag == 1);"]
            if ins.method == "map" and ins.dest and ins.args and isinstance(ins.rec_ty, OptionType):
                d = self._sanitize(ins.dest)
                cl = self._sanitize(ins.args[0])
                elem_c = self._c_type(ins.rec_ty.element)
                ret_elem_ty = ins.ty.element if isinstance(ins.ty, OptionType) else ins.rec_ty.element
                ret_c = self._c_type(ret_elem_ty)
                return [
                    f"    if ({rec}.tag == 1) {{ {d}.tag = 1; {d}.val = (({ret_c}(*)(void*, {elem_c})){cl}.fn)({cl}.env, {rec}.val); }} else {{ {d}.tag = 0; }}",
                    f"    pyrust_closure_drop(&{cl});",
                ]
            if ins.method == "map" and ins.dest and ins.args and isinstance(ins.rec_ty, ResultType):
                d = self._sanitize(ins.dest)
                cl = self._sanitize(ins.args[0])
                ok_c = self._c_type(ins.rec_ty.ok_type)
                ret_ok_ty = ins.ty.ok_type if isinstance(ins.ty, ResultType) else ins.rec_ty.ok_type
                ret_c = self._c_type(ret_ok_ty)
                return [
                    f"    if ({rec}.tag == 0) {{ {d}.tag = 0; {d}.data.ok = (({ret_c}(*)(void*, {ok_c})){cl}.fn)({cl}.env, {rec}.data.ok); }} else {{ {d}.tag = 1; {d}.data.err = {rec}.data.err; }}",
                    f"    pyrust_closure_drop(&{cl});",
                ]
            return []

        if isinstance(ins, IRPrint):
            return self._emit_printf(ins.fmt, ins.args, ins.newline)

        if isinstance(ins, IRFormat):
            return self._emit_format(ins.dest, ins.fmt, ins.args)

        if isinstance(ins, IRAssert):
            msg = ins.message.replace('"', '\\"')
            return [f"    if (!({self._sanitize(ins.cond)})) pyrust_panic(\"{msg}\");"]

        if isinstance(ins, IRDrop):
            if not self._needs_drop(ins.ty):
                return []
            v = self._sanitize(ins.var_name)
            arg = v if isinstance(ins.ty, ArrayType) else f"&{v}"
            call = self._drop_call(arg, ins.ty)
            if ins.flag_name is not None:
                f_s = self._sanitize(ins.flag_name)
                return [f"    if ({f_s}) {{ {f_s} = false; {call}; }}"]
            return [f"    {call};"]

        if isinstance(ins, IRZeroField):
            obj = self._sanitize(ins.obj)
            path_expr = obj + "".join(f"._{p}" if p.isdigit() else f".{p}" for p in ins.field_path)
            ct = self._c_type(ins.field_ty)
            if isinstance(ins.field_ty, (StructType, EnumType)):
                return [f"    memset(&{path_expr}, 0, sizeof({path_expr}));", f"    {path_expr}._moved = true;"]
            if ct.startswith("struct ") or ct.startswith("PyRust"):
                return [f"    memset(&{path_expr}, 0, sizeof({path_expr}));"]
            return [f"    {path_expr} = 0;"]

        if isinstance(ins, IRPanic):
            msg = ins.message.replace('"', '\\"')
            return [f"    pyrust_panic(\"{msg}\");"]

        if isinstance(ins, IRJump):
            return [f"    goto {ins.target};"]

        if isinstance(ins, IRBranch):
            return [f"    if ({self._sanitize(ins.cond)}) goto {ins.true_target}; else goto {ins.false_target};"]

        if isinstance(ins, IRAsyncDispatch):
            fn_obj = self._cur_fn_obj
            out_d = ["    switch (__env->_state) {", "        case 0: break;"]
            for sid, lbl in getattr(fn_obj, "async_resume_blocks", []):
                out_d.append(f"        case {sid}: goto {lbl};")
            out_d.append('        default: pyrust_panic("async fn polled after completion");')
            out_d.append("    }")
            return out_d

        if isinstance(ins, IRAsyncSuspend):
            fn_obj = self._cur_fn_obj
            out_s = [f"    __env->_state = {ins.state_id};"]
            saved = set()
            for lname, lty in fn_obj.locals.items():
                ls = self._sanitize(lname)
                if ls in saved or lty in (UNIT, NEVER):
                    continue
                saved.add(ls)
                if isinstance(lty, ArrayType):
                    out_s.append(f"    memcpy(__env->{ls}, {ls}_buf, sizeof({ls}_buf));")
                else:
                    out_s.append(f"    __env->{ls} = {ls};")
            for _, dflag, _ in fn_obj.drop_order:
                fs = self._sanitize(dflag)
                if fs not in saved:
                    saved.add(fs)
                    out_s.append(f"    __env->{fs} = {fs};")
            if self._has_unwind_frame:
                out_s.append("    pyrust_unwind_top = _uw.prev;")
            out_s.append("    return 0;")
            return out_s

        if isinstance(ins, IRFutureInit):
            d = self._sanitize(ins.dest)
            p_c = self._sanitize(ins.poll_fn_name)
            lines_fi = ["    {", f"        struct __AsyncEnv_{p_c}* _e = (struct __AsyncEnv_{p_c}*)calloc(1, sizeof(struct __AsyncEnv_{p_c}));", "        _e->_state = 0;"]
            for cap_ir, val_or_ptr, cap_ty, mode in ins.captures:
                cs = self._sanitize(cap_ir)
                if cap_ty not in (UNIT, NEVER):
                    lines_fi.append(f"        _e->{cs} = {self._sanitize(val_or_ptr)};")
                if self._needs_drop(cap_ty):
                    lines_fi.append(f"        _e->{self._sanitize('__drop_' + cap_ir)} = true;")
            lines_fi.append(f"        {d} = (PyRustFuture){{ (int32_t(*)(void*,void*)){p_c}, (void*)_e, __async_drop_{p_c}, true }};")
            lines_fi.append("    }")
            return lines_fi

        if isinstance(ins, IRFutureYieldNow):
            d = self._sanitize(ins.dest)
            return [
                "    {",
                "        int32_t* _st = (int32_t*)calloc(1, sizeof(int32_t));",
                f"        {d} = (PyRustFuture){{ pyrust_yield_now_poll, (void*)_st, free, true }};",
                "    }",
            ]

        if isinstance(ins, IRFutureReady):
            d = self._sanitize(ins.dest)
            if ins.val_ty in (UNIT, NEVER):
                return [f"    {d} = (PyRustFuture){{ pyrust_ready_poll, calloc(1, sizeof(PyRustReadyEnv)), free, true }};"]
            ct_v = self._c_type(ins.val_ty)
            v_s = self._sanitize(ins.val)
            return [
                "    {",
                f"        PyRustReadyEnv* _re = (PyRustReadyEnv*)calloc(1, sizeof(PyRustReadyEnv) + sizeof({ct_v}));",
                f"        _re->sz = sizeof({ct_v});",
                f"        {ct_v} _rv = {v_s}; memcpy(_re->data, &_rv, sizeof({ct_v}));",
                f"        {d} = (PyRustFuture){{ pyrust_ready_poll, (void*)_re, free, true }};",
                "    }",
            ]

        if isinstance(ins, IRFuturePack):
            d = self._sanitize(ins.dest)
            sn = self._sanitize(ins.obj_ty.name) if isinstance(ins.obj_ty, StructType) else self._mangle(ins.obj_ty)
            ct_obj = self._c_type(ins.obj_ty)
            return [
                "    {",
                f"        {ct_obj}* _s = ({ct_obj}*)calloc(1, sizeof({ct_obj}));",
                f"        *_s = {self._sanitize(ins.obj_var)};",
                f"        {d} = (PyRustFuture){{ __custom_fut_poll_{sn}, (void*)_s, __custom_fut_drop_{sn}, true }};",
                "    }",
            ]

        if isinstance(ins, IRFuturePoll):
            rd = self._sanitize(ins.is_ready_dest)
            fv = self._sanitize(ins.fut_var)
            if ins.val_dest is not None and ins.out_ty not in (UNIT, NEVER):
                vd = self._sanitize(ins.val_dest)
                return [f"    {rd} = ({fv}.poll({fv}.env, (void*)&{vd}) != 0);"]
            return [f"    {rd} = ({fv}.poll({fv}.env, NULL) != 0);"]

        if isinstance(ins, IRFutureBlockOn):
            fv = self._sanitize(ins.fut_var)
            lines_bo = []
            if ins.dest is not None and ins.out_ty not in (UNIT, NEVER):
                d = self._sanitize(ins.dest)
                lines_bo.append(f"    while ({fv}.poll({fv}.env, (void*)&{d}) == 0) {{}}")
            else:
                lines_bo.append(f"    while ({fv}.poll({fv}.env, NULL) == 0) {{}}")
            lines_bo.append(f"    pyrust_future_drop(&{fv});")
            return lines_bo

        if isinstance(ins, IRReturn):
            if getattr(self._cur_fn_obj, "is_async_poll", False):
                out_r = ["    __env->_state = -1;"]
                for _, dflag, _ in self._cur_fn_obj.drop_order:
                    fs = self._sanitize(dflag)
                    out_r.append(f"    __env->{fs} = false;")
                out_ty = self._cur_fn_obj.async_output_ty
                if ins.value is not None and out_ty not in (UNIT, NEVER):
                    out_r.append(f"    if (__out_val) *({self._c_type(out_ty)}*)__out_val = {self._sanitize(ins.value)};")
                if self._has_unwind_frame:
                    out_r.append("    pyrust_unwind_top = _uw.prev;")
                out_r.append("    return 1;")
                return out_r
            pop_uw = ["    pyrust_unwind_top = _uw.prev;"] if getattr(self, "_has_unwind_frame", False) else []
            if is_main:
                return pop_uw + ["    return 0;"]
            if ins.value is None or ins.ty in (UNIT, NEVER):
                return pop_uw + ["    return;"]
            return pop_uw + [f"    return {self._sanitize(ins.value)};"]

        return []

    def _emit_printf(self, fmt: Optional[str], args: List[Tuple[str, RustType]], newline: bool) -> List[str]:
        if fmt is None:
            return ['    printf("\\n");'] if newline else []
        c_fmt = fmt.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("\n", "\\n")
        c_args: List[str] = []
        for var, ty in args:
            spec, expr_c = self._printf_spec(self._sanitize(var), ty)
            if "{}" in c_fmt:
                c_fmt = c_fmt.replace("{}", spec, 1)
            elif "{:?}" in c_fmt:
                c_fmt = c_fmt.replace("{:?}", spec, 1)
            c_args.append(expr_c)
        if newline:
            c_fmt += "\\n"
        if c_args:
            return [f'    printf("{c_fmt}", {", ".join(c_args)});']
        return [f'    printf("{c_fmt}");']

    @staticmethod
    def _printf_spec(var: str, ty: RustType) -> Tuple[str, str]:
        if ty == BOOL:
            return "%s", f'({var} ? "true" : "false")'
        if ty == CHAR:
            return "%c", var
        if ty in (I8, I16, I32):
            return "%d", var
        if ty in (I64, ISIZE):
            return "%lld", f"(long long){var}"
        if ty in (U8, U16, U32):
            return "%u", var
        if ty in (U64, USIZE):
            return "%llu", f"(unsigned long long){var}"
        if ty == F32:
            return "%g", var
        if ty == F64:
            return "%.17g", var
        if ty == STRING or ty == STR or (isinstance(ty, RefType) and ty.inner == STR):
            return "%s", var
        return "%lld", f"(long long){var}"

    @staticmethod
    def _c_literal(val: object, ty: RustType) -> str:
        if ty == BOOL:
            return "true" if val else "false"
        if ty == CHAR:
            s = str(val).replace("\\", "\\\\").replace("'", "\\'")
            return f"'{s}'"
        if ty == STRING or ty == STR or (isinstance(ty, RefType) and ty.inner == STR):
            s = str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
            return f'"{s}"'
        return str(val)


    def _emit_format(self, dest: str, fmt: Optional[str], args: List[Tuple[str, RustType]]) -> List[str]:
        d = self._sanitize(dest)
        if fmt is None:
            return [f'    {d} = pyrust_str_clone("");']
        c_fmt = fmt.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("\n", "\\n")
        c_args: List[str] = []
        for var, ty in args:
            spec, expr_c = self._printf_spec(self._sanitize(var), ty)
            if "{}" in c_fmt:
                c_fmt = c_fmt.replace("{}", spec, 1)
            elif "{:?}" in c_fmt:
                c_fmt = c_fmt.replace("{:?}", spec, 1)
            c_args.append(expr_c)
        buf_name = f"{d}_buf"
        if c_args:
            return [
                f"    char* {buf_name} = (char*)malloc(1024);",
                f'    snprintf({buf_name}, 1024, "{c_fmt}", {", ".join(c_args)});',
                f"    {d} = {buf_name};",
            ]
        return [f'    {d} = pyrust_str_clone("{c_fmt}");']


def compile_c_to_binary(c_source: str, output_path: Path) -> Tuple[bool, str]:
    """Compiles generated C99 source to a native executable using gcc or cc."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        return False, "No C compiler (gcc/cc) found in PATH"
    with tempfile.NamedTemporaryFile(suffix=".c", mode="w", encoding="utf-8", delete=False) as tf:
        tf.write(c_source)
        c_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [cc, "-std=c99", "-O2", "-w", str(c_path), "-o", str(output_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return False, proc.stderr
        return True, ""
    finally:
        c_path.unlink(missing_ok=True)
