# Rust Language Compatibility Matrix (PyRust 1.0.0)

This document records the exact Rust features implemented and verified in `py-rust` 1.0.0 versus features that are currently unsupported. **PyRust implements a substantial, tested subset of Rust — it is not a complete replacement for `rustc`.**

## Supported Features (Tested)

- **Lexical Grammar**: Keywords, identifiers, raw identifiers (`r#ident`), integer literals (decimal, `0x`, `0o`, `0b`, `_` separators, type suffixes), float literals, char/string/raw-string/byte-string literals, lifetimes (`'a`, `'static`), nested `/* ... */` block comments, line/doc comments.
- **Variables & Mutability**: `let`, `let mut`, variable shadowing, pattern destructuring in `let` (tuples, structs).
- **Primitive Types**: `i8`..`i128`, `isize`, `u8`..`u128`, `usize`, `f32`, `f64`, `bool`, `char`, `str`, `String`, `()`, `!` (never type).
- **Functions & Control Flow**: `fn`, parameters, return types, tail expressions, `return`, `if`/`else if`/`else` (as statements and expressions), `loop` (with `break val`), `while`, `for x in a..b` / `a..=b` / collections, `continue`.
- **Compound Types**: Tuples `(a, b)` and tuple indexing `t.0`, fixed-size arrays `[T; N]` and `[val; N]`, slices `[T]`, `Vec<T>`.
- **Structs & Enums**: Named structs, tuple structs, unit structs, `impl` blocks with `&self`/`&mut self`/`self` methods and associated functions, enums with unit/tuple/struct variants, `Option<T>` (`Some`, `None`), `Result<T, E>` (`Ok`, `Err`, `?` operator).
- **Pattern Matching**: `match` expressions with literal, range (`..=`), wildcard (`_`), variable binding, tuple, struct, enum, `|` or-patterns, `if` guards, match ergonomics on `&Enum`, and exhaustiveness checks (`E0004`).
- **Type Inference & Generics**: Hindley-Milner unification (`?int` -> `i32`, `?float` -> `f64`), local type inference, generic functions & structs, `where` clauses, multiple trait bounds (`T: A + B`).
- **Trait System**:
  - `trait` definitions, `impl Trait for Type` completeness (`E0046`, `E0407`), conflicting impl detection (`E0119`)
  - Trait inheritance / supertraits (`trait Child: Base`, `E0277` enforcement)
  - Default trait methods (automatically inherited when omitted in `impl`)
  - Associated types (`type Item;`, `type Item = ...;`, `Self::Item`)
  - Generic trait implementations (`impl<T: Bound> Trait for Wrapper<T>`)
- **Ownership, Borrowing & Lifetimes**:
  - `Copy` vs `Move` semantics (`E0382`, `E0505`), branch-merged ownership, loop move rejection
  - Shared (`&T`) and mutable (`&mut T`) borrow rules (`E0499`, `E0502`, `E0503`, `E0596`, `E0384`, `E0506`, `E0507`, `E0594`)
  - Non-Lexical Lifetimes (NLL)-style liveness release
  - Field-sensitive borrowing and nested struct partial moves (`a.b.c`)
  - Mutable reference reborrowing (`&mut *r`, `&*r`)
  - Borrowing through function parameters/returns (`let r = pick(&mut v);`)
  - Closure capture semantics (`move ||`, `&` vs `&mut` captures) with `Fn` / `FnMut` / `FnOnce` trait inference, `E0382` (FnOnce reuse), `E0596` (non-`mut` FnMut call), and `E0373` (returning non-`move` closure borrowing local)
  - Nested reference lifetimes (`&'a &'b T`), `where 'a: 'b`, dangling reference detection (`E0515`), lifetime elision (`E0106`, `E0261`), and input-output provenance (`E0623`)
- **Standard Library Subset**:
  - `Box<T>` (`Box::new`, `*b`, auto-deref field/method access)
  - `Rc<T>`, `Arc<T>`, `std::rc::Weak<T>`, & `std::sync::Weak<T>` (`new`, `clone`, `downgrade`, `upgrade`, `strong_count`, `weak_count`, `*r`, auto-deref, immutability `E0594`, move rejection `E0507`)
  - `HashMap<K, V>` & `HashSet<T>` (integer & `String`/`&str` keys, `insert`, `get`, `contains_key`/`contains`, `remove`, `len`, `is_empty`)
  - `String` (`from`, `new`, `len`, `is_empty`, `push_str`, `contains`, `starts_with`, `ends_with`, `to_uppercase`, `to_lowercase`, `trim`)
  - Iterator chains & combinators (`.iter()` / `.into_iter()` with `.map(...)`, `.filter(...)`, `.fold(...)`, `.sum()`, `.count()`, `.any(...)`, `.all(...)`, `.collect()`, plus `Option::map` and `Result::map`) with capturing closures
- **Built-in Macros**: `println!`, `print!`, `eprintln!`, `format!`, `vec!`, `assert!`, `assert_eq!`, `assert_ne!`, `panic!`.
- **Deterministic Drop / RAII & Memory Management**:
  - `Drop` trait (`impl Drop for T { fn drop(&mut self) { ... } }`) and explicit `drop(x)`
  - Automatic LIFO destruction at scope exit, struct/enum field destruction (`Drop::drop` before fields in declaration order), tuple/array/`Option`/`Result` destruction
  - Drop flags for moved values, partial initialization, reassignment overwrite cleanup, and partial moves (`IRZeroField` / `_moved`)
  - Control-flow unwinding on `return`, `break`, `continue`, `match` arms, and `?` error propagation
  - Ownership & Dropck checks: `E0509` (cannot move out of `Drop` type) and NLL Dropck borrow retention until scope exit
  - Deterministic cleanup across both IR VM and C99 backend for `Box<T>`, `Vec<T>`, `String`, `Rc<T>`, `Arc<T>` (atomic `__atomic_*` refcounting under GCC/Clang), `HashMap<K, V>`, and `HashSet<T>`
- **Panic Unwinding & Strategy Control**:
  - `panic=unwind` (default) and `panic=abort` (`--panic abort` CLI flag / `panic_mode` driver option)
  - LIFO destructor execution during unwinding across nested scopes, function calls, failed `assert!` / `assert_eq!` / `unwrap()`, and `panic!`
  - `std::panic::catch_unwind` returning `Result<T, String>` with capturing closures (`UnwindSafe`, `RefUnwindSafe`, `AssertUnwindSafe` checks via `E0277`; nested `catch_unwind`; aborts under `panic=abort`)
- **Closure Environments & Function Traits (0.6.0)**:
  - Full closure environments (`ClosureVal` in IR VM, `PyRustClosure` + `__ClosureEnv_K` + `__closure_drop_K` in C99)
  - Non-capturing closures, immutable `&` captures, mutable `&mut` captures, `move` closures, multiple captures, nested closures, struct-field captures, closures returned via `impl Fn(...) -> ...` and passed to generic `F: Fn/FnMut/FnOnce(...)` or `impl Fn(...)` parameters
  - Deterministic `Drop` of unconsumed `move`-captured values on scope exit and unwinding (per-field `_alive_*` flags prevent double-drop on `FnOnce`)
- **Send & Sync Marker Traits**: Static `Send`/`Sync` bound checking (`E0277` rejects `Rc<T>`, `rc::Weak<T>`, and `Arc<Rc<T>>` where `Send`/`Sync` is required)
- **Differential & Sanitizer Validation**: Validated with 3-way differential tests against `rustc 1.63.0` and C99 compilation with `-Wall -Wextra -fsanitize=address,undefined` with full **LeakSanitizer** enabled (zero leaks, zero warnings).

## Unsupported Rust Features

- **Macro-rules & Procedural Macros**: Custom `macro_rules!` definitions, derive proc-macros (attributes like `#[derive(...)]` are parsed and skipped; `Copy` is inferred structurally).
- **OS Threading & Networking**: `std::thread::spawn`, `std::sync::Mutex`, `std::net` (note: `Arc<T>` uses atomic `__atomic_add_fetch`/`__atomic_sub_fetch` refcounting in C99 under GCC/Clang, and `async`/`await` cooperative Futures run on a single-threaded executor).
- **Unsafe Rust & Raw Pointers**: `*const T`, `*mut T`, `unsafe` blocks, FFI (`extern "C"`).
- **Remote Crates.io Registry**: Downloading remote crates over HTTPS from crates.io (local `Cargo.toml`, `[lib]`, `[[bin]]`, path `[dependencies]`, and multi-file `mod foo;` trees are supported).
- **Standard Library Breadth**: `std::io`, `std::fs`, `std::sync::Mutex`, `Cell`/`RefCell`, `BTreeMap`.

## Dynamic Trait Objects & Vtables (PyRust 0.7.0)
- **Trait Object Types**: `&dyn Trait`, `&mut dyn Trait`, `Box<dyn Trait>`, `Rc<dyn Trait>`, `Arc<dyn Trait>`, `Weak<dyn Trait>`, `dyn Trait + Send`, `dyn Trait + Sync`, lifetime bounds (`dyn Trait + 'a`), and associated type bindings (`dyn Trait<Item = T>`).
- **Vtable Architecture**: Genuine per-`(Trait, ConcreteType)` virtual method tables (`IRVtable`, `IRDynPack`, `IRDynCall`) across both the Python IR VM (`DynObj`) and the C99 native backend (`PyRustDyn`, `PyRustVTable_<Trait>`, typed wrapper functions, and `_vt_drop_*` destructors). Supports supertrait methods, default trait methods, mutable/immutable receivers, `Vec<Box<dyn Trait>>`, and deterministic destruction (`Drop` + panic unwinding).
- **Dyn Compatibility / Object Safety**: Checks `E0038` (generic methods, `Self` in non-receiver positions, associated constants, `trait T: Sized`, generic associated types) and `E0191` (unspecified associated types), while permitting `where Self: Sized` methods (omitted from vtables). Enforces `Send`/`Sync` auto-trait bounds (`E0277`) and `&mut self` mutability (`E0596`).
- **Known Limitations**:
  - PyRust uses its own C99 fat-pointer/vtable layout (`PyRustDyn`), not `rustc`'s external ABI or exact internal vtable layout.
  - Only one primary non-auto trait bound is supported per `dyn` type (plus `+ Send`, `+ Sync`, and lifetime bounds).
  - `dyn Fn` / `dyn FnMut` / `dyn FnOnce` (`Box<dyn Fn(...)>`, `&dyn Fn(...)`) are supported.
  - `Arc<dyn Trait>` shares the single-threaded runtime model (no multi-threaded execution yet).

## Async / Await & Futures (PyRust 0.8.0)
- **Syntax & Types**: `async fn`, `async { ... }` blocks, postfix `.await`, `Future<Output = T>`, `Poll<T>` (`Poll::Ready`, `Poll::Pending`), `Context`, `Waker`, `Pin::new`.
- **Runtime & State Machine Lowering**: Compiles `async fn` and `async` blocks into explicit state-machine coroutines (`__async_poll_*` + heap-allocated `__AsyncEnv_*` in C99, `AsyncFuture` in IR VM) with deterministic `Drop` cleanup when dropped unpolled or suspended.
- **Built-ins & Diagnostics**: `block_on`, `yield_now`, `ready`, custom `impl Future for MyType`, `E0728` (`.await` outside `async`), and `E0277` (`.await` on non-`Future`).

## Cargo & Multi-file Projects (PyRust 0.9.0)
- **Cargo Manifests**: `Cargo.toml` parsing (`[package]`, `[lib]`, `[[bin]]`, path `[dependencies]`) via Python `tomllib`.
- **Multi-file Module Trees**: Recursive `mod foo;` resolution (`foo.rs` and `foo/mod.rs`), circular module detection (`E0583`), `crate::`/`super::`/`self::`/cross-crate `use` imports, and multi-file source-mapped diagnostics.
- **Test Runner & CLI**: `#[test]` and `#[should_panic]` execution across both IR VM and C99 (`py-rust test`, `py-rust cargo check|build|run|test`).

## Stability & Production Readiness (PyRust 1.0.0)
- **Control Flow & Pattern Ergonomics**: `if let` and `while let` expressions, closure pattern parameters, and deterministic `Drop` on wildcard `let _ = ...` bindings.
- **Verification**: Validated across both Python IR VM and C99 (`-std=c99 -Wall -Wextra -Werror=incompatible-pointer-types -fsanitize=address,undefined` with LeakSanitizer), plus 3-way differential testing against `rustc 1.63.0`.
