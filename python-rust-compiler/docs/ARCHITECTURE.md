# py-rust Compiler Architecture

`py-rust` is organized as a classic multi-phase compiler written entirely in Python 3.10+.

## Pipeline Overview

1. **Lexer (`py_rust/compiler/lexer.py`)**: Scans UTF-8 Rust source into `Token` objects with exact `Span` coordinates. Supports raw strings (`r#"..."#`), raw identifiers (`r#type`), numeric bases/suffixes, lifetimes (`'a`), and nested block comments (`/* /* */ */`).
2. **Parser & AST (`py_rust/compiler/parser.py`, `ast_nodes.py`)**: Recursive-descent item/statement/pattern parser combined with a Pratt precedence-climbing expression parser. Handles struct-literal vs. block disambiguation in `if`/`while`/`for`/`match` headers.
3. **Name Resolution (`py_rust/compiler/resolver.py`)**: Multi-pass resolver building hierarchical `Scope` symbol tables, resolving `mod` and `use` paths, validating loop/function context (`break`/`continue`/`return`), and checking `impl Trait for Type` completeness.
4. **Type Checker & Inference (`py_rust/compiler/type_checker.py`, `types.py`)**: Hindley-Milner unification over `TypeVar`s (`?int`, `?float`, `?any`), generic instantiation, method lookup, Deref/Ref coercions, and `match` exhaustiveness analysis.
5. **Borrow & Lifetime Checker (`py_rust/compiler/borrow_checker.py`)**: Tracks per-variable ownership state (`owned`, `moved_at`, `shared_borrows`, `mut_borrow`) with statement-level future-use liveness for NLL borrow release, plus lifetime elision and dangling-reference checks.
6. **CFG IR Lowering (`py_rust/compiler/ir.py`)**: Lowers typed AST into BasicBlock-based Three-Address Code (`IRModule`, `IRFunction`, `BasicBlock`, `IRInstr`).
7. **Optimizer (`py_rust/compiler/optimizer.py`)**: Runs constant folding, algebraic simplification, copy propagation, branch simplification, unreachable block removal, and dead code elimination.
8. **Codegen & Execution (`py_rust/compiler/codegen_c.py`, `ir_vm.py`)**:
   - `CCodeGenerator`: Emits C99 with an embedded runtime (`PyRustVec`, `pyrust_panic`, tagged unions) and compiles via `gcc`/`cc`.
   - `IRInterpreter`: Pure-Python CFG IR VM for zero-dependency execution.
