# PyRust

<p align="center">
  <img src="docs/images/pyrust-logo.png" alt="PyRust - Python Powered Rust Compiler" width="720">
</p>

<p align="center">
  <strong>A Rust compiler reimplementation written in Python</strong>
</p>

PyRust is an educational and experimental Rust compiler implementation with a complete multi-stage pipeline. It parses Rust source code, performs semantic analysis, ownership and borrow checking, lowers typed code to CFG-based intermediate representation, applies optimizations, and executes programs through two backends:

- A pure-Python CFG IR interpreter
- A native C99 backend compiled with GCC or Clang

The project is designed to make compiler construction and Rust language semantics visible. It is a substantial Rust subset implementation, not a drop-in replacement for `rustc`.

## Highlights

- Rust-compatible lexer and recursive-descent/Pratt parser
- Scoped name resolution and multi-file module support
- Hindley-Milner type inference and generics
- Copy/move ownership semantics and borrow checking
- NLL-style liveness analysis and lifetime checking
- CFG-based three-address-code IR
- Constant folding, simplification, copy propagation, unreachable-block removal, and dead-code elimination
- Native C99 code generation and a dependency-free Python IR interpreter
- Structs, enums, patterns, traits, closures, trait objects, and async futures
- Cargo-style manifests, local path dependencies, test execution, and module trees
- Interactive CLI REPL and local web playground

## Compiler Pipeline

PyRust processes source code through the following stages:

1. **Lexical analysis** - converts Rust source text into typed tokens.
2. **Parsing** - builds an abstract syntax tree with a recursive-descent parser and Pratt expression parser.
3. **Name resolution** - creates scoped symbol tables and resolves modules, imports, functions, types, and traits.
4. **Type checking** - performs Hindley-Milner-style inference, generics, trait lookup, and type diagnostics.
5. **Ownership and lifetime checking** - tracks moves, copies, borrows, drops, partial moves, field-sensitive access, and NLL-style lifetime release.
6. **IR lowering** - converts checked code into CFG basic blocks and three-address-code instructions.
7. **Optimization** - applies local and CFG transformations.
8. **Execution or code generation** - runs the CFG in Python or emits C99 for native compilation.

## Supported Language Features

### Core Language

- Primitive integers, floats, `bool`, `char`, `str`, `String`, and `()`
- Variables, mutability, shadowing, tuples, arrays, and slices
- `if`, `else`, `loop`, `while`, `for`, `match`, `break`, `continue`, and `return`
- Functions, generic functions, associated functions, and methods
- Structs, tuple structs, unit structs, enums, and pattern matching
- `Option<T>`, `Result<T, E>`, and `?` error propagation
- Range patterns and loops, guards, or-patterns, and `let`/`while let`

### Types and Traits

- Hindley-Milner local type inference
- Generic structs and functions
- Trait definitions and implementations
- Supertraits and default methods
- Associated types and generic trait implementations
- Trait bounds and `Send`/`Sync` checks
- Dynamic trait objects such as `Box<dyn Trait>`, `&dyn Trait`, and `Arc<dyn Trait>`
- Trait-object vtables and virtual dispatch

### Ownership and Memory

- Copy and move semantics
- Shared and mutable borrows
- Borrow conflict diagnostics
- NLL-style borrow release
- Lifetime elision and basic lifetime bounds
- Nested references and dangling-reference checks
- Partial moves and field-sensitive borrowing
- Deterministic drop and destructor behavior
- `Drop` trait support and explicit `drop()`
- `Box<T>`, `Vec<T>`, `Rc<T>`, `Arc<T>`, weak references, `HashMap<K, V>`, and `HashSet<T>`

### Closures and Async

- Immutable and mutable captures
- `move` closures
- `Fn`, `FnMut`, and `FnOnce` inference
- Nested closures and closure drop cleanup
- Dynamic function trait objects
- `async fn` and `async` blocks
- `.await`, `Future`, `Poll`, `Context`, `Waker`, and `Pin`
- Cooperative state-machine lowering and future cleanup

### Project and Test Support

- Cargo-style `Cargo.toml` parsing
- `[package]`, `[lib]`, and `[[bin]]` targets
- Local path dependencies
- Multi-file `mod foo;` module trees
- `crate::`, `super::`, and `self::` paths
- `#[test]` and `#[should_panic]` test execution
- Cargo-like `check`, `build`, `run`, and `test` commands

## Backends

### Python IR VM

The interpreter executes PyRust CFG intermediate representation directly in Python. It is useful for experimentation, portability, and environments where a native compiler is unavailable.

### Native C99

The native backend emits C99 source and compiles it with GCC or another compatible C compiler. Native builds support optimization levels and panic strategy selection.

PyRust native execution does not use `rustc` or its ABI. It uses a PyRust-specific C runtime and representation.

## Requirements

- Python 3.10 or newer
- GCC or another C99-compatible compiler for native builds
- No third-party Python packages are required by the core package

## Installation

Clone the repository, enter the package directory, and install PyRust in editable mode:

```powershell
git clone https://github.com/krancerzerere/pyrust.git
cd pyrust\python-rust-compiler
python -m pip install -e .
```

You can also run the package directly without installing it:

```powershell
cd python-rust-compiler
python -m py_rust info
```

## Quick Start

```powershell
cd python-rust-compiler

# Print compiler and backend information
python -m py_rust info

# Check a Rust source file
python -m py_rust check examples\hello.rs

# Run with the native C99 backend
python -m py_rust run examples\hello.rs

# Run with the Python IR VM
python -m py_rust run examples\hello.rs --interp
```

## CLI Reference

| Command | Purpose |
| --- | --- |
| `py-rust info` | Show version, environment, pipeline, and backend information |
| `py-rust check <file.rs>` | Run lexing, parsing, resolution, typing, and borrow checks |
| `py-rust build <file.rs>` | Compile Rust source to a native executable |
| `py-rust run <file.rs>` | Compile and execute a source file |
| `py-rust test <file.rs>` | Run `#[test]` and `#[should_panic]` tests |
| `py-rust cargo check` | Check Cargo-style project targets |
| `py-rust cargo build` | Build Cargo-style project targets |
| `py-rust cargo run` | Run a Cargo-style project |
| `py-rust cargo test` | Test a Cargo-style project |
| `py-rust playground` | Start the local web playground |
| `py-rust playground --cli` | Start the interactive CLI REPL |

### Common Build Options

```powershell
py-rust build examples\fibonacci.rs -o fibonacci
py-rust build examples\fibonacci.rs -O2
py-rust build examples\fibonacci.rs --emit-ir
py-rust build examples\fibonacci.rs --emit-c
py-rust run examples\fibonacci.rs --interp
py-rust run examples\fibonacci.rs --panic abort
```

## Examples

The `python-rust-compiler/examples` directory contains runnable source files, including:

- `hello.rs` - basic program output
- `fibonacci.rs` - functions and loops
- `structs_and_enums.rs` - structures and enums
- `error_handling_and_vec.rs` - vectors and error handling

## Playground

Start the web playground:

```powershell
cd python-rust-compiler
py-rust playground --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` in a browser.

Start the CLI REPL instead:

```powershell
py-rust playground --cli
```

REPL commands include `:help`, `:clear`, `:ir`, and `:quit`.

For more examples and command details, see the [language guide](python-rust-compiler/docs/GUIDE.md).

## Tests

Install the optional test tools and run the complete suite with pytest:

```powershell
cd python-rust-compiler
python -m pip install -e ".[test]"
python -m pytest
```

The tests also work with the standard-library unittest runner:

```powershell
python -m unittest discover -s tests -v
```

Run a focused test module:

```powershell
python -m pytest tests/test_core_conformance.py -v
```

## Compatibility and Limitations

PyRust implements a substantial Rust subset, but it is not a complete implementation of the Rust language or standard library.

Current unsupported areas include:

- `macro_rules!` definitions and procedural macros
- Native OS threads and networking
- `unsafe` Rust, raw pointers, and FFI
- The full Rust standard library
- Remote crates.io dependency resolution
- Some advanced Rust features and exact `rustc` ABI/layout compatibility

See [Compatibility](python-rust-compiler/docs/COMPATIBILITY.md) for a detailed feature matrix and [Architecture](python-rust-compiler/docs/ARCHITECTURE.md) for implementation details.

## Project Structure

```text
pyrust/
├── README.md
├── LICENSE
├── docs/
│   └── images/
│       └── pyrust-logo.png
└── python-rust-compiler/
    ├── pyproject.toml
    ├── py_rust/
    ├── tests/
    ├── examples/
    └── docs/
```

## Documentation

- [Architecture](python-rust-compiler/docs/ARCHITECTURE.md)
- [Compatibility](python-rust-compiler/docs/COMPATIBILITY.md)
- [Language Guide](python-rust-compiler/docs/GUIDE.md)

## Contributing

Contributions are welcome. Useful contributions include:

- Parser and lexer coverage
- Type and borrow checker diagnostics
- Standard-library subset implementations
- IR optimizer passes
- C99 code generation improvements
- Differential tests against `rustc`
- Documentation and examples

Keep changes focused, add tests for new behavior, and verify both the IR VM and native backend where applicable.

## License

PyRust is licensed under the [MIT License](LICENSE).
