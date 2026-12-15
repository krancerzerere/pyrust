# py-rust: Rust Compiler Reimplementation in Python

`py-rust` is a modular Rust compiler implemented from scratch in Python. It implements a complete multi-phase compiler pipeline—lexing, parsing, AST, name resolution, Hindley-Milner type inference, ownership & borrow checking (with NLL-style liveness), lifetime checking, typed CFG IR lowering, optimization passes, and both native C99 code generation (`gcc`) and a pure-Python IR VM.

## Installation

```bash
pip install -e .
```

Or run directly without installation:

```bash
python3 -m py_rust info
```

## CLI Usage

```bash
# Show compiler architecture and backend info
py-rust info

# Type-check and borrow-check a Rust file
py-rust check examples/hello.rs

# Compile to a native binary
py-rust build examples/fibonacci.rs -o fibonacci

# Compile and run (native via gcc, or --interp for pure-Python IR VM)
py-rust run examples/structs_and_enums.rs
py-rust run examples/structs_and_enums.rs --interp

# Inspect optimized CFG IR or generated C99
py-rust build examples/fibonacci.rs --emit-ir
py-rust build examples/fibonacci.rs --emit-c
# Run #[test] unit tests in a Rust file
py-rust test path/to/lib.rs

# Cargo project commands (Cargo.toml, [lib], [[bin]], path dependencies, mod foo;)
py-rust cargo check
py-rust cargo build --release
py-rust cargo run
py-rust cargo test

# Launch interactive Web Playground or CLI REPL
py-rust playground
py-rust playground --cli
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
