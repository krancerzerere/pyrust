# py-rust

**py-rust** is a Rust compiler reimplementation written in Python. It implements the main stages of a compiler: lexing, parsing, name resolution, type checking, borrow and lifetime checking, CFG IR lowering, optimization, and execution through a pure-Python interpreter or generated C99.

![PyRust - Python Powered Rust Compiler](docs/images/pyrust-logo.png)
The implementation is in [`python-rust-compiler`](python-rust-compiler).

## Features

- Recursive-descent and Pratt-expression parsing
- Hindley-Milner type inference
- Ownership, borrow, lifetime, and drop checking
- Typed CFG three-address-code IR
- Constant folding and basic optimization passes
- Native C99 code generation through GCC
- A dependency-free Python IR interpreter
- Async functions, futures, closures, traits, Cargo-style projects, and `#[test]` support

## Requirements

- Python 3.10 or newer
- GCC or another supported C compiler for native builds

## Setup

From the repository root:

```powershell
cd python-rust-compiler
python -m pip install -e .
```

The package also runs directly from this directory without installation:

```powershell
python -m py_rust info
```

## Usage

```powershell
# Show compiler and backend information
python -m py_rust info

# Check a Rust source file
python -m py_rust check examples\hello.rs

# Run through the Python IR interpreter
python -m py_rust run examples\hello.rs --interp

# Compile and run through the native C99 backend
python -m py_rust run examples\hello.rs

# Emit optimized IR or generated C99
python -m py_rust build examples\fibonacci.rs --emit-ir
python -m py_rust build examples\fibonacci.rs --emit-c
```

For more examples and command details, see the [language guide](python-rust-compiler/docs/GUIDE.md).

## Tests

```powershell
cd python-rust-compiler
python -m unittest discover -s tests -v
```

## Documentation

- [Architecture](python-rust-compiler/docs/ARCHITECTURE.md)
- [Compatibility](python-rust-compiler/docs/COMPATIBILITY.md)
- [Language guide](python-rust-compiler/docs/GUIDE.md)
