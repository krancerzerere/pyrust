# py-rust Complete User & Developer Guide

## 1. Quick Start

```bash
pip install -e .
py-rust info
py-rust check examples/hello.rs
py-rust run examples/fibonacci.rs
```

## 2. CLI Commands

| Command | Purpose | Key Flags |
| :--- | :--- | :--- |
| `py-rust build <file.rs>` | Compile Rust to native executable | `-o <out>`, `-O0/-O1/-O2`, `--emit-ir`, `--emit-c` |
| `py-rust check <file.rs>` | Run lex, parse, resolve, type & borrow checks | — |
| `py-rust run <file.rs>` | Compile and execute immediately | `--interp` (IR VM), `-O0/-O1/-O2` |
| `py-rust playground` | Launch local Web Playground or CLI REPL | `--cli`, `--host`, `--port` |
| `py-rust info` | Show compiler version, pipeline, and backend | — |

## 3. Using the Playground

### Local Web Playground
```bash
py-rust playground --port 8080
# Open http://127.0.0.1:8080 in your browser
```
The local web playground connects directly to `CompilerDriver` over `/api/compile` and lets you run code, inspect diagnostics, view CFG IR, or view generated C99.

### Interactive CLI REPL
```bash
py-rust playground --cli
```
REPL commands: `:help`, `:clear`, `:ir`, `:quit`.

## 4. Language & Ownership Walkthrough

### Variables, Mutability & Type Inference
```rust
fn main() {
    let x = 10;          // inferred i32
    let mut y = 20;      // mutable i32
    y += x;
    println!("y = {}", y);
}
```

### Ownership & Borrowing
- **Copy types** (integers, floats, `bool`, `char`, `&T`) are copied on assignment/call.
- **Move types** (`String`, `Vec<T>`, non-`Copy` structs/enums) transfer ownership (`E0382` on use-after-move).
- **Borrowing rules**: Multiple `&T` allowed OR one `&mut T`, never both (`E0499`, `E0502`). Non-Lexical Lifetimes (NLL) release borrows after their last use.

### Structs, Enums, Pattern Matching & Error Handling
```rust
enum Result<T, E> { Ok(T), Err(E) } // built-in

fn divide(a: i32, b: i32) -> Result<i32, i32> {
    if b == 0 { Err(-1) } else { Ok(a / b) }
}
```
Use `?` to propagate `Err` or `None` early, and `match` with exhaustiveness checking (`E0004`).
