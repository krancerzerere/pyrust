"""Interactive CLI REPL playground for py-rust."""

from __future__ import annotations

import sys
from typing import List

from ..compiler.driver import CompilerDriver


def run_repl() -> int:
    print("py-rust Interactive Playground (REPL)")
    print("Enter Rust statements or functions. Type :help for commands, :quit to exit.")
    driver = CompilerDriver(opt_level=1)
    history_stmts: List[str] = []

    while True:
        try:
            line = input("rust> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        cmd = line.strip()
        if not cmd:
            continue
        if cmd in (":q", ":quit", ":exit"):
            print("Goodbye!")
            return 0
        if cmd == ":help":
            print("Commands:")
            print("  :help    Show this help")
            print("  :clear   Reset accumulated session statements")
            print("  :ir      Show optimized IR for current session")
            print("  :quit    Exit playground")
            continue
        if cmd == ":clear":
            history_stmts.clear()
            print("Session cleared.")
            continue
        if cmd == ":ir":
            src = "fn main() {\n" + "\n".join(history_stmts) + "\n}"
            res = driver.compile(src, filename="<repl>")
            if res.ir_module:
                print(res.ir_module.format())
            continue

        # Try running as a standalone program if it defines fn main, otherwise wrap in fn main()
        if "fn main" in cmd:
            src = cmd
            res, out, code = driver.run_interp(src, filename="<repl>")
            if not res.success:
                print(res.format_diagnostics(), file=sys.stderr)
            elif out:
                print(out, end="")
        else:
            candidate = history_stmts + [cmd]
            src = "fn main() {\n" + "\n".join(candidate) + "\n}"
            res, out, code = driver.run_interp(src, filename="<repl>")
            if not res.success:
                # Retry printing as println!("{:?}", expr) if it looks like a pure expression
                if not cmd.endswith(";") and not cmd.startswith("let "):
                    expr_src = "fn main() {\n" + "\n".join(history_stmts + [f'println!("{{}}", {cmd});']) + "\n}"
                    res2, out2, _ = driver.run_interp(expr_src, filename="<repl>")
                    if res2.success:
                        if out2:
                            print(out2, end="")
                        continue
                print(res.format_diagnostics(), file=sys.stderr)
            else:
                history_stmts.append(cmd)
                if out:
                    print(out, end="")
