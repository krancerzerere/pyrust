"""Zero-dependency local HTTP Web Playground server for py-rust."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

from ..compiler.driver import CompilerDriver
from ..compiler.lexer import Lexer

PLAYGROUND_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>py-rust Local Playground</title>
<style>
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; }
  header { padding: 14px 20px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 18px; color: #f97316; }
  button, select { background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 7px 14px; cursor: pointer; font-size: 13px; }
  button.primary { background: #ea580c; border-color: #f97316; font-weight: 600; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; height: calc(100vh - 58px); }
  textarea { width: 100%; height: 100%; box-sizing: border-box; background: #020617; color: #f8fafc; border: none; padding: 16px; font-family: ui-monospace, monospace; font-size: 14px; resize: none; outline: none; }
  pre { margin: 0; padding: 16px; height: 100%; box-sizing: border-box; overflow: auto; font-family: ui-monospace, monospace; font-size: 13px; background: #0b1120; border-left: 1px solid #334155; white-space: pre-wrap; }
</style>
</head>
<body>
<header>
  <h1>py-rust Playground</h1>
  <select id="preset" onchange="loadPreset()">
    <option value="hello">Hello World</option>
    <option value="fib">Fibonacci</option>
    <option value="borrow">Borrow Checker Error</option>
  </select>
  <button class="primary" onclick="runAction('run')">Run</button>
  <button onclick="runAction('check')">Check</button>
  <button onclick="runAction('ir')">Emit IR</button>
  <button onclick="runAction('c')">Emit C99</button>
</header>
<div class="grid">
  <textarea id="code">fn main() {
    println!("Hello from py-rust!");
}</textarea>
  <pre id="out">Click Run to compile and execute.</pre>
</div>
<script>
const PRESETS = {
  hello: `fn main() {\n    println!("Hello from py-rust!");\n}`,
  fib: `fn fib(n: i32) -> i32 {\n    if n <= 1 { return n; }\n    fib(n - 1) + fib(n - 2)\n}\nfn main() {\n    for i in 0..8 {\n        println!("fib({}) = {}", i, fib(i));\n    }\n}`,
  borrow: `fn take(s: String) {}\nfn main() {\n    let s = String::from("owned");\n    take(s);\n    println!("{}", s);\n}`
};
function loadPreset() { document.getElementById('code').value = PRESETS[document.getElementById('preset').value]; }
async function runAction(action) {
  const code = document.getElementById('code').value;
  const res = await fetch('/api/compile', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ code, action })
  });
  const data = await res.json();
  document.getElementById('out').textContent = data.output || '(no output)';
}
</script>
</body>
</html>
"""


def compile_payload(code: str, action: str = "run", opt_level: int = 1) -> Dict[str, Any]:
    driver = CompilerDriver(opt_level=opt_level)
    if action == "tokens":
        tokens = Lexer(code, filename="<playground>").tokenize()
        return {"success": True, "output": "\n".join(repr(t) for t in tokens)}
    if action == "check":
        res = driver.check(code, filename="<playground>")
        if not res.success:
            return {"success": False, "output": res.format_diagnostics()}
        return {"success": True, "output": "Checking <playground> ... ok (0 errors)"}
    if action == "ir":
        res = driver.compile(code, filename="<playground>")
        if not res.success:
            return {"success": False, "output": res.format_diagnostics()}
        return {"success": True, "output": res.ir_module.format() if res.ir_module else ""}
    if action == "c":
        res = driver.compile(code, filename="<playground>")
        if not res.success:
            return {"success": False, "output": res.format_diagnostics()}
        return {"success": True, "output": res.c_source or ""}
    # Default: run
    res, out, exit_code = driver.run_interp(code, filename="<playground>")
    if not res.success:
        return {"success": False, "output": res.format_diagnostics(), "exit_code": exit_code}
    return {"success": True, "output": out, "exit_code": exit_code}


def serve_playground(host: str = "127.0.0.1", port: int = 8080) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = PLAYGROUND_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/api/compile":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            result = compile_payload(
                payload.get("code", ""),
                action=payload.get("action", "run"),
                opt_level=int(payload.get("opt_level", 1)),
            )
            resp = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer((host, port), Handler)
    print(f"py-rust Web Playground running at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()
