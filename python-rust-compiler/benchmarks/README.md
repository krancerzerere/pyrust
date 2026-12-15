# Compiler benchmarks

Run from `python-rust-compiler` with Python, GCC, and `rustc` available:

```powershell
python benchmarks\bench.py --suite all --json benchmarks\results.json
```

The runtime suite compares optimized PyRust C99 binaries, `rustc --edition=2021 -O`
binaries, and PyRust's IR interpreter across floating-point loops, `fib(38)`,
Box/Drop heap churn, 100,000 integer map keys, one million dynamic-dispatch calls,
and 5,000 async polls. `--scale` changes loop counts; `--case` can be repeated to
select individual workloads. Native and VM execution medians exclude compilation;
the interpreter's separate CLI end-to-end time is also reported. Builds and
executions run in temporary directories, and unsupported programs or timeouts
are recorded with diagnostics rather than treated as measurements.

The pipeline suite times lexing through C99 generation on a generated 5,000-line
file, checks a 500-local/1,000-branch NLL workload, and compares O0/O2 IR
instruction counts, CFG blocks, C output size, and execution time. The memory
suite runs 100,000 Rc/Arc weak-reference lifecycles, samples native peak RSS,
and probes ASan/UBSan and Valgrind availability. It does not construct strong
reference cycles; RSS growth is a coarse process-level signal, not a leak
detector. Use `--timeout` to bound each build or execution and `--repeats` to
change the number of runtime samples.
