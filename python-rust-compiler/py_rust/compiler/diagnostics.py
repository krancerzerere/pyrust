"""Compiler diagnostics, source spans, and Rust-style error formatting."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class DiagnosticLevel(Enum):
    ERROR = "error"
    WARNING = "warning"
    NOTE = "note"
    HELP = "help"


@dataclass(frozen=True)
class Span:
    file: str
    start_line: int
    start_col: int
    end_line: int
    end_col: int
    start_offset: int = 0
    end_offset: int = 0

    def merge(self, other: Span) -> Span:
        if self.file != other.file:
            return self
        return Span(
            file=self.file,
            start_line=min(self.start_line, other.start_line),
            start_col=self.start_col if self.start_line <= other.start_line else other.start_col,
            end_line=max(self.end_line, other.end_line),
            end_col=self.end_col if self.end_line >= other.end_line else other.end_col,
            start_offset=min(self.start_offset, other.start_offset),
            end_offset=max(self.end_offset, other.end_offset),
        )

    def __str__(self) -> str:
        return f"{self.file}:{self.start_line}:{self.start_col}"


SYNTHETIC_SPAN = Span("<synthetic>", 1, 1, 1, 1, 0, 0)


@dataclass
class DiagnosticLabel:
    span: Span
    message: str = ""
    is_primary: bool = True


@dataclass
class Diagnostic:
    level: DiagnosticLevel
    message: str
    code: Optional[str] = None
    span: Optional[Span] = None
    labels: List[DiagnosticLabel] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    help: Optional[str] = None

    def format(self, sources: Optional[Dict[str, str]] = None) -> str:
        lines: List[str] = []
        code_part = f"[{self.code}]" if self.code else ""
        lines.append(f"{self.level.value}{code_part}: {self.message}")

        primary_span = self.span
        if primary_span is None and self.labels:
            primary_span = self.labels[0].span

        if primary_span and primary_span.file != "<synthetic>":
            lines.append(f"  --> {primary_span.file}:{primary_span.start_line}:{primary_span.start_col}")
            if sources and primary_span.file in sources:
                src_lines = sources[primary_span.file].splitlines()
                line_idx = primary_span.start_line - 1
                if 0 <= line_idx < len(src_lines):
                    line_str = src_lines[line_idx]
                    gutter_w = len(str(primary_span.start_line))
                    pad = " " * gutter_w
                    lines.append(f" {pad} |")
                    lines.append(f" {primary_span.start_line} | {line_str}")
                    col_start = max(1, primary_span.start_col)
                    if primary_span.end_line == primary_span.start_line:
                        col_end = max(col_start + 1, primary_span.end_col)
                    else:
                        col_end = len(line_str) + 1
                    caret_len = max(1, col_end - col_start)
                    carets = " " * (col_start - 1) + "^" * caret_len
                    label_msg = ""
                    for lbl in self.labels:
                        if lbl.span == primary_span and lbl.message:
                            label_msg = f" {lbl.message}"
                            break
                    lines.append(f" {pad} | {carets}{label_msg}")
                    lines.append(f" {pad} |")

        for lbl in self.labels:
            if lbl.span != primary_span and lbl.span.file != "<synthetic>":
                lines.append(
                    f"  --> {lbl.span.file}:{lbl.span.start_line}:{lbl.span.start_col}: {lbl.message}"
                )

        for note in self.notes:
            lines.append(f"   = note: {note}")
        if self.help:
            lines.append(f"   = help: {self.help}")
        return "\n".join(lines)


class DiagnosticBag:
    """Collects compiler errors, warnings, and notes."""

    def __init__(self) -> None:
        self.diagnostics: List[Diagnostic] = []

    def error(
        self,
        message: str,
        span: Optional[Span] = None,
        code: Optional[str] = None,
        notes: Optional[List[str]] = None,
        help: Optional[str] = None,
        labels: Optional[List[DiagnosticLabel]] = None,
    ) -> None:
        self.diagnostics.append(
            Diagnostic(
                level=DiagnosticLevel.ERROR,
                message=message,
                code=code,
                span=span,
                labels=labels or [],
                notes=notes or [],
                help=help,
            )
        )

    def warning(
        self,
        message: str,
        span: Optional[Span] = None,
        code: Optional[str] = None,
        notes: Optional[List[str]] = None,
        help: Optional[str] = None,
    ) -> None:
        self.diagnostics.append(
            Diagnostic(
                level=DiagnosticLevel.WARNING,
                message=message,
                code=code,
                span=span,
                notes=notes or [],
                help=help,
            )
        )

    @property
    def has_errors(self) -> bool:
        return any(d.level == DiagnosticLevel.ERROR for d in self.diagnostics)

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.level == DiagnosticLevel.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.level == DiagnosticLevel.WARNING)

    def format_all(self, sources: Optional[Dict[str, str]] = None) -> str:
        return "\n\n".join(d.format(sources) for d in self.diagnostics)


class CompilerError(Exception):
    """Raised when compilation halts due to errors."""

    def __init__(self, diagnostics: DiagnosticBag):
        self.diagnostics = diagnostics
        super().__init__(f"Compilation failed with {diagnostics.error_count} error(s)")
