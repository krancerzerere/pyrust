"""IR optimization passes: constant folding, algebraic simplification, copy propagation, and DCE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

from .ir import (
    BasicBlock,
    IRBinOp,
    IRBranch,
    IRCall,
    IRCast,
    IRConst,
    IRCopy,
    IRFunction,
    IRInstr,
    IRJump,
    IRModule,
    IRPrint,
    IRReturn,
    IRUnOp,
)


@dataclass
class OptStats:
    constants_folded: int = 0
    algebraic_simplifications: int = 0
    copies_propagated: int = 0
    dead_instrs_removed: int = 0
    dead_blocks_removed: int = 0
    branches_simplified: int = 0


class IROptimizer:
    """Multi-pass optimizer over CFG Three-Address Code IR."""

    def __init__(self, level: int = 1) -> None:
        self.level = level
        self.stats = OptStats()

    def optimize(self, module: IRModule) -> OptStats:
        if self.level <= 0:
            return self.stats
        for fn in module.functions:
            self._optimize_fn(fn)
        return self.stats

    def _optimize_fn(self, fn: IRFunction) -> None:
        iterations = 2 if self.level >= 2 else 1
        for _ in range(iterations):
            self._const_and_copy_prop(fn)
            self._remove_unreachable_blocks(fn)
            self._dead_code_elimination(fn)

    def _const_and_copy_prop(self, fn: IRFunction) -> None:
        for bb in fn.blocks:
            consts: Dict[str, object] = {}
            copies: Dict[str, str] = {}
            new_instrs: List[IRInstr] = []

            def resolve_op(name: str) -> str:
                seen: Set[str] = set()
                while name in copies and name not in seen:
                    seen.add(name)
                    name = copies[name]
                return name

            for ins in bb.instrs:
                if isinstance(ins, IRConst):
                    consts[ins.dest] = ins.value
                    copies.pop(ins.dest, None)
                    new_instrs.append(ins)
                elif isinstance(ins, IRCopy):
                    src = resolve_op(ins.src)
                    if src in consts:
                        val = consts[src]
                        consts[ins.dest] = val
                        copies.pop(ins.dest, None)
                        new_instrs.append(IRConst(ins.dest, val, ins.ty))
                        self.stats.constants_folded += 1
                    else:
                        if src != ins.src:
                            self.stats.copies_propagated += 1
                        copies[ins.dest] = src
                        consts.pop(ins.dest, None)
                        new_instrs.append(IRCopy(ins.dest, src, ins.ty))
                elif isinstance(ins, IRUnOp):
                    op = resolve_op(ins.operand)
                    if op in consts:
                        v = consts[op]
                        folded = self._eval_unop(ins.op, v)
                        if folded is not None:
                            consts[ins.dest] = folded
                            new_instrs.append(IRConst(ins.dest, folded, ins.ty))
                            self.stats.constants_folded += 1
                            continue
                    new_instrs.append(IRUnOp(ins.dest, ins.op, op, ins.ty))
                elif isinstance(ins, IRBinOp):
                    l = resolve_op(ins.left)
                    r = resolve_op(ins.right)
                    if l in consts and r in consts:
                        folded = self._eval_binop(ins.op, consts[l], consts[r])
                        if folded is not None:
                            consts[ins.dest] = folded
                            new_instrs.append(IRConst(ins.dest, folded, ins.ty))
                            self.stats.constants_folded += 1
                            continue
                    # Algebraic simplifications
                    if r in consts:
                        rv = consts[r]
                        if ins.op in ("+", "-") and rv == 0:
                            copies[ins.dest] = l
                            new_instrs.append(IRCopy(ins.dest, l, ins.ty))
                            self.stats.algebraic_simplifications += 1
                            continue
                        if ins.op == "*" and rv == 1:
                            copies[ins.dest] = l
                            new_instrs.append(IRCopy(ins.dest, l, ins.ty))
                            self.stats.algebraic_simplifications += 1
                            continue
                        if ins.op == "*" and rv == 0:
                            consts[ins.dest] = 0
                            new_instrs.append(IRConst(ins.dest, 0, ins.ty))
                            self.stats.algebraic_simplifications += 1
                            continue
                    new_instrs.append(IRBinOp(ins.dest, ins.op, l, r, ins.ty))
                elif isinstance(ins, IRBranch):
                    c = resolve_op(ins.cond)
                    if c in consts and isinstance(consts[c], bool):
                        target = ins.true_target if consts[c] else ins.false_target
                        new_instrs.append(IRJump(target))
                        self.stats.branches_simplified += 1
                    else:
                        new_instrs.append(IRBranch(c, ins.true_target, ins.false_target))
                else:
                    new_instrs.append(ins)

            bb.instrs = new_instrs

    def _remove_unreachable_blocks(self, fn: IRFunction) -> None:
        if not fn.blocks:
            return
        bb_map = {bb.label: bb for bb in fn.blocks}
        reachable: Set[str] = set()
        stack = [fn.blocks[0].label]
        while stack:
            lbl = stack.pop()
            if lbl in reachable or lbl not in bb_map:
                continue
            reachable.add(lbl)
            bb = bb_map[lbl]
            for ins in bb.instrs:
                if isinstance(ins, IRJump):
                    stack.append(ins.target)
                elif isinstance(ins, IRBranch):
                    stack.append(ins.true_target)
                    stack.append(ins.false_target)
        before = len(fn.blocks)
        fn.blocks = [bb for bb in fn.blocks if bb.label in reachable]
        self.stats.dead_blocks_removed += before - len(fn.blocks)

    def _dead_code_elimination(self, fn: IRFunction) -> None:
        # Collect all used variable/temp names across all instructions
        used: Set[str] = set()
        for bb in fn.blocks:
            for ins in bb.instrs:
                used |= self._instr_reads(ins)

        for bb in fn.blocks:
            kept: List[IRInstr] = []
            for ins in bb.instrs:
                if isinstance(ins, (IRConst, IRCopy, IRBinOp, IRUnOp, IRCast)):
                    # Keep only if dest is read somewhere and is a compiler temp `%t...`
                    if ins.dest.startswith("%t") and ins.dest not in used:
                        self.stats.dead_instrs_removed += 1
                        continue
                kept.append(ins)
            bb.instrs = kept

    @staticmethod
    def _instr_reads(ins: IRInstr) -> Set[str]:
        reads: Set[str] = set()
        for fname in ins.__dataclass_fields__:  # type: ignore
            if fname == "dest":
                continue
            val = getattr(ins, fname)
            if isinstance(val, str):
                reads.add(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        reads.add(item)
                    elif isinstance(item, tuple):
                        for sub in item:
                            if isinstance(sub, str):
                                reads.add(sub)
        return reads

    @staticmethod
    def _eval_unop(op: str, val: object) -> object:
        if op == "-" and isinstance(val, (int, float)) and not isinstance(val, bool):
            return -val
        if op == "!" and isinstance(val, bool):
            return not val
        return None

    @staticmethod
    def _eval_binop(op: str, l: object, r: object) -> object:
        if isinstance(l, bool) and isinstance(r, bool):
            if op == "==":
                return l == r
            if op == "!=":
                return l != r
            if op == "&&":
                return l and r
            if op == "||":
                return l or r
            return None
        if isinstance(l, (int, float)) and isinstance(r, (int, float)) and not isinstance(l, bool) and not isinstance(r, bool):
            if op == "+":
                return l + r
            if op == "-":
                return l - r
            if op == "*":
                return l * r
            if op == "/" and r != 0:
                return l // r if isinstance(l, int) and isinstance(r, int) else l / r
            if op == "%" and r != 0 and isinstance(l, int) and isinstance(r, int):
                return l % r
            if op == "==":
                return l == r
            if op == "!=":
                return l != r
            if op == "<":
                return l < r
            if op == ">":
                return l > r
            if op == "<=":
                return l <= r
            if op == ">=":
                return l >= r
            if isinstance(l, int) and isinstance(r, int):
                if op == "&":
                    return l & r
                if op == "|":
                    return l | r
                if op == "^":
                    return l ^ r
                if op == "<<":
                    return l << r
                if op == ">>":
                    return l >> r
        return None
