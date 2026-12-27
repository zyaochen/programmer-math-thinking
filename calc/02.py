#!/usr/bin/env python3
"""MATH-02 Formal Verification & Type System Verification Script (Python stdlib only).

Covers five self-contained verifications aligned with
book/02-formal-verification-and-proof-thinking.md:
1. Curry-Howard correspondence: constructive combinators (I, K, S),
   currying cardinality isomorphism |C^(A x B)| == |(C^B)^A|, distributivity
   |A x (B + C)| == |A x B| + |A x C|, and constructive vs. non-constructive
   proof witness for irrational^irrational = rational.
2. Algebraic Data Type (ADT) cardinality arithmetic:
   - 4 Boolean flags (2^4 = 16 states, 12 illegal = 75.0%) vs. exact 4-way sum type (4 states).
   - Stateful request record with payload/error (2^3 * 11 * 6 = 528 states, 511 illegal = 96.78%)
     vs. exact sum type Idle | Loading | Ready(T) | Failed(E) (1 + 1 + 10 + 5 = 17 states).
3. Two-thread concurrent account withdrawal & mutex BFS model checker:
   - Model A (Lock-free check-then-act): finds shortest counterexample trace violating
     Safety (bal >= 0), counts reachable states/transitions and violating states.
   - Model B (Single mutex): verifies 0 Safety violations, 0 deadlocks, and conservation
     invariant (bal + 60 * ok == 100) across all reachable states.
   - Model C (AB-BA dual-lock transfer): verifies Safety holds everywhere while Liveness
     fails via a 2-step deadlock trace.
4. Multi-node state-space explosion k^N vs. symmetry reduction C(N + k - 1, k - 1)
   (Emerson & Sistla, 1996), with brute-force canonical-orbit verification at N=4, k=4.
5. Dependent-type length-indexed vector Vec(n) static invariant simulation
   (append preserves length n + m; head requires n >= 1).
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from typing import Callable, TypeVar

A = TypeVar("A")
B = TypeVar("B")
C = TypeVar("C")


# ---------------------------------------------------------------------------
# 1. Curry-Howard Combinators & Constructive Witness
# ---------------------------------------------------------------------------


def ch_id(a: A) -> A:
    """Proof term for A -> A (Identity / I combinator)."""
    return a


def ch_const(a: A) -> Callable[[B], A]:
    """Proof term for A -> (B -> A) (Weakening / K combinator)."""
    return lambda _b: a


def ch_subst(
    f: Callable[[A], Callable[[B], C]],
) -> Callable[[Callable[[A], B]], Callable[[A], C]]:
    """Proof term for (A -> B -> C) -> (A -> B) -> A -> C (S combinator)."""
    return lambda g: lambda a: f(a)(g(a))


def curry(f: Callable[[tuple[A, B]], C]) -> Callable[[A], Callable[[B], C]]:
    """Witness of ((A x B) -> C) -> (A -> (B -> C))."""
    return lambda a: lambda b: f((a, b))


def uncurry(g: Callable[[A], Callable[[B], C]]) -> Callable[[tuple[A, B]], C]:
    """Witness of (A -> (B -> C)) -> ((A x B) -> C)."""
    return lambda pair: g(pair[0])(pair[1])


def verify_curry_howard_and_constructive() -> dict[str, object]:
    """Verify Curry-Howard combinators, finite function-space bijections,
    and constructive witness for irrational^irrational = rational.
    """
    assert ch_id(42) == 42
    assert ch_const("proof")(999) == "proof"
    # S combinator test: f(x)(y) = x + y, g(x) = 2*x => S(f)(g)(7) = 7 + 14 = 21
    assert ch_subst(lambda x: lambda y: x + y)(lambda x: 2 * x)(7) == 21

    # Finite sets |A|=2, |B|=3, |C|=2
    set_a = (0, 1)
    set_b = (0, 1, 2)
    set_c = (0, 1)
    pairs = list(itertools.product(set_a, set_b))  # |A x B| = 6
    # Enumerate all functions (A x B) -> C: 2^6 = 64
    all_pair_fns = list(itertools.product(set_c, repeat=len(pairs)))
    # Enumerate all curried functions A -> (B -> C): (2^3)^2 = 8^2 = 64
    b_to_c = list(itertools.product(set_c, repeat=len(set_b)))  # 8
    all_curried_fns = list(itertools.product(b_to_c, repeat=len(set_a)))  # 64

    # Verify round-trip bijection on all 64 functions
    for table in all_pair_fns:
        fn = lambda p, t=table: t[pairs.index(p)]  # noqa: E731
        rt = uncurry(curry(fn))
        for p in pairs:
            assert rt(p) == fn(p)

    # Distributivity |A x (B + C)| == |A x B| + |A x C|
    lhs_dist = len(set_a) * (len(set_b) + len(set_c))
    rhs_dist = len(set_a) * len(set_b) + len(set_a) * len(set_c)
    assert lhs_dist == rhs_dist == 10

    # Constructive witness: a = sqrt(2), b = 2 * log2(3) = log2(9)
    # a^b = (2^(1/2))^(log2(9)) = 2^(log2(3)) = 3 (rational!)
    a_val = math.sqrt(2.0)
    b_val = 2.0 * math.log2(3.0)
    power_val = a_val**b_val
    err = abs(power_val - 3.0)
    assert err < 1e-14

    return {
        "combinators_ok": True,
        "abs_A_B_C": (len(set_a), len(set_b), len(set_c)),
        "pair_fn_count": len(all_pair_fns),
        "curried_fn_count": len(all_curried_fns),
        "distributivity_card": lhs_dist,
        "constructive_a": a_val,
        "constructive_b": b_val,
        "constructive_power": power_val,
        "constructive_err": err,
    }


# ---------------------------------------------------------------------------
# 2. Algebraic Data Type (ADT) Cardinality Arithmetic
# ---------------------------------------------------------------------------


def verify_adt_cardinality() -> dict[str, object]:
    """Compare illegal-state blowup in Boolean-flag records vs. exact sum types.

    Case 1 (4-state lifecycle):
      4 Boolean flags (is_idle, is_connecting, is_connected, is_closed) -> 2^4 = 16 states.
      Valid states: exactly one flag True (4 states). Illegal states: 12 (75.0%).
      Sum type: Idle | Connecting | Connected | Closed -> 1 + 1 + 1 + 1 = 4 states (0 illegal).

    Case 2 (Request state with payload T and error E, |T|=10, |E|=5):
      Naive product: (is_loading: bool, is_error: bool, is_ready: bool,
                      data: Option<T>, err: Option<E>)
        Cardinality = 2^3 * (|T| + 1) * (|E| + 1) = 8 * 11 * 6 = 528.
      Exact sum type: Idle | Loading | Ready(T) | Failed(E)
        Cardinality = 1 + 1 + |T| + |E| = 17.
      Illegal states eliminated: 528 - 17 = 511 (96.7803%).
    """
    all_4flags = list(itertools.product([False, True], repeat=4))
    by_ones = {k: sum(1 for s in all_4flags if sum(s) == k) for k in range(5)}
    valid_4flags = by_ones[1]
    illegal_4flags = len(all_4flags) - valid_4flags
    sum_4_card = 1 + 1 + 1 + 1
    assert len(all_4flags) == 16 and valid_4flags == 4 and illegal_4flags == 12
    assert sum_4_card == 4

    card_t, card_e = 10, 5
    naive_req_card = (2**3) * (card_t + 1) * (card_e + 1)
    exact_req_card = 1 + 1 + card_t + card_e
    illegal_req = naive_req_card - exact_req_card
    illegal_req_pct = 100.0 * illegal_req / naive_req_card
    ratio_req = naive_req_card / exact_req_card

    assert naive_req_card == 528 and exact_req_card == 17 and illegal_req == 511

    # General n-flag table for n = 2..8
    flag_table = []
    for n in [2, 3, 4, 5, 6, 8]:
        raw = 2**n
        illegal = raw - n
        pct = 100.0 * illegal / raw
        flag_table.append((n, raw, n, illegal, pct))

    return {
        "four_flags_total": len(all_4flags),
        "four_flags_by_ones": by_ones,
        "four_flags_valid": valid_4flags,
        "four_flags_illegal": illegal_4flags,
        "four_flags_illegal_pct": 100.0 * illegal_4flags / len(all_4flags),
        "sum_4_card": sum_4_card,
        "req_naive_card": naive_req_card,
        "req_exact_card": exact_req_card,
        "req_illegal": illegal_req,
        "req_illegal_pct": illegal_req_pct,
        "req_ratio": ratio_req,
        "flag_table": flag_table,
    }


# ---------------------------------------------------------------------------
# 3. Two-Thread Concurrent State-Machine BFS Model Checker
# ---------------------------------------------------------------------------


def bfs_explore(
    init_state: tuple,
    next_fn: Callable[[tuple], list[tuple[str, tuple]]],
    safety_fn: Callable[[tuple], bool],
    terminal_fn: Callable[[tuple], bool],
) -> dict[str, object]:
    """Explicit-state BFS model checker.

    Returns reachable state count, transition count, shortest safety counterexample,
    violating state count, deadlock states (non-terminal states with zero outgoing transitions),
    and terminal states reached.
    """
    visited: dict[tuple, tuple[tuple | None, str | None]] = {init_state: (None, None)}
    queue: deque[tuple] = deque([init_state])
    transitions = 0
    safety_violations: list[tuple] = []
    shortest_ce: list[tuple[str, tuple]] | None = None
    deadlocks: list[tuple] = []
    shortest_deadlock: list[tuple[str, tuple]] | None = None
    terminals: list[tuple] = []

    def reconstruct(state: tuple) -> list[tuple[str, tuple]]:
        path: list[tuple[str, tuple]] = []
        cur: tuple | None = state
        while cur is not None:
            parent, action = visited[cur]
            if action is not None:
                path.append((action, cur))
            cur = parent
        path.reverse()
        return path

    while queue:
        st = queue.popleft()
        if not safety_fn(st):
            safety_violations.append(st)
            if shortest_ce is None:
                shortest_ce = reconstruct(st)

        succs = next_fn(st)
        transitions += len(succs)
        if not succs:
            if terminal_fn(st):
                terminals.append(st)
            else:
                deadlocks.append(st)
                if shortest_deadlock is None:
                    shortest_deadlock = reconstruct(st)
            continue

        for act, nxt in succs:
            if nxt not in visited:
                visited[nxt] = (st, act)
                queue.append(nxt)

    return {
        "reachable_states": len(visited),
        "transitions": transitions,
        "safety_violation_count": len(safety_violations),
        "shortest_safety_ce": shortest_ce,
        "deadlock_count": len(deadlocks),
        "shortest_deadlock": shortest_deadlock,
        "terminal_states": terminals,
    }


def run_model_a_lock_free() -> dict[str, object]:
    """Model A: Two threads check-then-act withdraw 60 from shared balance 100 without lock.

    State: (pc0, pc1, r0, r1, bal, ok)
      PC values:
        0 = IDLE   -> read shared bal into local r_i -> PC=1
        1 = CHECK  -> if r_i >= 60 goto PC=2 else goto PC=3
        2 = DEDUCT -> bal := bal - 60; ok := ok + 1 -> PC=3
        3 = DONE
    Safety invariant: bal >= 0 and bal + 60 * ok == 100.
    """
    init = (0, 0, None, None, 100, 0)

    def next_states(st: tuple) -> list[tuple[str, tuple]]:
        pc0, pc1, r0, r1, bal, ok = st
        out: list[tuple[str, tuple]] = []
        # Thread 0 step
        if pc0 == 0:
            out.append(("T0:read(bal)", (1, pc1, bal, r1, bal, ok)))
        elif pc0 == 1:
            if r0 >= 60:
                out.append(("T0:check(r0>=60)->ok", (2, pc1, r0, r1, bal, ok)))
            else:
                out.append(("T0:check(r0<60)->abort", (3, pc1, r0, r1, bal, ok)))
        elif pc0 == 2:
            out.append(("T0:deduct(bal-=60)", (3, pc1, r0, r1, bal - 60, ok + 1)))
        # Thread 1 step
        if pc1 == 0:
            out.append(("T1:read(bal)", (pc0, 1, r0, bal, bal, ok)))
        elif pc1 == 1:
            if r1 >= 60:
                out.append(("T1:check(r1>=60)->ok", (pc0, 2, r0, r1, bal, ok)))
            else:
                out.append(("T1:check(r1<60)->abort", (pc0, 3, r0, r1, bal, ok)))
        elif pc1 == 2:
            out.append(("T1:deduct(bal-=60)", (pc0, 3, r0, r1, bal - 60, ok + 1)))
        return out

    def safety(st: tuple) -> bool:
        _, _, _, _, bal, ok = st
        return bal >= 0 and (bal + 60 * ok == 100)

    def terminal(st: tuple) -> bool:
        return st[0] == 3 and st[1] == 3

    return bfs_explore(init, next_states, safety, terminal)


def run_model_b_mutex() -> dict[str, object]:
    """Model B: Same two-thread withdrawal protected by a single atomic mutex.

    State: (pc0, pc1, r0, r1, bal, ok, lock)
      PC values:
        0 = IDLE    -> if lock is None: lock := i -> PC=1
        1 = READ    -> r_i := bal -> PC=2
        2 = CHECK   -> if r_i >= 60: bal -= 60; ok += 1; goto PC=3 else goto PC=3
        3 = UNLOCK  -> lock := None -> PC=4
        4 = DONE
    Safety invariant: bal >= 0, bal + 60 * ok == 100, and mutual exclusion (not both in 1..3).
    """
    init = (0, 0, None, None, 100, 0, None)

    def next_states(st: tuple) -> list[tuple[str, tuple]]:
        pc0, pc1, r0, r1, bal, ok, lock = st
        out: list[tuple[str, tuple]] = []
        # Thread 0
        if pc0 == 0 and lock is None:
            out.append(("T0:acquire", (1, pc1, r0, r1, bal, ok, 0)))
        elif pc0 == 1:
            out.append(("T0:read(bal)", (2, pc1, bal, r1, bal, ok, lock)))
        elif pc0 == 2:
            if r0 >= 60:
                out.append(("T0:deduct(bal-=60)", (3, pc1, r0, r1, bal - 60, ok + 1, lock)))
            else:
                out.append(("T0:abort(r0<60)", (3, pc1, r0, r1, bal, ok, lock)))
        elif pc0 == 3:
            out.append(("T0:release", (4, pc1, r0, r1, bal, ok, None)))
        # Thread 1
        if pc1 == 0 and lock is None:
            out.append(("T1:acquire", (pc0, 1, r0, r1, bal, ok, 1)))
        elif pc1 == 1:
            out.append(("T1:read(bal)", (pc0, 2, r0, bal, bal, ok, lock)))
        elif pc1 == 2:
            if r1 >= 60:
                out.append(("T1:deduct(bal-=60)", (pc0, 3, r0, r1, bal - 60, ok + 1, lock)))
            else:
                out.append(("T1:abort(r1<60)", (pc0, 3, r0, r1, bal, ok, lock)))
        elif pc1 == 3:
            out.append(("T1:release", (pc0, 4, r0, r1, bal, ok, None)))
        return out

    def safety(st: tuple) -> bool:
        pc0, pc1, _, _, bal, ok, _ = st
        mutex_ok = not (pc0 in (1, 2, 3) and pc1 in (1, 2, 3))
        return mutex_ok and bal >= 0 and (bal + 60 * ok == 100)

    def terminal(st: tuple) -> bool:
        return st[0] == 4 and st[1] == 4

    return bfs_explore(init, next_states, safety, terminal)


def run_model_c_abba_deadlock() -> dict[str, object]:
    """Model C: Dual-account transfer with opposite lock order (AB vs BA).

    T0 transfers 30 from A to B (locks A then B).
    T1 transfers 20 from B to A (locks B then A).
    Initial: bal_a=100, bal_b=100.
    Safety: bal_a + bal_b == 200 and bal_a >= 0 and bal_b >= 0 and no dual ownership.
    Liveness (deadlock freedom): non-terminal states must have outgoing transitions.
    """
    # State: (pc0, pc1, lock_a, lock_b, bal_a, bal_b)
    # PC: 0=IDLE, 1=HOLD_FIRST, 2=HOLD_BOTH, 3=DONE
    init = (0, 0, None, None, 100, 100)

    def next_states(st: tuple) -> list[tuple[str, tuple]]:
        pc0, pc1, la, lb, ba, bb = st
        out: list[tuple[str, tuple]] = []
        # T0: lock A -> lock B -> transfer 30 A->B and release both
        if pc0 == 0 and la is None:
            out.append(("T0:lock(A)", (1, pc1, 0, lb, ba, bb)))
        elif pc0 == 1 and lb is None:
            out.append(("T0:lock(B)", (2, pc1, la, 0, ba, bb)))
        elif pc0 == 2:
            out.append(("T0:transfer(30)&unlock", (3, pc1, None, None, ba - 30, bb + 30)))
        # T1: lock B -> lock A -> transfer 20 B->A and release both
        if pc1 == 0 and lb is None:
            out.append(("T1:lock(B)", (pc0, 1, la, 1, ba, bb)))
        elif pc1 == 1 and la is None:
            out.append(("T1:lock(A)", (pc0, 2, 1, lb, ba, bb)))
        elif pc1 == 2:
            out.append(("T1:transfer(20)&unlock", (pc0, 3, None, None, ba + 20, bb - 20)))
        return out

    def safety(st: tuple) -> bool:
        _, _, _, _, ba, bb = st
        return ba >= 0 and bb >= 0 and (ba + bb == 200)

    def terminal(st: tuple) -> bool:
        return st[0] == 3 and st[1] == 3

    return bfs_explore(init, next_states, safety, terminal)


def verify_concurrent_bfs_model_checker() -> dict[str, object]:
    """Run all three concurrent BFS models and assert key findings."""
    res_a = run_model_a_lock_free()
    res_b = run_model_b_mutex()
    res_c = run_model_c_abba_deadlock()

    assert res_a["safety_violation_count"] > 0
    assert res_a["shortest_safety_ce"] is not None
    assert res_b["safety_violation_count"] == 0 and res_b["deadlock_count"] == 0
    assert all(t[4] == 40 and t[5] == 1 and t[6] is None for t in res_b["terminal_states"])
    assert res_c["safety_violation_count"] == 0 and res_c["deadlock_count"] == 1
    assert len(res_c["shortest_deadlock"]) == 2

    return {"model_a": res_a, "model_b": res_b, "model_c": res_c}


# ---------------------------------------------------------------------------
# 4. State-Space Explosion k^N & Symmetry Reduction C(N+k-1, k-1)
# ---------------------------------------------------------------------------


def verify_state_space_and_symmetry() -> dict[str, object]:
    """Compute exact raw state space k^N vs. permutation-symmetry quotient
    C(N + k - 1, k - 1) for N symmetric nodes each with k local states.
    Also brute-force verify canonical orbits for N=4, k=4.
    """
    k_main = 4
    ns = [1, 2, 3, 4, 5, 6, 8, 10, 12]
    table_k4 = []
    for n in ns:
        raw = k_main**n
        sym = math.comb(n + k_main - 1, k_main - 1)
        ratio = raw / sym
        table_k4.append((n, raw, sym, ratio))

    # Compare k = 3, 4, 5 at N = 6 and N = 8
    multi_k = {}
    for k in (3, 4, 5):
        rows = []
        for n in (2, 4, 6, 8, 10):
            raw = k**n
            sym = math.comb(n + k - 1, k - 1)
            rows.append((n, raw, sym, raw / sym))
        multi_k[k] = rows

    # Brute-force canonical-orbit verification at N=4, k=4
    all_tuples = list(itertools.product(range(4), repeat=4))
    orbits = {tuple(sorted(t)) for t in all_tuples}
    assert len(all_tuples) == 256
    assert len(orbits) == math.comb(4 + 4 - 1, 4 - 1) == 35

    return {
        "k_main": k_main,
        "table_k4": table_k4,
        "multi_k": multi_k,
        "bruteforce_n4_k4_raw": len(all_tuples),
        "bruteforce_n4_k4_orbits": len(orbits),
    }


# ---------------------------------------------------------------------------
# 5. Dependent-Type Length-Indexed Vector Simulation
# ---------------------------------------------------------------------------


class LengthError(TypeError):
    """Raised to simulate a compile-time dependent-type length mismatch."""


class IndexedVec:
    """Runtime simulation of dependent type Vec(T, n) in Lean 4.

    In Lean 4 (`Vect α n`), the length index `n` lives in the type and is
    checked at compile time before execution. Here we enforce the exact same
    algebraic laws: `append` maps (n, m) -> n + m, and `head` requires n >= 1.
    """

    def __init__(self, length: int, items: tuple[object, ...]) -> None:
        if len(items) != length:
            raise LengthError(f"Expected Vec({length}), got {len(items)} items")
        self.n = length
        self.items = items

    def append(self, other: "IndexedVec") -> "IndexedVec":
        return IndexedVec(self.n + other.n, self.items + other.items)

    def head(self) -> object:
        if self.n < 1:
            raise LengthError("Type error: head requires Vec(n+1), cannot accept Vec(0)")
        return self.items[0]


def verify_dependent_vector() -> dict[str, object]:
    """Verify length-indexed vector append law and empty-vector rejection."""
    v1 = IndexedVec(2, ("a", "b"))
    v2 = IndexedVec(3, ("c", "d", "e"))
    v3 = v1.append(v2)
    assert v3.n == 5 and v3.head() == "a"

    empty = IndexedVec(0, ())
    rejected = False
    try:
        empty.head()
    except LengthError:
        rejected = True
    assert rejected

    return {
        "v1_len": v1.n,
        "v2_len": v2.n,
        "append_len": v3.n,
        "head_of_append": v3.head(),
        "empty_head_rejected": rejected,
    }


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------


def main() -> None:
    print("=== 1. Curry-Howard Combinators & Constructive Witness ===")
    r1 = verify_curry_howard_and_constructive()
    print(f"  Combinators I/K/S verified: {r1['combinators_ok']}")
    print(
        f"  |A|,|B|,|C| = {r1['abs_A_B_C']}: |(A x B) -> C| = {r1['pair_fn_count']}, "
        f"|A -> (B -> C)| = {r1['curried_fn_count']}"
    )
    print(f"  Distributivity |A x (B + C)| == |A x B| + |A x C| = {r1['distributivity_card']}")
    print(
        f"  Constructive witness: a=sqrt(2)={r1['constructive_a']:.10f}, "
        f"b=2*log2(3)={r1['constructive_b']:.10f}, "
        f"a^b={r1['constructive_power']:.15f} (|err|={r1['constructive_err']:.2e})"
    )

    print("\n=== 2. Algebraic Data Type Cardinality Arithmetic ===")
    r2 = verify_adt_cardinality()
    print(
        f"  4-flag struct: total={r2['four_flags_total']}, valid={r2['four_flags_valid']}, "
        f"illegal={r2['four_flags_illegal']} ({r2['four_flags_illegal_pct']:.1f}%)"
    )
    print(f"  4-flag Hamming weight breakdown: {r2['four_flags_by_ones']}")
    print(f"  4-branch sum type cardinality: {r2['sum_4_card']} (0 illegal)")
    print(
        f"  Request record (|T|=10, |E|=5): naive={r2['req_naive_card']}, "
        f"exact sum={r2['req_exact_card']}, illegal={r2['req_illegal']} "
        f"({r2['req_illegal_pct']:.2f}%), ratio={r2['req_ratio']:.2f}x"
    )
    print("  General n-flag table (n, 2^n, valid=n, illegal, illegal%):")
    for n, raw, valid, ill, pct in r2["flag_table"]:
        print(f"    n={n:2d}: raw={raw:4d}, sum={valid:2d}, illegal={ill:4d} ({pct:6.2f}%)")

    print("\n=== 3. Two-Thread Concurrent BFS Model Checker ===")
    r3 = verify_concurrent_bfs_model_checker()
    ma, mb, mc = r3["model_a"], r3["model_b"], r3["model_c"]
    print(
        f"  Model A (lock-free): states={ma['reachable_states']}, "
        f"transitions={ma['transitions']}, safety_violations={ma['safety_violation_count']}, "
        f"deadlocks={ma['deadlock_count']}, shortest_ce_steps={len(ma['shortest_safety_ce'])}"
    )
    print("  Model A shortest Safety counterexample trace:")
    for idx, (act, st) in enumerate(ma["shortest_safety_ce"], 1):
        print(f"    step {idx}: {act:24s} -> pc=({st[0]},{st[1]}), r=({st[2]},{st[3]}), bal={st[4]}, ok={st[5]}")
    print(f"  Model A terminal states: {ma['terminal_states']}")
    print(
        f"  Model B (single mutex): states={mb['reachable_states']}, "
        f"transitions={mb['transitions']}, safety_violations={mb['safety_violation_count']}, "
        f"deadlocks={mb['deadlock_count']}, terminals={len(mb['terminal_states'])}"
    )
    print(f"  Model B terminal states: {mb['terminal_states']}")
    print(
        f"  Model C (AB-BA dual lock): states={mc['reachable_states']}, "
        f"transitions={mc['transitions']}, safety_violations={mc['safety_violation_count']}, "
        f"deadlocks={mc['deadlock_count']}, shortest_deadlock_steps={len(mc['shortest_deadlock'])}"
    )
    print("  Model C shortest Liveness (deadlock) trace:")
    for idx, (act, st) in enumerate(mc["shortest_deadlock"], 1):
        print(f"    step {idx}: {act:24s} -> pc=({st[0]},{st[1]}), locks=(A:{st[2]},B:{st[3]}), bal=({st[4]},{st[5]})")

    print("\n=== 4. State-Space Explosion k^N vs. Symmetry Reduction C(N+k-1, k-1) ===")
    r4 = verify_state_space_and_symmetry()
    print(f"  Brute-force orbit check (N=4, k=4): raw={r4['bruteforce_n4_k4_raw']}, orbits={r4['bruteforce_n4_k4_orbits']}")
    print("  Table for k = 4 local states per node:")
    for n, raw, sym, ratio in r4["table_k4"]:
        print(f"    N={n:2d}: k^N={raw:11,d}, C(N+3,3)={sym:5,d}, reduction={ratio:10.2f}x")
    print("  Multi-k comparison at N=8:")
    for k in (3, 4, 5):
        row_n8 = [row for row in r4["multi_k"][k] if row[0] == 8][0]
        print(f"    k={k}, N=8: k^N={row_n8[1]:9,d}, sym={row_n8[2]:5,d}, reduction={row_n8[3]:9.2f}x")

    print("\n=== 5. Dependent-Type Length-Indexed Vector Vec(n) ===")
    r5 = verify_dependent_vector()
    print(
        f"  Vec({r5['v1_len']}) ++ Vec({r5['v2_len']}) -> Vec({r5['append_len']}), "
        f"head={r5['head_of_append']!r}, empty.head() rejected={r5['empty_head_rejected']}"
    )


if __name__ == "__main__":
    main()
