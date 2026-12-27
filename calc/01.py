#!/usr/bin/env python3
"""MATH-01 Numerical & Algebraic Verification Script (Python standard library only).

Covers six self-contained verifications aligned with book/01-discrete-logic-and-invariants.md:
1. Boolean algebra (De Morgan / distributivity) and vacuous truth duality.
2. Binary search loop-invariant trace, interval contraction, and JDK 32-bit signed
   integer overflow simulation (Bloch, 2006).
3. Partial-order Boolean matrices, Hasse transitive reduction, Kahn topological sort,
   and exact linear-extension counting on a 6-node build DAG.
4. Lamport scalar clocks vs. vector clocks (partial-order isomorphism and concurrency).
5. Backtracking NFA vs. Thompson state-set NFA simulation on (a?)^n a^n (Cox, 2007).
6. Join-semilattice axioms (idempotence, commutativity, associativity, monotonicity)
   for G-Counter and LWW-Element-Set with clock-skew counterexample (Shapiro et al., 2011).
"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque


# ---------------------------------------------------------------------------
# 1. Boolean Algebra & Vacuous Truth
# ---------------------------------------------------------------------------


def verify_boolean_and_vacuous_truth() -> dict[str, object]:
    """Verify De Morgan laws, distributivity, and empty-set quantifier duality."""
    demorgan_ok = True
    for a, b in itertools.product([False, True], repeat=2):
        if (not (a and b)) != ((not a) or (not b)):
            demorgan_ok = False
        if (not (a or b)) != ((not a) and (not b)):
            demorgan_ok = False

    dist_ok = True
    for a, b, c in itertools.product([False, True], repeat=3):
        if (a and (b or c)) != ((a and b) or (a and c)):
            dist_ok = False
        if (a or (b and c)) != ((a or b) and (a or c)):
            dist_ok = False

    empty: list[int] = []
    # Quantifier duality: not (forall x in S, P(x)) <=> exists x in S, not P(x)
    # Must hold for S = empty as well.
    forall_empty = all(x > 0 for x in empty)
    exists_empty = any(x <= 0 for x in empty)
    duality_on_empty = (not forall_empty) == exists_empty

    assert demorgan_ok and dist_ok and duality_on_empty
    return {
        "demorgan_4_cases_ok": demorgan_ok,
        "distributivity_8_cases_ok": dist_ok,
        "all_empty": forall_empty,
        "any_empty": exists_empty,
        "quantifier_duality_on_empty_ok": duality_on_empty,
    }


# ---------------------------------------------------------------------------
# 2. Binary Search Loop Invariant & 32-Bit Signed Overflow
# ---------------------------------------------------------------------------


def int32_wrap(x: int) -> int:
    """Wrap an arbitrary Python int to 32-bit signed two's complement range [-2^31, 2^31-1]."""
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def java_div_toward_zero(a: int, b: int) -> int:
    """Simulate Java integer division (truncation toward zero)."""
    return int(a / b)


def binary_search_with_invariant(arr: list[int], key: int) -> tuple[int, list[dict[str, int]]]:
    """Run binary search while asserting the loop invariant at every iteration.

    Loop invariant I(low, high):
      1. 0 <= low <= high + 1 <= len(arr)
      2. key in arr[0 : len(arr)]  <=>  key in arr[low : high + 1]
    """
    n = len(arr)
    low, high = 0, n - 1
    in_full = key in arr
    trace: list[dict[str, int]] = []

    def check_inv(lo: int, hi: int) -> None:
        assert 0 <= lo <= hi + 1 <= n, f"bounds violated: lo={lo}, hi={hi}, n={n}"
        in_sub = key in arr[lo : hi + 1]
        assert in_full == in_sub, f"membership invariant violated at [{lo}, {hi}]"

    # Initialization
    check_inv(low, high)
    step = 0
    while low <= high:
        step += 1
        length = high - low + 1
        mid = low + (high - low) // 2
        assert low <= mid <= high
        mid_val = arr[mid]
        trace.append(
            {
                "step": step,
                "low": low,
                "high": high,
                "len": length,
                "mid": mid,
                "mid_val": mid_val,
            }
        )
        if mid_val < key:
            low = mid + 1
        elif mid_val > key:
            high = mid - 1
        else:
            return mid, trace
        # Maintenance & strict variant decrease:
        # Since mid = low + (high - low) // 2, left half has size floor((L-1)/2)
        # and right half has size floor(L/2), so always new_len <= L // 2 < L.
        new_len = high - low + 1
        assert new_len <= length // 2 and new_len < length
        check_inv(low, high)

    # Termination: low == high + 1 => empty interval => key not in arr
    assert low == high + 1
    assert not in_full
    return -(low + 1), trace


def verify_binary_search_invariant_and_overflow() -> dict[str, object]:
    """Verify binary search invariant exhaustively and reproduce JDK 32-bit overflow."""
    # Exhaustive verification on sorted array of size 100 (all present + all gap values)
    arr100 = [2 * i + 1 for i in range(100)]
    max_steps_100 = 0
    for key in range(0, 202):
        idx, tr = binary_search_with_invariant(arr100, key)
        max_steps_100 = max(max_steps_100, len(tr))
        if key % 2 == 1 and 1 <= key <= 199:
            assert idx == (key - 1) // 2
        else:
            assert idx < 0
    assert max_steps_100 == math.floor(math.log2(100)) + 1  # 7

    # Worst-case contraction trace for N = 1024 (search key larger than max)
    arr1024 = list(range(1024))
    _, trace_1024 = binary_search_with_invariant(arr1024, 9999)
    lengths_1024 = [row["len"] for row in trace_1024] + [0]

    # Exact 32-bit signed integer overflow demonstration (Bloch, 2006)
    low = 1_500_000_000
    high = 2_000_000_000
    true_sum = low + high
    overflow_sum = int32_wrap(true_sum)
    buggy_mid = java_div_toward_zero(overflow_sum, 2)
    safe_mid_diff = low + (high - low) // 2
    safe_mid_ushr = ((low + high) & 0xFFFFFFFF) >> 1

    assert true_sum == 3_500_000_000
    assert overflow_sum == -794_967_296
    assert buggy_mid == -397_483_648
    assert safe_mid_diff == 1_750_000_000
    assert safe_mid_ushr == 1_750_000_000

    # Worst-case comparisons for N = 2^30 = 1,073,741,824
    n_billion = 1 << 30
    max_cmp_billion = math.floor(math.log2(n_billion)) + 1  # 31

    return {
        "arr100_all_202_keys_verified": True,
        "arr100_max_steps": max_steps_100,
        "arr1024_worst_steps": len(trace_1024),
        "arr1024_interval_lengths": lengths_1024,
        "low": low,
        "high": high,
        "true_sum": true_sum,
        "int32_max": (1 << 31) - 1,
        "overflow_sum_int32": overflow_sum,
        "buggy_mid_int32": buggy_mid,
        "safe_mid_diff": safe_mid_diff,
        "safe_mid_ushr": safe_mid_ushr,
        "min_array_len_for_overflow": (1 << 30) + 1,
        "max_cmp_for_2_pow_30": max_cmp_billion,
    }


# ---------------------------------------------------------------------------
# 3. Partial Orders, Boolean Matrices, Kahn Topological Sort & Linear Extensions
# ---------------------------------------------------------------------------


def bool_matmul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    """Boolean matrix product (OR of ANDs)."""
    n = len(a)
    out = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            out[i][j] = int(any(a[i][k] and b[k][j] for k in range(n)))
    return out


def verify_dag_toposort_and_linear_extensions() -> dict[str, object]:
    """Analyze a 6-node build dependency DAG: partial order matrix, Hasse cover,
    Kahn topological sort, cycle detection, and exact count of linear extensions.
    """
    nodes = ["A:core", "B:net", "C:proto", "D:store", "E:auth", "F:gw"]
    short = ["A", "B", "C", "D", "E", "F"]
    idx = {s: i for i, s in enumerate(short)}
    n = len(nodes)
    # Direct edges (also Hasse cover edges; let's add one redundant transitive edge A->D
    # to show transitive reduction removes it!)
    raw_edges = [
        ("A", "B"),
        ("A", "C"),
        ("A", "D"),  # redundant transitive edge (A->B->D and A->C->D)
        ("B", "D"),
        ("C", "D"),
        ("C", "E"),
        ("D", "F"),
        ("E", "F"),
    ]

    # Build reflexive-transitive closure M_leq (partial order matrix)
    m_leq = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    for u, v in raw_edges:
        m_leq[idx[u]][idx[v]] = 1
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if m_leq[i][k] and m_leq[k][j]:
                    m_leq[i][j] = 1

    # Check partial order axioms via matrix algebra
    reflexive = all(m_leq[i][i] == 1 for i in range(n))
    antisymmetric = all(
        not (m_leq[i][j] == 1 and m_leq[j][i] == 1)
        for i in range(n)
        for j in range(n)
        if i != j
    )
    transitive = bool_matmul(m_leq, m_leq) == m_leq
    assert reflexive and antisymmetric and transitive

    # Hasse cover matrix (transitive reduction): u covers v iff u < v and no w with u < w < v
    hasse = [[0] * n for _ in range(n)]
    hasse_edges: list[tuple[str, str]] = []
    for i in range(n):
        for j in range(n):
            if i != j and m_leq[i][j]:
                has_mid = any(
                    m_leq[i][k] and m_leq[k][j] for k in range(n) if k != i and k != j
                )
                if not has_mid:
                    hasse[i][j] = 1
                    hasse_edges.append((short[i], short[j]))

    # Kahn's algorithm (deterministic lexicographic tie-breaking)
    adj: dict[str, list[str]] = {s: [] for s in short}
    indeg: dict[str, int] = {s: 0 for s in short}
    for u, v in hasse_edges:
        adj[u].append(v)
        indeg[v] += 1

    q = deque(sorted(s for s in short if indeg[s] == 0))
    kahn_order: list[str] = []
    indeg_work = dict(indeg)
    while q:
        u = q.popleft()
        kahn_order.append(u)
        for v in sorted(adj[u]):
            indeg_work[v] -= 1
            if indeg_work[v] == 0:
                q.append(v)
        q = deque(sorted(q))
    assert len(kahn_order) == n

    # Cycle detection test: add back-edge F -> B
    indeg_cyc = dict(indeg)
    adj_cyc = {k: list(v) for k, v in adj.items()}
    adj_cyc["F"].append("B")
    indeg_cyc["B"] += 1
    q_cyc = deque(sorted(s for s in short if indeg_cyc[s] == 0))
    cyc_order: list[str] = []
    while q_cyc:
        u = q_cyc.popleft()
        cyc_order.append(u)
        for v in adj_cyc[u]:
            indeg_cyc[v] -= 1
            if indeg_cyc[v] == 0:
                q_cyc.append(v)

    # Enumerate ALL linear extensions (valid topological orders)
    all_orders: list[tuple[str, ...]] = []

    def backtrack(chosen: list[str], rem_indeg: dict[str, int]) -> None:
        if len(chosen) == n:
            all_orders.append(tuple(chosen))
            return
        avail = sorted(s for s in short if s not in chosen and rem_indeg[s] == 0)
        for u in avail:
            nxt = dict(rem_indeg)
            for v in adj[u]:
                nxt[v] -= 1
            backtrack(chosen + [u], nxt)

    backtrack([], dict(indeg))

    # Count comparable vs incomparable pairs (distinct i < j)
    comparable = 0
    incomparable = 0
    incomparable_pairs: list[tuple[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if m_leq[i][j] or m_leq[j][i]:
                comparable += 1
            else:
                incomparable += 1
                incomparable_pairs.append((short[i], short[j]))

    return {
        "nodes": nodes,
        "raw_edges_count": len(raw_edges),
        "hasse_edges": hasse_edges,
        "m_leq": m_leq,
        "hasse_matrix": hasse,
        "axioms_ok": reflexive and antisymmetric and transitive,
        "kahn_order": kahn_order,
        "cycle_test_emitted": cyc_order,
        "cycle_detected": len(cyc_order) < n,
        "linear_extension_count": len(all_orders),
        "linear_extensions": ["".join(o) for o in all_orders],
        "comparable_pairs": comparable,
        "incomparable_pairs": incomparable,
        "incomparable_pair_list": incomparable_pairs,
    }


# ---------------------------------------------------------------------------
# 4. Lamport Scalar Clocks vs. Vector Clocks
# ---------------------------------------------------------------------------


def vc_leq(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b))


def vc_lt(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    return vc_leq(a, b) and a != b


def verify_lamport_vs_vector_clocks() -> dict[str, object]:
    """Simulate a 3-process distributed execution and compare Lamport vs. Vector clocks."""
    # Events: (id, proc_idx, kind, src_event_id_or_None)
    # 3 processes: P0 (A), P1 (B), P2 (C)
    # Carefully ordered causally for deterministic simulation:
    events_spec = [
        ("a1", 0, "local", None),
        ("b1", 1, "local", None),
        ("c1", 2, "local", None),
        ("a2", 0, "send", None),  # m1: a2 -> b2
        ("b2", 1, "recv", "a2"),
        ("b3", 1, "send", None),  # m2: b3 -> c2
        ("c2", 2, "recv", "b3"),
        ("a3", 0, "local", None),
        ("c3", 2, "send", None),  # m3: c3 -> b4
        ("b4", 1, "recv", "c3"),
    ]

    lamport: dict[str, int] = {}
    vec: dict[str, tuple[int, int, int]] = {}
    proc_l = [0, 0, 0]
    proc_v = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    prev_on_proc: dict[int, str | None] = {0: None, 1: None, 2: None}
    causal_edges: list[tuple[str, str]] = []

    for eid, p, kind, src in events_spec:
        if prev_on_proc[p] is not None:
            causal_edges.append((prev_on_proc[p], eid))
        if kind == "recv" and src is not None:
            causal_edges.append((src, eid))
            proc_l[p] = max(proc_l[p], lamport[src]) + 1
            proc_v[p] = [max(proc_v[p][k], vec[src][k]) for k in range(3)]
            proc_v[p][p] += 1
        else:
            proc_l[p] += 1
            proc_v[p][p] += 1
        lamport[eid] = proc_l[p]
        vec[eid] = (proc_v[p][0], proc_v[p][1], proc_v[p][2])
        prev_on_proc[p] = eid

    # Compute exact happens-before transitive closure from causal_edges
    eids = [e[0] for e in events_spec]
    eidx = {e: i for i, e in enumerate(eids)}
    m = len(eids)
    hb = [[False] * m for _ in range(m)]
    for u, v in causal_edges:
        hb[eidx[u]][eidx[v]] = True
    for k in range(m):
        for i in range(m):
            for j in range(m):
                if hb[i][k] and hb[k][j]:
                    hb[i][j] = True

    # Verify:
    # (1) hb(u, v) => L(u) < L(v)
    # (2) hb(u, v) <=> V(u) < V(v)  (exact isomorphism!)
    lamport_false_orders: list[tuple[str, str, int, int]] = []
    concurrent_pairs: list[tuple[str, str]] = []
    causal_pairs = 0
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            u, v = eids[i], eids[j]
            is_hb = hb[i][j]
            if is_hb:
                causal_pairs += 1
                assert lamport[u] < lamport[v]
            assert is_hb == vc_lt(vec[u], vec[v]), f"VC mismatch on ({u}, {v})"
            if i < j and not hb[i][j] and not hb[j][i]:
                concurrent_pairs.append((u, v))
                if lamport[u] < lamport[v]:
                    lamport_false_orders.append((u, v, lamport[u], lamport[v]))
                elif lamport[v] < lamport[u]:
                    lamport_false_orders.append((v, u, lamport[v], lamport[u]))

    return {
        "lamport": lamport,
        "vector": vec,
        "total_events": m,
        "causal_pairs": causal_pairs,
        "concurrent_pairs_count": len(concurrent_pairs),
        "lamport_false_order_count": len(lamport_false_orders),
        "sample_false_orders": lamport_false_orders[:6],
        "vc_isomorphism_verified": True,
    }


# ---------------------------------------------------------------------------
# 5. NFA Backtracking vs. Thompson Linear-Time State-Set Simulation
# ---------------------------------------------------------------------------


def backtracking_steps_opt_a(n: int) -> int:
    """Exact recursive backtracking call count for regex (a?)^n a^n on string 'a'^n.

    Pattern has n optional 'a?' tokens followed by n mandatory 'a' tokens.
    Greedy backtracking tries matching 'a' first in each 'a?', then falls back to empty.
    """
    calls = 0

    def match(opt_idx: int, pos: int) -> bool:
        nonlocal calls
        calls += 1
        if opt_idx == n:
            # Must match n mandatory 'a's starting at pos in string of length n
            return pos == 0
        # Greedy branch 1: consume one 'a' if pos < n
        if pos < n and match(opt_idx + 1, pos + 1):
            return True
        # Branch 2: skip 'a?' (consume empty)
        return match(opt_idx + 1, pos)

    ok = match(0, 0)
    assert ok
    return calls


def thompson_nfa_steps_opt_a(n: int) -> int:
    """Thompson state-set NFA simulation step count for (a?)^n a^n on string 'a'^n.

    States 0..n correspond to consuming 0..n optional 'a?' tokens;
    states n..2n correspond to consuming 0..n mandatory 'a' tokens.
    """
    # Build epsilon-closure of state set in {0..2n}
    def eps_closure(states: set[int]) -> set[int]:
        out = set(states)
        stack = list(states)
        while stack:
            s = stack.pop()
            if s < n and (s + 1) not in out:
                out.add(s + 1)
                stack.append(s + 1)
        return out

    current = eps_closure({0})
    transitions = 0
    for _ in range(n):  # input string is 'a' * n
        nxt: set[int] = set()
        for s in current:
            transitions += 1
            if s < 2 * n:
                nxt.add(s + 1)
        current = eps_closure(nxt)
    assert (2 * n) in current
    return transitions


def verify_nfa_backtracking_vs_thompson() -> list[dict[str, int]]:
    """Compare backtracking vs. Thompson state-set transitions on (a?)^n a^n."""
    rows = []
    for n in (5, 10, 15, 20):
        bt = backtracking_steps_opt_a(n)
        th = thompson_nfa_steps_opt_a(n)
        rows.append({"n": n, "backtrack_calls": bt, "thompson_transitions": th})
    return rows


# ---------------------------------------------------------------------------
# 6. Join-Semilattice & CRDT Verification (G-Counter & LWW-Element-Set)
# ---------------------------------------------------------------------------


def gcounter_join(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(max(a, b) for a, b in zip(x, y))


def gcounter_leq(x: tuple[int, ...], y: tuple[int, ...]) -> bool:
    return all(a <= b for a, b in zip(x, y))


def verify_crdt_semilattice() -> dict[str, object]:
    """Verify G-Counter semilattice axioms on 10,000 random triples, simulate
    out-of-order / duplicated gossip convergence, and show LWW clock-skew anomaly.
    """
    rng = random.Random(42)
    trials = 10_000
    for _ in range(trials):
        x = tuple(rng.randint(0, 50) for _ in range(4))
        y = tuple(rng.randint(0, 50) for _ in range(4))
        z = tuple(rng.randint(0, 50) for _ in range(4))
        # Idempotence
        assert gcounter_join(x, x) == x
        # Commutativity
        assert gcounter_join(x, y) == gcounter_join(y, x)
        # Associativity
        assert gcounter_join(gcounter_join(x, y), z) == gcounter_join(
            x, gcounter_join(y, z)
        )
        # Monotonicity (upper bound property)
        xy = gcounter_join(x, y)
        assert gcounter_leq(x, xy) and gcounter_leq(y, xy)

    # Concrete 3-replica G-Counter evolution with out-of-order + duplicate gossip
    # Replicas R0, R1, R2
    r0 = (3, 0, 0)  # R0 increments 3 times
    r1 = (0, 5, 0)  # R1 increments 5 times
    r2 = (0, 0, 2)  # R2 increments 2 times

    # Step 1: R0 receives R1's state twice (duplicate!) and increments +1
    r0_s1 = gcounter_join(r0, r1)
    r0_s1_dup = gcounter_join(r0_s1, r1)
    assert r0_s1 == r0_s1_dup == (3, 5, 0)
    r0_s2 = (r0_s1[0] + 1, r0_s1[1], r0_s1[2])  # (4, 5, 0)

    # Step 2: R2 receives R1, then increments +2, then receives stale r0=(3,0,0) and fresh r0_s2=(4,5,0)
    r2_s1 = gcounter_join(r2, r1)  # (0, 5, 2)
    r2_s2 = (r2_s1[0], r2_s1[1], r2_s1[2] + 2)  # (0, 5, 4)
    r2_s3 = gcounter_join(gcounter_join(r2_s2, r0), r0_s2)  # (4, 5, 4)

    # Final full gossip in two completely different orders
    r0_final = gcounter_join(r0_s2, r2_s2)  # (4, 5, 4)
    r1_final = gcounter_join(gcounter_join(r1, r2_s2), r0_s2)  # (4, 5, 4)
    assert r0_final == r1_final == r2_s3 == (4, 5, 4)
    assert sum(r0_final) == 13

    # LWW-Element-Set semilattice merge + physical clock skew anomaly
    # State = (add_ts_map, rem_ts_map); join takes max timestamp per key.
    # Membership: key in set iff add_ts.get(k, -1) >= rem_ts.get(k, -1) (add-wins bias on tie).
    def lww_join(
        s1: tuple[dict[str, int], dict[str, int]],
        s2: tuple[dict[str, int], dict[str, int]],
    ) -> tuple[dict[str, int], dict[str, int]]:
        a_out = dict(s1[0])
        for k, v in s2[0].items():
            a_out[k] = max(a_out.get(k, -1), v)
        r_out = dict(s1[1])
        for k, v in s2[1].items():
            r_out[k] = max(r_out.get(k, -1), v)
        return a_out, r_out

    # Scenario: Real wall time t=1000ms: Node A removes "itemX" (A's clock is +200ms fast -> ts=1200).
    # Real wall time t=1050ms (causally AFTER A's delete): Node B re-adds "itemX" (B's clock is accurate -> ts=1050).
    node_a = ({}, {"itemX": 1200})
    node_b = ({"itemX": 1050}, {})
    merged_ab = lww_join(node_a, node_b)
    merged_ba = lww_join(node_b, node_a)
    assert merged_ab == merged_ba  # Strong Eventual Consistency holds!
    present_after_merge = merged_ab[0].get("itemX", -1) >= merged_ab[1].get("itemX", -1)
    assert present_after_merge is False  # Yet the causally later add at real t=1050ms is lost!

    return {
        "random_trials_verified": trials,
        "gcounter_steps": {
            "r0_init": r0,
            "r1_init": r1,
            "r2_init": r2,
            "r0_after_r1_and_inc": r0_s2,
            "r2_after_r1_and_inc": r2_s2,
            "converged_state": r0_final,
            "converged_sum": sum(r0_final),
        },
        "lww_convergent": merged_ab == merged_ba,
        "lww_merged_add_ts": merged_ab[0]["itemX"],
        "lww_merged_rem_ts": merged_ab[1]["itemX"],
        "lww_item_present_after_later_add": present_after_merge,
    }


def main() -> None:
    print("=== 1. Boolean Algebra & Vacuous Truth ===")
    r1 = verify_boolean_and_vacuous_truth()
    for k, v in r1.items():
        print(f"  {k}: {v}")

    print("\n=== 2. Binary Search Invariant & 32-Bit Signed Overflow ===")
    r2 = verify_binary_search_invariant_and_overflow()
    for k, v in r2.items():
        print(f"  {k}: {v}")

    print("\n=== 3. Partial Order DAG, Kahn TopoSort & Linear Extensions ===")
    r3 = verify_dag_toposort_and_linear_extensions()
    for k, v in r3.items():
        if k in ("m_leq", "hasse_matrix"):
            print(f"  {k}:")
            for row in v:
                print(f"    {row}")
        else:
            print(f"  {k}: {v}")

    print("\n=== 4. Lamport Scalar Clock vs. Vector Clock ===")
    r4 = verify_lamport_vs_vector_clocks()
    for k, v in r4.items():
        print(f"  {k}: {v}")

    print("\n=== 5. NFA Backtracking vs. Thompson Linear-Time Simulation ===")
    r5 = verify_nfa_backtracking_vs_thompson()
    for row in r5:
        print(f"  n={row['n']:2d} | backtrack_calls={row['backtrack_calls']:9d} | thompson_transitions={row['thompson_transitions']:4d}")

    print("\n=== 6. Join-Semilattice & CRDT (G-Counter vs. LWW-Element-Set) ===")
    r6 = verify_crdt_semilattice()
    for k, v in r6.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
