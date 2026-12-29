#!/usr/bin/env python3
"""MATH-23 Numerical & Algorithmic Verification Script (Python standard library only).

Covers six self-contained verifications aligned with
book/23-complexity-recurrences-and-amortized-analysis.md:
1. Asymptotic growth orders and hardware-constant crossover points (insertion vs merge,
   sequential cache-line scan vs pointer-chasing binary tree lookup).
2. Master Theorem exact recurrence counts across Cases 1, 2, 3 (Binary Search, Merge
   Sort, Naive vs Strassen matrix multiplication, geometric halving) plus Akra-Bazzi
   unbalanced median-of-medians (BFPRT) recurrence.
3. Amortized analysis and Tarjan potential method: binary counter exact bit-flip identity,
   dynamic array growth factors g in {1.125, 1.25, 1.5, 2.0} with golden-ratio memory
   reuse check, step-by-step potential verification, and 1/2-shrink thrashing vs 1/4-shrink.
4. Randomized Skip List (Pugh 1990 / Redis t_zset.c) empirical vs theoretical pointer
   overhead, height, and comparison count for p in {0.25, 0.5} plus optimal p = 1/e scan.
5. External-memory block I/O model (Aggarwal-Vitter): 2-way vs (M/B)-way external merge
   sort pass and block I/O counts.
6. Storage engine RUM trade-off model: B+Tree (4 KiB / 16 KiB pages, Yao ln 2 fill factor)
   vs Leveled LSM-Tree vs Size-Tiered LSM-Tree across N in {1e7, 1e8, 1e9}, plus RUM
   Pareto scan over size ratio T and Monkey uneven Bloom filter allocation.
"""

from __future__ import annotations

import math
import random


# ---------------------------------------------------------------------------
# 1. Asymptotic Growth Orders & Hardware-Constant Crossovers
# ---------------------------------------------------------------------------


def verify_asymptotic_crossover() -> dict[str, object]:
    """Compare growth orders and compute exact hardware-constant crossover sizes.

    Models:
      - Insertion sort: c1 * n^2  (c1 = 0.25 ns, contiguous L1 sequential access)
      - Merge sort:     c2 * n * log2(n)  (c2 = 3.0 ns, merge buffer & recursion)
      - Linear scan:    0.5 * n ns  (sequential cache-line prefetch)
      - Pointer BST:    45.0 * log2(n) ns  (random L3/DRAM pointer chasing)
    """
    c1_ins, c2_mrg = 0.25, 3.0
    ins_mrg_cross = 2
    while c1_ins * ins_mrg_cross * ins_mrg_cross <= c2_mrg * ins_mrg_cross * math.log2(
        ins_mrg_cross
    ):
        ins_mrg_cross += 1

    c_seq, c_ptr = 0.5, 45.0
    seq_ptr_cross = 2
    while c_seq * seq_ptr_cross <= c_ptr * math.log2(seq_ptr_cross):
        seq_ptr_cross += 1

    growth_table = []
    for n in (10, 100, 1000, 10000, 1_000_000, 1_000_000_000):
        growth_table.append(
            {
                "n": n,
                "log2_n": round(math.log2(n), 2),
                "sqrt_n": round(math.sqrt(n), 2),
                "n_log2_n": round(n * math.log2(n), 1),
                "n_sq": n * n,
            }
        )

    return {
        "ins_vs_merge_crossover_n": ins_mrg_cross,
        "ins_time_at_cross_ns": round(c1_ins * ins_mrg_cross**2, 2),
        "mrg_time_at_cross_ns": round(
            c2_mrg * ins_mrg_cross * math.log2(ins_mrg_cross), 2
        ),
        "seq_vs_ptr_crossover_n": seq_ptr_cross,
        "seq_time_at_cross_ns": round(c_seq * seq_ptr_cross, 2),
        "ptr_time_at_cross_ns": round(c_ptr * math.log2(seq_ptr_cross), 2),
        "growth_table": growth_table,
    }


# ---------------------------------------------------------------------------
# 2. Master Theorem Exact Recurrences & Akra-Bazzi Unbalanced Split
# ---------------------------------------------------------------------------


def verify_master_theorem_recurrences() -> dict[str, object]:
    """Evaluate exact recurrences for Cases 1, 2, 3 and Akra-Bazzi unbalanced split.

    Recurrences (for n = 2^k, k = 0..10):
      - Binary search (Case 2, a=1, b=2, f(n)=1): T(n) = T(n/2) + 1, T(1) = 1
      - Merge sort    (Case 2, a=2, b=2, f(n)=n): T(n) = 2T(n/2) + n, T(1) = 0
      - Naive MatMul  (Case 1, a=8, b=2, f(n)=n^2): T(n) = 8T(n/2) + n^2, T(1) = 1
      - Strassen      (Case 1, a=7, b=2, f(n)=4.5 n^2): T(n) = 7T(n/2) + 4.5 n^2, T(1) = 1
        (18 matrix additions of size (n/2)x(n/2) = 18 * n^2 / 4 = 4.5 n^2 scalar ops)
      - Halving       (Case 3, a=1, b=2, f(n)=n): T(n) = T(n/2) + n, T(1) = 1
    Akra-Bazzi BFPRT:
      - T(n) = T(floor(n/5)) + T(floor(7n/10)) + n, T(n)=n for n <= 10
    """
    rows = []
    t_bs, t_ms, t_naive, t_stras, t_half = 1, 0, 1, 1.0, 1
    strassen_crossover = None

    for k in range(0, 11):
        n = 1 << k
        if k > 0:
            t_bs = t_bs + 1
            t_ms = 2 * t_ms + n
            t_naive = 8 * t_naive + n * n
            t_stras = 7 * t_stras + 4.5 * (n * n)
            t_half = t_half + n

        # Verify closed forms
        assert t_bs == k + 1
        assert t_ms == n * k
        assert t_naive == 2 * (n**3) - (n**2)
        assert abs(t_stras - (7 * (7**k) - 6 * (4**k))) < 1e-6
        assert t_half == 2 * n - 1

        if k > 0 and strassen_crossover is None and t_stras < t_naive:
            strassen_crossover = n

        rows.append(
            {
                "k": k,
                "n": n,
                "binary_search": t_bs,
                "merge_sort": t_ms,
                "naive_matmul": t_naive,
                "strassen_matmul": int(round(t_stras)),
                "strassen_over_naive": round(t_stras / t_naive, 4),
                "halving_linear": t_half,
            }
        )

    # Akra-Bazzi BFPRT recurrence via memoization
    memo: dict[int, int] = {}

    def bfprt(n: int) -> int:
        if n <= 10:
            return n
        if n not in memo:
            memo[n] = bfprt(n // 5) + bfprt((7 * n) // 10) + n
        return memo[n]

    bfprt_rows = []
    for n in (100, 1000, 10000, 100000, 1_000_000):
        val = bfprt(n)
        bfprt_rows.append({"n": n, "T_n": val, "ratio_T_over_n": round(val / n, 4)})

    return {
        "log2_7": round(math.log2(7), 6),
        "strassen_crossover_n": strassen_crossover,
        "powers_of_2": rows,
        "bfprt_akra_bazzi": bfprt_rows,
    }


# ---------------------------------------------------------------------------
# 3. Amortized Analysis: Binary Counter, Dynamic Array & Shrink Thrashing
# ---------------------------------------------------------------------------


def verify_amortized_potential() -> dict[str, object]:
    """Verify binary counter, dynamic array growth factors, potential bounds & thrashing."""
    # 3A. Binary counter from 0 to 1024
    n_inc = 1024
    val = 0
    total_flips = 0
    max_single_flip = 0
    for step in range(1, n_inc + 1):
        prev_phi = bin(val).count("1")
        nxt = val + 1
        flips = bin(val ^ nxt).count("1")
        new_phi = bin(nxt).count("1")
        amortized = flips + new_phi - prev_phi
        assert amortized == 2, f"Binary counter amortized != 2 at step {step}: {amortized}"
        total_flips += flips
        if flips > max_single_flip:
            max_single_flip = flips
        val = nxt
    expected_flips = 2 * n_inc - bin(n_inc).count("1")
    assert total_flips == expected_flips

    # 3B. Dynamic array growth factors for N = 100,000 appends
    n_appends = 100_000
    growth_results = []
    phi_golden = (1.0 + math.sqrt(5.0)) / 2.0
    for g in (1.125, 1.25, 1.5, 2.0):
        cap = 0
        size = 0
        resizes = 0
        total_copies = 0
        peak_waste = 0.0
        for _ in range(n_appends):
            if size == cap:
                new_cap = 1 if cap == 0 else max(cap + 1, int(math.ceil(cap * g)))
                total_copies += size
                cap = new_cap
                resizes += 1
            size += 1
            waste = (cap - size) / cap
            if waste > peak_waste:
                peak_waste = waste
        avg_cp = total_copies / n_appends
        th_low = 1.0 / (g - 1.0)
        th_high = g / (g - 1.0)
        th_hat = (2.0 * g - 1.0) / (g - 1.0)
        assert avg_cp <= th_high + 0.05, f"avg copies exceeded bound for g={g}: {avg_cp} > {th_high}"
        growth_results.append(
            {
                "g": g,
                "resizes": resizes,
                "final_cap": cap,
                "total_copies": total_copies,
                "avg_copies_per_append": round(avg_cp, 4),
                "theory_copies_low": round(th_low, 4),
                "theory_copies_high": round(th_high, 4),
                "avg_total_work": round(1.0 + avg_cp, 4),
                "theory_amortized_hat": round(th_hat, 4),
                "peak_waste_pct": round(peak_waste * 100.0, 2),
                "theory_waste_pct": round(((g - 1.0) / g) * 100.0, 2),
                "allows_memory_reuse": g < phi_golden,
            }
        )

    # 3C. Step-by-step potential trace for g = 2.0 (n = 1..64)
    cap = 0
    size = 0
    prev_phi = 0
    trace_32 = []
    max_amortized_push = 0
    for i in range(1, 1025):
        if size == cap:
            new_cap = 1 if cap == 0 else 2 * cap
            c_i = size + 1
            cap = new_cap
        else:
            c_i = 1
        size += 1
        phi_i = 2 * size - cap
        assert phi_i >= 0
        c_hat = c_i + phi_i - prev_phi
        assert c_hat <= 3, f"amortized push exceeded 3 at i={i}: {c_hat}"
        if c_hat > max_amortized_push:
            max_amortized_push = c_hat
        if i <= 32:
            trace_32.append(
                {
                    "i": i,
                    "cap": cap,
                    "c_i": c_i,
                    "phi_i": phi_i,
                    "c_hat": c_hat,
                }
            )
        prev_phi = phi_i

    # 3D. Grow-and-shrink thrashing: 1/2 shrink vs 1/4 shrink at boundary n = cap = 256
    def run_alternating(shrink_ratio: float, start_cap: int = 256, ops: int = 200) -> dict[str, object]:
        size = start_cap
        cap = start_cap
        total_work = 0
        resizes = 0
        for step in range(ops):
            if step % 2 == 0:  # push
                if size == cap:
                    total_work += size + 1
                    cap *= 2
                    resizes += 1
                else:
                    total_work += 1
                size += 1
            else:  # pop
                size -= 1
                if cap > 1 and size <= int(cap * shrink_ratio):
                    total_work += size + 1
                    cap //= 2
                    resizes += 1
                else:
                    total_work += 1
        return {
            "shrink_ratio": shrink_ratio,
            "ops": ops,
            "resizes": resizes,
            "total_work": total_work,
            "avg_work_per_op": round(total_work / ops, 2),
        }

    thrash_half = run_alternating(0.5)
    stable_quarter = run_alternating(0.25)

    # Verify two-sided potential for 1/4 shrink across full fill (0->512) and drain (512->0)
    def phi_two_sided(sz: int, cp: int) -> float:
        if cp == 0:
            return 0.0
        if sz >= cp / 2.0:
            return 2.0 * sz - cp
        return cp / 2.0 - sz

    sz, cp = 0, 0
    prev_p = 0.0
    max_hat_push_2s = 0.0
    max_hat_pop_2s = 0.0
    # 512 pushes followed by 512 pops
    for _ in range(512):
        if sz == cp:
            new_cp = 1 if cp == 0 else 2 * cp
            cost = sz + 1
            cp = new_cp
        else:
            cost = 1
        sz += 1
        cur_p = phi_two_sided(sz, cp)
        assert cur_p >= 0.0
        hat = cost + cur_p - prev_p
        if hat > max_hat_push_2s:
            max_hat_push_2s = hat
        prev_p = cur_p

    for _ in range(512):
        sz -= 1
        if sz == 0:
            cost = 1
            cp = 0
        elif sz <= cp // 4 and cp >= 4:
            cost = sz + 1
            cp //= 2
        else:
            cost = 1
        cur_p = phi_two_sided(sz, cp)
        assert cur_p >= 0.0
        hat = cost + cur_p - prev_p
        if hat > max_hat_pop_2s:
            max_hat_pop_2s = hat
        prev_p = cur_p

    assert max_hat_push_2s <= 3.0 + 1e-9
    assert max_hat_pop_2s <= 2.0 + 1e-9

    return {
        "binary_counter": {
            "n_increments": n_inc,
            "total_flips": total_flips,
            "avg_flips": round(total_flips / n_inc, 4),
            "max_single_flip": max_single_flip,
            "amortized_every_step": 2,
        },
        "golden_ratio": round(phi_golden, 6),
        "growth_factors": growth_results,
        "potential_trace_first_32": trace_32,
        "max_amortized_push_1024": max_amortized_push,
        "thrash_half": thrash_half,
        "stable_quarter": stable_quarter,
        "two_sided_max_hat_push": round(max_hat_push_2s, 4),
        "two_sided_max_hat_pop": round(max_hat_pop_2s, 4),
    }


# ---------------------------------------------------------------------------
# 4. Randomized Skip List Verification (Pugh 1990 / Redis t_zset.c)
# ---------------------------------------------------------------------------


def verify_skip_list() -> dict[str, object]:
    """Simulate Skip Lists for p in {0.25, 0.5} and scan Pugh's search coefficient.

    Theoretical formulas (Pugh 1990):
      - Expected pointers per node: 1 / (1 - p)
      - Expected search path comparisons: ~ (1 / p) * log_{1/p}(n) = (1 / (p * ln(1/p))) * ln(n)
      - Optimal p minimizing 1 / (p * ln(1/p)) is p* = 1/e ~= 0.3679.
    """
    max_level = 32

    def simulate(p: float, n: int, queries: int, seed: int) -> dict[str, object]:
        rng = random.Random(seed)
        # Build sorted keys 0..n-1 directly in O(n) with geometric levels
        levels = []
        total_ptrs = 0
        highest = 1
        for _ in range(n):
            lv = 1
            while lv < max_level and rng.random() < p:
                lv += 1
            levels.append(lv)
            total_ptrs += lv
            if lv > highest:
                highest = lv

        # Forward pointers: head index is -1, node indices 0..n-1, sentinel is n
        head = [n] * highest
        nxt = [[n] * levels[i] for i in range(n)]
        last_at_level = [-1] * highest
        for i in range(n):
            for lv in range(levels[i]):
                prev = last_at_level[lv]
                if prev == -1:
                    head[lv] = i
                else:
                    nxt[prev][lv] = i
                last_at_level[lv] = i

        # Run random point searches and count key comparisons
        total_comps = 0
        for _ in range(queries):
            target = rng.randrange(n)
            curr = -1
            comps = 0
            for lv in range(highest - 1, -1, -1):
                while True:
                    cand = head[lv] if curr == -1 else nxt[curr][lv]
                    if cand == n:
                        break
                    comps += 1
                    if cand < target:
                        curr = cand
                    else:
                        break
            total_comps += comps

        avg_ptrs = total_ptrs / n
        theory_ptrs = 1.0 / (1.0 - p)
        avg_comps = total_comps / queries
        theory_comps = (1.0 / p) * math.log(n, 1.0 / p)
        return {
            "p": p,
            "n": n,
            "max_level_observed": highest,
            "log_invp_n": round(math.log(n, 1.0 / p), 2),
            "avg_ptrs": round(avg_ptrs, 4),
            "theory_ptrs": round(theory_ptrs, 4),
            "avg_comps": round(avg_comps, 2),
            "theory_comps": round(theory_comps, 2),
        }

    sim_rows = []
    for n in (1000, 10000, 50000):
        for p in (0.25, 0.5):
            sim_rows.append(simulate(p, n, 2000, seed=20261223 + n + int(p * 100)))

    p_scan = []
    for p in (0.10, 0.15, 0.20, 0.25, 0.30, round(1.0 / math.e, 4), 0.40, 0.50, 0.60, 0.70):
        coeff = 1.0 / (p * math.log(1.0 / p))
        ptrs = 1.0 / (1.0 - p)
        p_scan.append(
            {
                "p": p,
                "search_coeff": round(coeff, 4),
                "avg_ptrs": round(ptrs, 4),
            }
        )

    coeff_opt = math.e  # at p = 1/e, 1 / ((1/e) * 1) = e ~= 2.7183
    coeff_quarter = 1.0 / (0.25 * math.log(4.0))
    coeff_half = 1.0 / (0.5 * math.log(2.0))
    return {
        "optimal_p": round(1.0 / math.e, 4),
        "coeff_at_opt": round(coeff_opt, 4),
        "coeff_at_025": round(coeff_quarter, 4),
        "coeff_at_050": round(coeff_half, 4),
        "ratio_025_vs_opt_pct": round((coeff_quarter / coeff_opt - 1.0) * 100.0, 2),
        "simulations": sim_rows,
        "p_scan": p_scan,
    }


# ---------------------------------------------------------------------------
# 5. External-Memory Block I/O Model (Aggarwal-Vitter 1988)
# ---------------------------------------------------------------------------


def verify_external_memory_io() -> dict[str, object]:
    """Compare 2-way vs (M/B)-way external merge sort I/O counts.

    Dataset: 64 GiB, RAM buffer M = 1 GiB, block size B = 64 KiB.
    Number of blocks N/B = 1,048,576; runs after initial sort = N/M = 64;
    max fan-in = M/B - 1 = 16,383.
    """
    data_bytes = 64 * (1024**3)
    mem_bytes = 1 * (1024**3)
    block_bytes = 64 * 1024

    n_blocks = data_bytes // block_bytes
    m_blocks = mem_bytes // block_bytes
    initial_runs = data_bytes // mem_bytes
    fan_in = m_blocks - 1

    # Each pass reads and writes all n_blocks = 2 * n_blocks I/Os
    passes_multiway = 1 + math.ceil(math.log(initial_runs, fan_in))
    io_multiway = 2 * passes_multiway * n_blocks

    passes_2way_from_runs = 1 + math.ceil(math.log2(initial_runs))
    io_2way_from_runs = 2 * passes_2way_from_runs * n_blocks

    passes_2way_from_blocks = math.ceil(math.log2(n_blocks))
    io_2way_from_blocks = 2 * passes_2way_from_blocks * n_blocks

    return {
        "n_blocks": n_blocks,
        "m_blocks": m_blocks,
        "initial_runs": initial_runs,
        "fan_in": fan_in,
        "passes_multiway": passes_multiway,
        "io_multiway": io_multiway,
        "passes_2way_from_runs": passes_2way_from_runs,
        "io_2way_from_runs": io_2way_from_runs,
        "passes_2way_from_blocks": passes_2way_from_blocks,
        "io_2way_from_blocks": io_2way_from_blocks,
        "speedup_vs_2way_runs": round(io_2way_from_runs / io_multiway, 2),
        "speedup_vs_2way_blocks": round(io_2way_from_blocks / io_multiway, 2),
    }


# ---------------------------------------------------------------------------
# 6. B+Tree vs Leveled / Size-Tiered LSM-Tree & RUM Conjecture Frontier
# ---------------------------------------------------------------------------


def verify_btree_vs_lsm_rum() -> dict[str, object]:
    """Analytical I/O & amplification comparison for B+Tree vs LSM-Tree.

    Shared parameters:
      - Key-value entry size E = 128 B (16 B key + 112 B value)
      - B+Tree internal index entry K_p = 16 B (8 B separator key + 8 B page ptr)
      - B+Tree random-insert average fill factor = ln(2) ~= 0.6931 (Yao 1978)
      - LSM-Tree MemTable / L0 buffer M_0 = 64 MiB
      - Bloom filter budget b = 10 bits/key -> false positive rate p = exp(-b*(ln 2)^2)
    """
    entry_bytes = 128
    idx_entry_bytes = 16
    fill_yao = math.log(2.0)  # ~0.693147
    m0_bytes = 64 * 1024 * 1024  # 64 MiB
    b_bits = 10.0
    bf_fpr = math.exp(-b_bits * (math.log(2.0) ** 2))  # ~0.00819

    scale_rows = []
    for n_keys in (10_000_000, 100_000_000, 1_000_000_000):
        raw_bytes = n_keys * entry_bytes
        raw_gib = raw_bytes / (1024**3)

        # B+Tree 4 KiB and 16 KiB pages
        btree_info = {}
        for page_kib in (4, 16):
            page_bytes = page_kib * 1024
            fanout_max = page_bytes // idx_entry_bytes
            fanout_eff = int(fanout_max * fill_yao)
            leaf_cap_eff = int((page_bytes // entry_bytes) * fill_yao)
            n_leaves = math.ceil(n_keys / leaf_cap_eff)
            # Height h: 1 leaf level + ceil(log_{fanout_eff}(n_leaves)) internal levels
            h = 1 + math.ceil(math.log(n_leaves, fanout_eff))
            wa_single_random = page_bytes / entry_bytes
            sa_yao = 1.0 / fill_yao
            btree_info[f"{page_kib}KiB"] = {
                "fanout_max": fanout_max,
                "fanout_eff": fanout_eff,
                "leaf_cap_eff": leaf_cap_eff,
                "n_leaves": n_leaves,
                "height": h,
                "wa_random_page": wa_single_random,
                "sa_yao": round(sa_yao, 4),
            }

        # LSM-Tree with T = 10
        T = 10
        levels = math.ceil(math.log(raw_bytes / m0_bytes, T))
        wa_leveled_worst = T * levels
        wa_leveled_avg = 0.5 * (T + 1) * levels
        sa_leveled = T / (T - 1)
        ra_leveled_no_bf = levels
        ra_leveled_bf = 1.0 + levels * bf_fpr
        # Monkey uneven Bloom allocation (Dayan et al. SIGMOD 2017 Eq. 7 / Eq. 21):
        # zero-result worst-case extra I/Os ~= (T^(T/(T-1)) / (T - 1)) * exp(-b * (ln 2)^2)
        monkey_extra_io = ((T ** (T / (T - 1))) / (T - 1)) * bf_fpr

        wa_tiered = levels
        sa_tiered_peak = float(T)
        ra_tiered_no_bf = (T - 1) * levels
        ra_tiered_bf = 1.0 + (T - 1) * levels * bf_fpr

        scale_rows.append(
            {
                "n_keys": n_keys,
                "raw_gib": round(raw_gib, 2),
                "btree": btree_info,
                "lsm_T10": {
                    "levels": levels,
                    "wa_leveled_worst": wa_leveled_worst,
                    "wa_leveled_avg": round(wa_leveled_avg, 1),
                    "sa_leveled": round(sa_leveled, 4),
                    "ra_leveled_no_bf": ra_leveled_no_bf,
                    "ra_leveled_bf": round(ra_leveled_bf, 4),
                    "monkey_extra_io": round(monkey_extra_io, 4),
                    "wa_tiered": wa_tiered,
                    "sa_tiered_peak": sa_tiered_peak,
                    "ra_tiered_no_bf": ra_tiered_no_bf,
                    "ra_tiered_bf": round(ra_tiered_bf, 4),
                },
            }
        )

    # RUM Pareto frontier scan over T for N = 10^8 keys (raw = 12.8 GB = 11.92 GiB)
    n_ref = 100_000_000
    raw_ref = n_ref * entry_bytes
    rum_scan = []
    for T in (2, 4, 6, 8, 10, 16, 32):
        L = math.ceil(math.log(raw_ref / m0_bytes, T))
        wa_lev = T * L
        sa_lev = T / (T - 1)
        ra_lev_nobf = L
        ra_lev_bf = 1.0 + L * bf_fpr
        wa_tier = L
        sa_tier = float(T)
        ra_tier_nobf = (T - 1) * L
        ra_tier_bf = 1.0 + (T - 1) * L * bf_fpr
        rum_scan.append(
            {
                "T": T,
                "L": L,
                "wa_leveled": wa_lev,
                "sa_leveled": round(sa_lev, 3),
                "ra_leveled_nobf": ra_lev_nobf,
                "ra_leveled_bf": round(ra_lev_bf, 4),
                "wa_tiered": wa_tier,
                "sa_tiered": sa_tier,
                "ra_tiered_nobf": ra_tier_nobf,
                "ra_tiered_bf": round(ra_tier_bf, 4),
            }
        )

    return {
        "bf_bits_per_key": b_bits,
        "bf_fpr": round(bf_fpr, 5),
        "yao_fill_factor": round(fill_yao, 4),
        "scale_comparison": scale_rows,
        "rum_scan_N1e8": rum_scan,
    }


if __name__ == "__main__":
    print("=== 1. Asymptotic Crossover ===")
    r1 = verify_asymptotic_crossover()
    print(
        f"Insertion vs Merge crossover: n = {r1['ins_vs_merge_crossover_n']} "
        f"(ins={r1['ins_time_at_cross_ns']} ns, mrg={r1['mrg_time_at_cross_ns']} ns)"
    )
    print(
        f"Seq scan vs Pointer BST crossover: n = {r1['seq_vs_ptr_crossover_n']} "
        f"(seq={r1['seq_time_at_cross_ns']} ns, ptr={r1['ptr_time_at_cross_ns']} ns)"
    )
    for row in r1["growth_table"]:
        print(f"  n={row['n']:>10d} | log2={row['log2_n']:>5.2f} | sqrt={row['sqrt_n']:>8.2f} | nlog2n={row['n_log2_n']:>15.1f}")

    print("\n=== 2. Master Theorem & Akra-Bazzi ===")
    r2 = verify_master_theorem_recurrences()
    print(f"log2(7) = {r2['log2_7']}, Strassen < Naive crossover n = {r2['strassen_crossover_n']}")
    for row in r2["powers_of_2"]:
        if row["k"] in (1, 3, 5, 7, 8, 9, 10):
            print(
                f"  n={row['n']:>4d} | BS={row['binary_search']:>2d} | MS={row['merge_sort']:>5d} "
                f"| Naive={row['naive_matmul']:>10d} | Strassen={row['strassen_matmul']:>10d} "
                f"({row['strassen_over_naive']:.4f}x) | Half={row['halving_linear']:>4d}"
            )
    for row in r2["bfprt_akra_bazzi"]:
        print(f"  BFPRT n={row['n']:>7d} | T(n)={row['T_n']:>8d} | T(n)/n={row['ratio_T_over_n']:.4f}")

    print("\n=== 3. Amortized Analysis & Potential Method ===")
    r3 = verify_amortized_potential()
    print(f"Binary counter 0..1024: {r3['binary_counter']}")
    print(f"Golden ratio phi = {r3['golden_ratio']}")
    for g in r3["growth_factors"]:
        print(
            f"  g={g['g']:<5} | resizes={g['resizes']:>2d} | copies={g['total_copies']:>6d} "
            f"| avg_cp={g['avg_copies_per_append']:.4f} (band [{g['theory_copies_low']:.2f}, {g['theory_copies_high']:.2f}], c_hat={g['theory_amortized_hat']:.2f}) "
            f"| waste={g['peak_waste_pct']:>5.2f}% (th={g['theory_waste_pct']:>5.2f}%) | reuse={g['allows_memory_reuse']}"
        )
    print(f"Max amortized push (g=2, 1..1024) = {r3['max_amortized_push_1024']}")
    print(f"Thrash 1/2: {r3['thrash_half']}")
    print(f"Stable 1/4: {r3['stable_quarter']}")
    print(
        f"Two-sided potential max amortized: push={r3['two_sided_max_hat_push']}, "
        f"pop={r3['two_sided_max_hat_pop']}"
    )
    print("First 16 steps of g=2 potential trace:")
    for t in r3["potential_trace_first_32"][:16]:
        print(f"  i={t['i']:>2d} cap={t['cap']:>2d} c_i={t['c_i']:>2d} phi={t['phi_i']:>2d} c_hat={t['c_hat']}")

    print("\n=== 4. Skip List ===")
    r4 = verify_skip_list()
    print(
        f"Optimal p = 1/e = {r4['optimal_p']} (coeff={r4['coeff_at_opt']}), "
        f"p=0.25 coeff={r4['coeff_at_025']} (+{r4['ratio_025_vs_opt_pct']}%), "
        f"p=0.50 coeff={r4['coeff_at_050']}"
    )
    for row in r4["simulations"]:
        print(
            f"  N={row['n']:>5d} p={row['p']:<4} | maxLv={row['max_level_observed']:>2d} "
            f"(log={row['log_invp_n']:>5.2f}) | ptrs={row['avg_ptrs']:.4f} (th={row['theory_ptrs']:.4f}) "
            f"| comps={row['avg_comps']:>5.2f} (th={row['theory_comps']:>5.2f})"
        )

    print("\n=== 5. External Memory I/O (64 GiB, M=1 GiB, B=64 KiB) ===")
    r5 = verify_external_memory_io()
    for k, v in r5.items():
        print(f"  {k}: {v}")

    print("\n=== 6. B+Tree vs LSM-Tree & RUM Frontier ===")
    r6 = verify_btree_vs_lsm_rum()
    print(f"Bloom 10 bits/key FPR = {r6['bf_fpr']}, Yao fill = {r6['yao_fill_factor']}")
    for row in r6["scale_comparison"]:
        b4 = row["btree"]["4KiB"]
        b16 = row["btree"]["16KiB"]
        lsm = row["lsm_T10"]
        print(
            f"  N={row['n_keys']:>10d} ({row['raw_gib']:>6.2f} GiB) | "
            f"B+4K h={b4['height']} F={b4['fanout_eff']} WA={b4['wa_random_page']:.0f} SA={b4['sa_yao']} | "
            f"B+16K h={b16['height']} F={b16['fanout_eff']} WA={b16['wa_random_page']:.0f} | "
            f"LSM(T=10) L={lsm['levels']} LevWA={lsm['wa_leveled_worst']}(avg {lsm['wa_leveled_avg']}) "
            f"SA={lsm['sa_leveled']} RA_bf={lsm['ra_leveled_bf']} MonkeyExtra={lsm['monkey_extra_io']} "
            f"| TierWA={lsm['wa_tiered']} TierRA_nobf={lsm['ra_tiered_no_bf']} TierRA_bf={lsm['ra_tiered_bf']}"
        )
    print("RUM Scan (N=1e8):")
    for row in r6["rum_scan_N1e8"]:
        print(
            f"  T={row['T']:>2d} L={row['L']:>2d} | Lev: WA={row['wa_leveled']:>3d} SA={row['sa_leveled']:.3f} "
            f"RA_nobf={row['ra_leveled_nobf']:>2d} RA_bf={row['ra_leveled_bf']:.4f} | "
            f"Tier: WA={row['wa_tiered']:>2d} SA={row['sa_tiered']:>4.1f} RA_nobf={row['ra_tiered_nobf']:>3d} RA_bf={row['ra_tiered_bf']:.4f}"
        )
