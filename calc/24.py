#!/usr/bin/env python3
"""MATH-24 numerical verification script (Python 3.9+ standard library only).

Covers:
1. DAG Kahn topological sort & Critical Path Method (CPM) slack / bottleneck shift
2. Tarjan strongly connected components (SCC) & condensation DAG on a 12-node call graph
3. Shortest paths: Dijkstra negative-edge counterexample, Bellman-Ford FX arbitrage
   negative-cycle detection, and weighted A* admissibility phase transition on a 15x15 grid
4. Minimum Spanning Tree (Prim vs Kruskal) and Cut / Cycle Property verification
5. Network flow: Edmonds-Karp vs Dinic on an 8-node inter-DC WAN, Max-Flow = Min-Cut
   residual block verification, Ford-Fulkerson pathological capacity blow-up, and
   cut-edge vs non-cut-edge capacity expansion sensitivity curves
6. Bipartite matching via Max-Flow reduction vs augmenting paths, Konig min vertex
   cover verification, Hall violation witness, and capacitated shift scheduling
"""

from __future__ import annotations

import heapq
import math
from collections import deque


# ---------------------------------------------------------------------------
# 1. DAG Topological Sort (Kahn) & Critical Path Method (CPM)
# ---------------------------------------------------------------------------

def solve_cpm(tasks: dict[str, int], edges: list[tuple[str, str]]) -> dict:
    """Compute Kahn topological order, ES/EF/LS/LF, slack, and critical path.

    Formula:
      ES(v) = max_{u -> v} EF(u),   EF(v) = ES(v) + d(v)
      LF(u) = min_{u -> v} LS(v),   LS(u) = LF(u) - d(u)
      slack(v) = LS(v) - ES(v)
    """
    adj: dict[str, list[str]] = {t: [] for t in tasks}
    radj: dict[str, list[str]] = {t: [] for t in tasks}
    indeg: dict[str, int] = {t: 0 for t in tasks}
    outdeg: dict[str, int] = {t: 0 for t in tasks}
    for u, v in edges:
        adj[u].append(v)
        radj[v].append(u)
        indeg[v] += 1
        outdeg[u] += 1

    # Handshaking lemma check for directed graphs
    assert sum(indeg.values()) == sum(outdeg.values()) == len(edges)

    # Kahn topological sort with lexicographic tie-breaking for determinism
    heap = [t for t, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    rem_indeg = dict(indeg)
    topo: list[str] = []
    while heap:
        u = heapq.heappop(heap)
        topo.append(u)
        for v in adj[u]:
            rem_indeg[v] -= 1
            if rem_indeg[v] == 0:
                heapq.heappush(heap, v)

    assert len(topo) == len(tasks), "Graph contains a cycle"

    es: dict[str, int] = {}
    ef: dict[str, int] = {}
    for v in topo:
        es[v] = max((ef[u] for u in radj[v]), default=0)
        ef[v] = es[v] + tasks[v]

    makespan = max(ef.values())

    lf: dict[str, int] = {}
    ls: dict[str, int] = {}
    for u in reversed(topo):
        lf[u] = min((ls[v] for v in adj[u]), default=makespan)
        ls[u] = lf[u] - tasks[u]

    slack = {v: ls[v] - es[v] for v in topo}
    critical = [v for v in topo if slack[v] == 0]
    total_work = sum(tasks.values())

    return {
        "topo": topo,
        "es": es,
        "ef": ef,
        "ls": ls,
        "lf": lf,
        "slack": slack,
        "makespan": makespan,
        "critical": critical,
        "total_work": total_work,
        "max_speedup": total_work / makespan,
        "num_edges": len(edges),
    }


def exp_dag_cpm() -> dict:
    """Run CI/CD 8-task DAG CPM and bottleneck-shift experiments."""
    tasks = {
        "T0:checkout": 2,
        "T1:proto": 3,
        "T2:core": 6,
        "T3:auth": 4,
        "T4:store": 7,
        "T5:api": 4,
        "T6:e2e": 6,
        "T7:deploy": 2,
    }
    edges = [
        ("T0:checkout", "T1:proto"),
        ("T0:checkout", "T2:core"),
        ("T1:proto", "T3:auth"),
        ("T1:proto", "T4:store"),
        ("T2:core", "T4:store"),
        ("T2:core", "T5:api"),
        ("T3:auth", "T5:api"),
        ("T3:auth", "T6:e2e"),
        ("T4:store", "T6:e2e"),
        ("T5:api", "T6:e2e"),
        ("T6:e2e", "T7:deploy"),
    ]
    base = solve_cpm(tasks, edges)

    # Experiment A: speed up non-critical task T3:auth from 4 -> 1 (zero makespan gain)
    t_noncrit = dict(tasks)
    t_noncrit["T3:auth"] = 1
    res_noncrit = solve_cpm(t_noncrit, edges)

    # Experiment B: speed up critical task T4:store from 7 -> 3 (bottleneck shifts to T5:api!)
    t_crit = dict(tasks)
    t_crit["T4:store"] = 3
    res_crit = solve_cpm(t_crit, edges)

    return {"base": base, "noncrit": res_noncrit, "crit_shift": res_crit}


# ---------------------------------------------------------------------------
# 2. Tarjan SCC & Condensation DAG
# ---------------------------------------------------------------------------

def tarjan_scc(nodes: list[str], edges: list[tuple[str, str]]) -> dict:
    """Iterative/recursive Tarjan's single-pass O(V+E) SCC algorithm.

    Invariants:
      - disc[u]: DFS discovery timestamp
      - low[u]: min discovery timestamp reachable from u via tree edges and
                at most one back/cross edge landing on an *on-stack* node
      - When low[u] == disc[u], u is the root of an SCC; pop stack until u.
    """
    adj: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)

    timer = 0
    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[list[str]] = []
    node_to_scc: dict[str, int] = {}

    def dfs(u: str) -> None:
        nonlocal timer
        disc[u] = low[u] = timer
        timer += 1
        stack.append(u)
        on_stack.add(u)
        for v in adj[u]:
            if v not in disc:
                dfs(v)
                low[u] = min(low[u], low[v])
            elif v in on_stack:
                low[u] = min(low[u], disc[v])
        if low[u] == disc[u]:
            comp: list[str] = []
            scc_id = len(sccs)
            while True:
                w = stack.pop()
                on_stack.remove(w)
                node_to_scc[w] = scc_id
                comp.append(w)
                if w == u:
                    break
            sccs.append(comp)

    for u in nodes:
        if u not in disc:
            dfs(u)

    # Build condensation graph
    cond_edges_set: set[tuple[int, int]] = set()
    for u, v in edges:
        cu, cv = node_to_scc[u], node_to_scc[v]
        if cu != cv:
            cond_edges_set.add((cu, cv))
    cond_edges = sorted(cond_edges_set)

    # Verify every condensation edge goes from higher Tarjan SCC ID to lower ID
    # (meaning Tarjan emits SCCs in reverse topological order)
    reverse_topo_ok = all(cu > cv for cu, cv in cond_edges)

    return {
        "disc": disc,
        "low": low,
        "sccs": sccs,
        "cond_edges": cond_edges,
        "reverse_topo_ok": reverse_topo_ok,
    }


def exp_tarjan_scc() -> dict:
    """12-node microservice call graph with two cyclic dependency clusters."""
    nodes = [f"S{i}" for i in range(12)]
    edges = [
        ("S0", "S1"),
        ("S0", "S4"),
        # Cycle 1: S1 -> S2 -> S3 -> S1
        ("S1", "S2"),
        ("S2", "S3"),
        ("S3", "S1"),
        ("S2", "S5"),
        ("S4", "S5"),
        ("S4", "S9"),
        # Cycle 2: S5 <-> S6 -> S7 -> S8 -> S5 and S6 -> S8
        ("S5", "S6"),
        ("S6", "S5"),
        ("S6", "S7"),
        ("S7", "S8"),
        ("S8", "S5"),
        ("S6", "S8"),
        # Downstream acyclic tail
        ("S7", "S10"),
        ("S8", "S11"),
        ("S9", "S10"),
        ("S10", "S11"),
    ]
    return tarjan_scc(nodes, edges)


# ---------------------------------------------------------------------------
# 3. Shortest Paths: Dijkstra Failure, Bellman-Ford Arbitrage, Weighted A*
# ---------------------------------------------------------------------------

def dijkstra_closed_set(
    nodes: list[str], edges: list[tuple[str, str, float]], src: str
) -> dict[str, float]:
    """Standard textbook Dijkstra with closed-set lock on pop (requires w >= 0)."""
    adj: dict[str, list[tuple[str, float]]] = {u: [] for u in nodes}
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = {u: math.inf for u in nodes}
    dist[src] = 0.0
    closed: set[str] = set()
    pq: list[tuple[float, str]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        for v, w in adj[u]:
            if v not in closed and d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (dist[v], v))
    return dist


def bellman_ford(
    nodes: list[str], edges: list[tuple[str, str, float]], src: str
) -> dict:
    """Bellman-Ford relaxation fixed point with |V|-th round negative-cycle detection."""
    dist = {u: math.inf for u in nodes}
    parent: dict[str, str | None] = {u: None for u in nodes}
    dist[src] = 0.0
    rounds_used = 0
    for r in range(1, len(nodes)):
        updated = False
        for u, v, w in edges:
            if dist[u] < math.inf and dist[u] + w < dist[v] - 1e-12:
                dist[v] = dist[u] + w
                parent[v] = u
                updated = True
        if updated:
            rounds_used = r
        else:
            break

    neg_node = None
    for u, v, w in edges:
        if dist[u] < math.inf and dist[u] + w < dist[v] - 1e-12:
            parent[v] = u
            neg_node = v
            break

    cycle: list[str] = []
    if neg_node is not None:
        cur = neg_node
        for _ in range(len(nodes)):
            cur = parent[cur]  # type: ignore[assignment]
        start = cur
        cycle.append(start)
        cur = parent[start]  # type: ignore[assignment]
        while cur != start:
            cycle.append(cur)
            cur = parent[cur]  # type: ignore[assignment]
        cycle.append(start)
        cycle.reverse()

    return {
        "dist": dist,
        "rounds_used": rounds_used,
        "has_negative_cycle": neg_node is not None,
        "cycle": cycle,
    }


def run_weighted_astar_grid(weight: float) -> dict:
    """Run weighted A* (f(n) = g(n) + weight * h(n)) on a deterministic 20x20 weighted grid.

    weight = 0.0 -> Dijkstra (optimal, expands most nodes)
    weight = 1.0 -> Admissible & consistent A* (Manhattan h, optimal, fewer expansions)
    weight > 1.0 -> Inadmissible inflated heuristic (faster, cuts through expensive swamp -> suboptimal)
    """
    n = 20
    start = (2, 2)
    goal = (17, 17)

    # Diagonal high-cost swamp wall separating start=(2,2) and goal=(17,17).
    # Going straight across the swamp takes Manhattan=30 hops but pays heavy terrain cost.
    # Going around the outer cheap bypass (via r=0 or c=0) takes extra hops (cost 1 each)
    # and is strictly cheaper overall.
    obstacles: set[tuple[int, int]] = set()
    # Small dead-end pocket near (1, 14) to create graded suboptimality across weights
    for c in range(10, 16):
        obstacles.add((4, c))

    def step_cost(cell: tuple[int, int]) -> int:
        r, c = cell
        # Outer border ring (r <= 1 or c <= 1 or r >= 18 or c >= 18): cheap highway (cost 1)
        # Inner core band around r+c in [14..24]: graded swamp
        s = r + c
        if 2 <= r <= 17 and 2 <= c <= 17:
            if 17 <= s <= 21:
                return 6  # deep swamp core
            if 14 <= s <= 24:
                return 3  # shallow swamp margin
        return 1

    def h(cell: tuple[int, int]) -> float:
        # Manhattan distance * min_step_cost(1) is strictly admissible and consistent
        return float(abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))

    g_score: dict[tuple[int, int], float] = {start: 0.0}
    closed: set[tuple[int, int]] = set()
    pq: list[tuple[float, float, tuple[int, int]]] = [(weight * h(start), 0.0, start)]
    expanded = 0

    while pq:
        _, neg_g, u = heapq.heappop(pq)
        g = -neg_g
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        if u == goal:
            return {"weight": weight, "cost": int(g), "expanded": expanded}
        r, c = u
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in obstacles:
                ng = g + step_cost((nr, nc))
                if ng < g_score.get((nr, nc), math.inf):
                    g_score[(nr, nc)] = ng
                    f = ng + weight * h((nr, nc))
                    heapq.heappush(pq, (f, -ng, (nr, nc)))

    raise RuntimeError("Goal unreachable")


def exp_shortest_paths() -> dict:
    """Verify Dijkstra negative-edge failure, FX arbitrage negative cycle, and A* sweep."""
    # Sub-exp A: Dijkstra negative-edge counterexample (edges ordered reverse-topologically)
    nodes_a = ["s", "a", "b", "t"]
    edges_a = [
        ("a", "t", 2.0),
        ("b", "a", -3.0),
        ("s", "a", 4.0),
        ("s", "b", 5.0),
    ]
    dijk_a = dijkstra_closed_set(nodes_a, edges_a, "s")
    bf_a = bellman_ford(nodes_a, edges_a, "s")

    # Sub-exp B: FX arbitrage negative cycle via w = -ln(rate)
    # Rates: USD->EUR=0.92, EUR->GBP=0.86, GBP->USD=1.275 -> product = 1.00878 > 1
    fx_rates = [
        ("USD", "EUR", 0.9200),
        ("EUR", "USD", 1.0800),
        ("EUR", "GBP", 0.8600),
        ("GBP", "EUR", 1.1580),
        ("GBP", "USD", 1.2750),
        ("USD", "GBP", 0.7800),
        ("USD", "JPY", 150.00),
        ("JPY", "EUR", 0.0061),
    ]
    fx_nodes = ["USD", "EUR", "GBP", "JPY"]
    fx_edges = [(u, v, -math.log(rate)) for u, v, rate in fx_rates]
    bf_fx = bellman_ford(fx_nodes, fx_edges, "USD")

    rate_map = {(u, v): rate for u, v, rate in fx_rates}
    cyc = bf_fx["cycle"]
    cyc_prod = 1.0
    cyc_weight = 0.0
    for i in range(len(cyc) - 1):
        r = rate_map[(cyc[i], cyc[i + 1])]
        cyc_prod *= r
        cyc_weight += -math.log(r)

    # Sub-exp C: Weighted A* sweep across w in [0.0 .. 4.0]
    weights = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
    astar_sweep = [run_weighted_astar_grid(w) for w in weights]

    return {
        "dijk_neg": dijk_a,
        "bf_neg": bf_a,
        "fx_bf": bf_fx,
        "fx_product": cyc_prod,
        "fx_profit_pct": (cyc_prod - 1.0) * 100.0,
        "fx_cycle_weight": cyc_weight,
        "astar_sweep": astar_sweep,
    }


# ---------------------------------------------------------------------------
# 4. Minimum Spanning Tree (Kruskal vs Prim) & Cut Property
# ---------------------------------------------------------------------------

def exp_mst() -> dict:
    """7-DC backbone MST comparing Kruskal (Union-Find) and Prim (binary heap)."""
    nodes = ["DC0", "DC1", "DC2", "DC3", "DC4", "DC5", "DC6"]
    edges = [
        ("DC0", "DC1", 7),
        ("DC0", "DC3", 5),
        ("DC1", "DC2", 8),
        ("DC1", "DC3", 9),
        ("DC1", "DC4", 7),
        ("DC2", "DC4", 5),
        ("DC3", "DC4", 15),
        ("DC3", "DC5", 6),
        ("DC4", "DC5", 8),
        ("DC4", "DC6", 9),
        ("DC5", "DC6", 11),
        ("DC2", "DC6", 14),
    ]

    # Kruskal with path compression + union by rank
    parent = {u: u for u in nodes}
    rank = {u: 0 for u in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        return True

    kruskal_edges: list[tuple[str, str, int]] = []
    for u, v, w in sorted(edges, key=lambda e: (e[2], e[0], e[1])):
        if union(u, v):
            kruskal_edges.append((u, v, w))

    # Prim starting from DC0
    adj: dict[str, list[tuple[str, int]]] = {u: [] for u in nodes}
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    in_tree = {"DC0"}
    pq: list[tuple[int, str, str]] = [(w, "DC0", v) for v, w in adj["DC0"]]
    heapq.heapify(pq)
    prim_edges: list[tuple[str, str, int]] = []
    while pq and len(in_tree) < len(nodes):
        w, u, v = heapq.heappop(pq)
        if v in in_tree:
            continue
        in_tree.add(v)
        prim_edges.append((min(u, v), max(u, v), w))
        for nxt, nw in adj[v]:
            if nxt not in in_tree:
                heapq.heappush(pq, (nw, v, nxt))

    k_cost = sum(w for _, _, w in kruskal_edges)
    p_cost = sum(w for _, _, w in prim_edges)
    assert k_cost == p_cost
    assert len(kruskal_edges) == len(prim_edges) == len(nodes) - 1

    # Verify Cut Property on every MST edge: removing edge e splits tree into (S, V\S),
    # and e must have weight <= every other edge crossing (S, V\S).
    cut_ok = True
    for idx, (eu, ev, ew) in enumerate(kruskal_edges):
        rem = kruskal_edges[:idx] + kruskal_edges[idx + 1 :]
        tadj: dict[str, list[str]] = {u: [] for u in nodes}
        for u, v, _ in rem:
            tadj[u].append(v)
            tadj[v].append(u)
        comp_s: set[str] = {eu}
        q = deque([eu])
        while q:
            cur = q.popleft()
            for nxt in tadj[cur]:
                if nxt not in comp_s:
                    comp_s.add(nxt)
                    q.append(nxt)
        cross_weights = [
            w for u, v, w in edges if (u in comp_s) != (v in comp_s)
        ]
        if ew != min(cross_weights):
            cut_ok = False

    return {
        "kruskal_edges": kruskal_edges,
        "prim_edges": prim_edges,
        "total_cost": k_cost,
        "total_all_edges_cost": sum(w for _, _, w in edges),
        "cut_property_verified": cut_ok,
    }


# ---------------------------------------------------------------------------
# 5. Network Flow: Edmonds-Karp, Dinic, Max-Flow = Min-Cut & Sensitivity
# ---------------------------------------------------------------------------

def edmonds_karp(
    nodes: list[str],
    cap_edges: list[tuple[str, str, int]],
    src: str,
    sink: str,
) -> dict:
    """Edmonds-Karp O(V E^2) shortest-augmenting-path max-flow solver."""
    cap: dict[str, dict[str, int]] = {u: {} for u in nodes}
    flow: dict[str, dict[str, int]] = {u: {} for u in nodes}
    for u, v, c in cap_edges:
        cap[u][v] = cap[u].get(v, 0) + c
        cap[v].setdefault(u, 0)
        flow[u].setdefault(v, 0)
        flow[v].setdefault(u, 0)

    total_flow = 0
    steps: list[dict] = []

    while True:
        parent: dict[str, str | None] = {src: None}
        q = deque([src])
        while q and sink not in parent:
            u = q.popleft()
            for v in sorted(cap[u]):
                res = cap[u][v] - flow[u][v]
                if res > 0 and v not in parent:
                    parent[v] = u
                    q.append(v)
        if sink not in parent:
            break
        # Find bottleneck along shortest augmenting path
        path = []
        bottleneck = 10**18
        cur = sink
        while cur != src:
            prev = parent[cur]
            assert prev is not None
            bottleneck = min(bottleneck, cap[prev][cur] - flow[prev][cur])
            path.append(cur)
            cur = prev
        path.append(src)
        path.reverse()

        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            flow[u][v] += bottleneck
            flow[v][u] -= bottleneck
        total_flow += bottleneck
        steps.append(
            {
                "path": path,
                "hops": len(path) - 1,
                "bottleneck": bottleneck,
                "cum_flow": total_flow,
            }
        )

    # Extract Min-Cut (S*, T*) via BFS on final residual graph
    s_set: set[str] = {src}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in cap[u]:
            if cap[u][v] - flow[u][v] > 0 and v not in s_set:
                s_set.add(v)
                q.append(v)
    t_set = set(nodes) - s_set

    cut_edges = [
        (u, v, c, flow[u][v])
        for u, v, c in cap_edges
        if u in s_set and v in t_set
    ]
    back_edges = [
        (u, v, c, flow[u][v])
        for u, v, c in cap_edges
        if u in t_set and v in s_set
    ]
    min_cut_cap = sum(c for _, _, c, _ in cut_edges)
    assert total_flow == min_cut_cap
    assert all(f == c for _, _, c, f in cut_edges)
    assert all(f == 0 for _, _, _, f in back_edges)

    return {
        "max_flow": total_flow,
        "steps": steps,
        "s_set": sorted(s_set),
        "t_set": sorted(t_set),
        "cut_edges": cut_edges,
        "back_edges": back_edges,
        "min_cut_cap": min_cut_cap,
        "cap": cap,
        "flow": flow,
    }


def dinic(
    nodes: list[str],
    cap_edges: list[tuple[str, str, int]],
    src: str,
    sink: str,
) -> dict:
    """Dinic's O(V^2 E) level-graph blocking-flow solver."""
    idx_map = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    # Adjacency list of [to, cap, rev_idx]
    graph: list[list[list[int]]] = [[] for _ in range(n)]

    def add_edge(u: int, v: int, c: int) -> None:
        graph[u].append([v, c, len(graph[v])])
        graph[v].append([u, 0, len(graph[u]) - 1])

    for u, v, c in cap_edges:
        add_edge(idx_map[u], idx_map[v], c)

    s_idx, t_idx = idx_map[src], idx_map[sink]
    total_flow = 0
    phases = 0
    pushes = 0

    while True:
        level = [-1] * n
        level[s_idx] = 0
        q = deque([s_idx])
        while q:
            u = q.popleft()
            for v, c, _ in graph[u]:
                if c > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    q.append(v)
        if level[t_idx] < 0:
            break
        phases += 1
        it = [0] * n

        def dfs(u: int, pushed: int) -> int:
            nonlocal pushes
            if u == t_idx or pushed == 0:
                return pushed
            while it[u] < len(graph[u]):
                e = graph[u][it[u]]
                v, c, rev = e
                if c > 0 and level[v] == level[u] + 1:
                    tr = dfs(v, min(pushed, c))
                    if tr > 0:
                        e[1] -= tr
                        graph[v][rev][1] += tr
                        pushes += 1
                        return tr
                it[u] += 1
            return 0

        while True:
            pushed = dfs(s_idx, 10**18)
            if pushed == 0:
                break
            total_flow += pushed

    return {
        "max_flow": total_flow,
        "phases": phases,
        "pushes": pushes,
        "graph": graph,
        "idx_map": idx_map,
    }


def exp_maxflow_mincut() -> dict:
    """8-node inter-DC WAN max-flow/min-cut, pathological FF check, and expansion sweep."""
    nodes = [
        "S:US-W",
        "A:US-C",
        "B:US-E",
        "C:CA-E",
        "D:UK-W",
        "E:NL-W",
        "F:DE-C",
        "T:EU-C",
    ]
    edges = [
        ("S:US-W", "A:US-C", 34),
        ("S:US-W", "B:US-E", 30),
        ("A:US-C", "B:US-E", 10),
        ("A:US-C", "C:CA-E", 20),
        ("A:US-C", "D:UK-W", 12),   # transatlantic cut edge 1
        ("B:US-E", "D:UK-W", 14),   # transatlantic cut edge 2
        ("B:US-E", "E:NL-W", 11),   # transatlantic cut edge 3
        ("C:CA-E", "D:UK-W", 9),    # transatlantic cut edge 4
        ("D:UK-W", "E:NL-W", 10),
        ("D:UK-W", "F:DE-C", 32),
        ("E:NL-W", "F:DE-C", 8),
        ("E:NL-W", "T:EU-C", 28),
        ("F:DE-C", "T:EU-C", 34),
    ]

    ek = edmonds_karp(nodes, edges, "S:US-W", "T:EU-C")
    dn = dinic(nodes, edges, "S:US-W", "T:EU-C")
    assert ek["max_flow"] == dn["max_flow"]

    # Pathological 4-node Ford-Fulkerson bad-DFS example with capacity U = 10^6:
    # S->u(U), S->v(U), u->v(1), u->T(U), v->T(U)
    # Alternating u->v and v->u takes 2*U = 2,000,000 augmentations; EK takes 2!
    u_cap = 1_000_000
    bad_nodes = ["S", "u", "v", "T"]
    bad_edges = [
        ("S", "u", u_cap),
        ("S", "v", u_cap),
        ("u", "v", 1),
        ("u", "T", u_cap),
        ("v", "T", u_cap),
    ]
    bad_ek = edmonds_karp(bad_nodes, bad_edges, "S", "T")
    bad_dn = dinic(bad_nodes, bad_edges, "S", "T")

    # Expansion sensitivity sweep delta in [0, 3, 6, 9, 12, 15, 18, 21, 24]
    deltas = [0, 3, 6, 9, 12, 15, 18, 21, 24]
    curve_noncut = []      # expand non-cut edge F:DE-C -> T:EU-C by delta
    curve_single_cut = []  # expand single cut edge B:US-E -> D:UK-W by delta
    curve_joint_cut = []   # expand cut edges A:US-C -> D:UK-W and B:US-E -> E:NL-W each by delta/2 (total +delta)

    for d in deltas:
        e1 = [
            (u, v, c + d if (u, v) == ("F:DE-C", "T:EU-C") else c)
            for u, v, c in edges
        ]
        curve_noncut.append((d, dinic(nodes, e1, "S:US-W", "T:EU-C")["max_flow"]))

        e2 = [
            (u, v, c + d if (u, v) == ("B:US-E", "D:UK-W") else c)
            for u, v, c in edges
        ]
        curve_single_cut.append((d, dinic(nodes, e2, "S:US-W", "T:EU-C")["max_flow"]))

        half_a = d // 2
        half_b = d - half_a
        e3 = [
            (
                u,
                v,
                c + half_a if (u, v) == ("A:US-C", "D:UK-W")
                else (c + half_b if (u, v) == ("B:US-E", "E:NL-W") else c),
            )
            for u, v, c in edges
        ]
        curve_joint_cut.append((d, dinic(nodes, e3, "S:US-W", "T:EU-C")["max_flow"]))

    return {
        "nodes": nodes,
        "edges": edges,
        "ek": ek,
        "dinic": dn,
        "bad_ff_worst_steps": 2 * u_cap,
        "bad_ek_steps": len(bad_ek["steps"]),
        "bad_dn_phases": bad_dn["phases"],
        "curve_noncut": curve_noncut,
        "curve_single_cut": curve_single_cut,
        "curve_joint_cut": curve_joint_cut,
    }


# ---------------------------------------------------------------------------
# 6. Bipartite Matching, Konig Min Vertex Cover & Hall Witness
# ---------------------------------------------------------------------------

def exp_bipartite_matching() -> dict:
    """6-engineer x 6-service on-call matching via Max-Flow reduction & Konig verification."""
    left = ["E0", "E1", "E2", "E3", "E4", "E5"]
    right = ["P0", "P1", "P2", "P3", "P4", "P5"]
    # Qualification edges: {E0, E1, E2} can ONLY cover {P0, P1} -> Hall violation!
    # |A| = 3 > |N(A)| = 2, so max matching <= 6 - (3 - 2) = 5.
    bip_edges = [
        ("E0", "P0"),
        ("E0", "P1"),
        ("E1", "P0"),
        ("E1", "P1"),
        ("E2", "P1"),
        ("E3", "P1"),
        ("E3", "P2"),
        ("E3", "P3"),
        ("E4", "P2"),
        ("E4", "P4"),
        ("E5", "P3"),
        ("E5", "P5"),
    ]

    # Method 1: Max-Flow reduction with super-source S and super-sink T
    flow_nodes = ["S"] + left + right + ["T"]
    flow_edges: list[tuple[str, str, int]] = []
    for u in left:
        flow_edges.append(("S", u, 1))
    for u, v in bip_edges:
        flow_edges.append((u, v, 1))
    for v in right:
        flow_edges.append((v, "T", 1))

    ek = edmonds_karp(flow_nodes, flow_edges, "S", "T")
    matching = [
        (u, v) for u, v in bip_edges if ek["flow"][u][v] == 1
    ]

    # Konig minimum vertex cover from final residual S* reachable set:
    # C* = (L \ S*) U (R cap S*)
    s_set = set(ek["s_set"])
    min_vertex_cover = sorted((set(left) - s_set) | (set(right) & s_set))

    # Verify C* covers every bipartite edge
    cover_set = set(min_vertex_cover)
    assert all(u in cover_set or v in cover_set for u, v in bip_edges)
    assert len(matching) == len(min_vertex_cover)

    # Hall violation witness: A = L cap S*, N(A) = R cap S*
    hall_a = sorted(set(left) & s_set)
    hall_na = sorted({v for u, v in bip_edges if u in hall_a})
    assert len(hall_na) < len(hall_a)

    # Method 2: Direct DFS augmenting path (Kuhn / Hungarian)
    adj_l: dict[str, list[str]] = {u: [] for u in left}
    for u, v in bip_edges:
        adj_l[u].append(v)
    match_r: dict[str, str] = {}

    def aug(u: str, vis: set[str]) -> bool:
        for v in adj_l[u]:
            if v in vis:
                continue
            vis.add(v)
            if v not in match_r or aug(match_r[v], vis):
                match_r[v] = u
                return True
        return False

    direct_size = 0
    for u in left:
        if aug(u, set()):
            direct_size += 1
    assert direct_size == len(matching)

    # Extension: Capacitated shift scheduling
    # Each engineer can cover at most 2 shifts; services P0..P5 need [2, 2, 2, 1, 1, 1] = 9 slots
    demand = {"P0": 2, "P1": 2, "P2": 2, "P3": 1, "P4": 1, "P5": 1}
    cap_edges_ext: list[tuple[str, str, int]] = []
    for u in left:
        cap_edges_ext.append(("S", u, 2))
    for u, v in bip_edges:
        cap_edges_ext.append((u, v, 1))
    for v, d in demand.items():
        cap_edges_ext.append((v, "T", d))
    cap_res = edmonds_karp(flow_nodes, cap_edges_ext, "S", "T")

    return {
        "matching": matching,
        "matching_size": len(matching),
        "direct_size": direct_size,
        "min_vertex_cover": min_vertex_cover,
        "hall_a": hall_a,
        "hall_na": hall_na,
        "capacitated_demand_total": sum(demand.values()),
        "capacitated_filled": cap_res["max_flow"],
        "capacitated_cut": cap_res["cut_edges"],
    }


def main() -> None:
    print("=== 1. DAG Kahn Topological Sort & CPM ===")
    r1 = exp_dag_cpm()
    b = r1["base"]
    print(f"Edges={b['num_edges']}, TotalWork={b['total_work']}m, Makespan={b['makespan']}m, MaxSpeedup={b['max_speedup']:.4f}x")
    print("Topo:", " -> ".join(b["topo"]))
    for v in b["topo"]:
        print(f"  {v:12s} ES={b['es'][v]:2d} EF={b['ef'][v]:2d} LS={b['ls'][v]:2d} LF={b['lf'][v]:2d} slack={b['slack'][v]:2d}")
    print("Critical path:", " -> ".join(b["critical"]))
    print(f"After cutting non-critical T3:auth (4->1): makespan={r1['noncrit']['makespan']}m, critical={r1['noncrit']['critical']}")
    print(f"After cutting critical T4:store (7->3):    makespan={r1['crit_shift']['makespan']}m, critical={r1['crit_shift']['critical']}")

    print("\n=== 2. Tarjan SCC (12-node microservice graph) ===")
    r2 = exp_tarjan_scc()
    print(f"SCC count={len(r2['sccs'])}, reverse_topo_ok={r2['reverse_topo_ok']}, cond_edges={len(r2['cond_edges'])}")
    for idx, comp in enumerate(r2["sccs"]):
        print(f"  SCC#{idx}: {comp}")
    print("disc/low:", {k: (r2["disc"][k], r2["low"][k]) for k in sorted(r2["disc"], key=lambda x: int(x[1:]))})

    print("\n=== 3. Shortest Paths (Dijkstra failure, Bellman-Ford FX, Weighted A*) ===")
    r3 = exp_shortest_paths()
    print("Sub-exp A Dijkstra (closed-set) on negative edge:", r3["dijk_neg"])
    print("Sub-exp A Bellman-Ford exact:", r3["bf_neg"]["dist"], "rounds:", r3["bf_neg"]["rounds_used"])
    print(f"Sub-exp B FX negative cycle: {r3['fx_bf']['cycle']}, product={r3['fx_product']:.6f}, profit={r3['fx_profit_pct']:.4f}%, sum_w={r3['fx_cycle_weight']:.6f}")
    print("Sub-exp C Weighted A* on 20x20 weighted grid:")
    base_exp = r3["astar_sweep"][0]["expanded"]
    base_cost = r3["astar_sweep"][0]["cost"]
    for row in r3["astar_sweep"]:
        print(
            f"  w={row['weight']:4.2f}  cost={row['cost']:2d} (ratio={row['cost']/base_cost:.4f})  "
            f"expanded={row['expanded']:3d} ({row['expanded']/base_exp*100:5.1f}% of Dijkstra)"
        )

    print("\n=== 4. Minimum Spanning Tree (7-DC backbone) ===")
    r4 = exp_mst()
    print(f"MST cost={r4['total_cost']} (all 12 edges sum={r4['total_all_edges_cost']}), cut_property_verified={r4['cut_property_verified']}")
    print("Kruskal edges:", r4["kruskal_edges"])
    print("Prim edges:   ", r4["prim_edges"])

    print("\n=== 5. Inter-DC Max-Flow / Min-Cut ===")
    r5 = exp_maxflow_mincut()
    ek = r5["ek"]
    dn = r5["dinic"]
    print(f"Edmonds-Karp max_flow={ek['max_flow']} Gbps in {len(ek['steps'])} augmenting paths")
    for i, st in enumerate(ek["steps"], 1):
        print(f"  Step {i}: {' -> '.join(st['path'])} (hops={st['hops']}, +{st['bottleneck']} => {st['cum_flow']} Gbps)")
    print(f"Dinic max_flow={dn['max_flow']} Gbps in {dn['phases']} level-graph phases, {dn['pushes']} edge pushes")
    print(f"Min-Cut S*={ek['s_set']} | T*={ek['t_set']}")
    print(f"Cut edges (sum={ek['min_cut_cap']}): {ek['cut_edges']}")
    print(f"Back edges across cut: {ek['back_edges']}")
    print(f"Pathological U=10^6 graph: bad-DFS FF={r5['bad_ff_worst_steps']:,}, EK={r5['bad_ek_steps']} steps, Dinic={r5['bad_dn_phases']} phases")
    print("Expansion sensitivity (delta Gbps -> max_flow Gbps):")
    print("  non-cut F->T:      ", r5["curve_noncut"])
    print("  single cut B->D:   ", r5["curve_single_cut"])
    print("  joint cut A->D&B->E:", r5["curve_joint_cut"])

    # Print final residual matrix ordered by S* then T* (preserving node declaration order)
    s_order = [u for u in r5["nodes"] if u in ek["s_set"]]
    t_order = [u for u in r5["nodes"] if u in ek["t_set"]]
    ordered = s_order + t_order
    print("Ordered nodes (S* then T*):", ordered)
    print("Residual matrix R_{f*} (rows/cols in ordered):")
    for u in ordered:
        row_vals = [ek["cap"][u].get(v, 0) - ek["flow"][u].get(v, 0) for v in ordered]
        print(f"  {u:8s}: {row_vals}")
    print("Original capacity matrix C (rows/cols in ordered):")
    for u in ordered:
        row_vals = [ek["cap"][u].get(v, 0) for v in ordered]
        print(f"  {u:8s}: {row_vals}")
    print("Final positive flow matrix F (rows/cols in ordered):")
    for u in ordered:
        row_vals = [max(0, ek["flow"][u].get(v, 0)) for v in ordered]
        print(f"  {u:8s}: {row_vals}")

    print("\n=== 6. Bipartite Matching, Konig & Hall ===")
    r6 = exp_bipartite_matching()
    print(f"Max matching size={r6['matching_size']} (direct DFS={r6['direct_size']}), matching={r6['matching']}")
    print(f"Konig min vertex cover (size={len(r6['min_vertex_cover'])}): {r6['min_vertex_cover']}")
    print(f"Hall violation witness: A={r6['hall_a']} (|A|={len(r6['hall_a'])}) -> N(A)={r6['hall_na']} (|N(A)|={len(r6['hall_na'])})")
    print(f"Capacitated shift scheduling: filled {r6['capacitated_filled']}/{r6['capacitated_demand_total']} slots, cut={r6['capacitated_cut']}")


if __name__ == "__main__":
    main()
