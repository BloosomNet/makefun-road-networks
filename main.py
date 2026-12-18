# Multi-source Dijkstra over each road network: all hubs start at distance
# 0 in one heap, so a single pass yields every node's nearest-hub distance.
# Dense small maps first collapse parallel roads to the cheapest per pair.
import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(nums):
    it = iter(nums)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        s = next(it)
        hubs = [next(it) for _ in range(s)]
        adj = [[] for _ in range(n)]
        if m > n * 24 and n <= 400:
            # Dense map: keep only the cheapest parallel road per pair.
            best = {}
            for _ in range(m):
                u = next(it); v = next(it); w = next(it)
                if u == v:
                    continue
                k = u * n + v
                old = best.get(k)
                if old is None or w < old:
                    best[k] = w
            for k, w in best.items():
                u, v = divmod(k, n)
                adj[u].append((v, w))
        else:
            for _ in range(m):
                u = next(it); v = next(it); w = next(it)
                if u != v:
                    adj[u].append((v, w))
        dist = [INF] * n
        heap = []
        for h in hubs:
            dist[h] = 0
            heap.append((0, h))
        # heap of distinct hubs at 0 is already a valid heap
        pop = heappop
        push = heappush
        dist_local = dist
        adj_local = adj
        while heap:
            d, u = pop(heap)
            if d != dist_local[u]:
                continue
            for v, w in adj_local[u]:
                nd = d + w
                if nd < dist_local[v]:
                    dist_local[v] = nd
                    push(heap, (nd, v))
        cnt = 0
        total = 0
        for d in dist:
            if d != INF:
                cnt += 1
                total += d
        out.append(f"{cnt} {total}")
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_path = None
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        out_path = os.path.join(out_dir, name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()
    if not data.split():
        return
    text = solve(map(int, data.split()))
    if out_path:
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
