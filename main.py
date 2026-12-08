import os
from bisect import bisect_right
from itertools import accumulate
from operator import itemgetter

_first = itemgetter(0)
_second = itemgetter(1)
_packed_cache = {}


def packed_capacity(items, cap, total_v):
    """Exact DP over capacities, all dp cells packed into one big int.

    Each cell is an F-bit field holding the best value for that capacity.
    Adding v*B adds v to every field at once (B has a 1 in each field),
    shifting by w fields moves cell c to c+w, and the SWAR comparison
    below takes the elementwise max of dp and the candidate in C speed.
    F is chosen so no field value reaches the guard bit (bit F-1).
    """
    width = total_v.bit_length() + 1
    if width < 2:
        width = 2
    key = (cap, width)
    consts = _packed_cache.get(key)
    if consts is None:
        fields = cap + 1
        ones = ((1 << (width * fields)) - 1) // ((1 << width) - 1)
        consts = (ones, ones << (width - 1), (1 << (width * fields)) - 1)
        if len(_packed_cache) < 512:
            _packed_cache[key] = consts
    ones, guard, mask = consts
    dp = 0
    for w, v in items:
        cand = ((dp + v * ones) << (w * width)) & mask
        diff = ((dp | guard) - cand) & guard
        sel = diff - (diff >> (width - 1))
        dp = cand ^ ((dp ^ cand) & sel)
    return (dp >> (cap * width)) & ((1 << width) - 1)


def packed_value(items, cap, total_v):
    """Exact DP over values: each packed field holds the min weight
    achieving that value (INF = 2^(F-2) > cap for unreachable). F is
    wide enough that even the largest min-weight plus one more item
    stays below the guard bit, so no field ever carries into the next."""
    total_w = sum(map(_first, items))
    width = max(cap.bit_length() + 2, (total_w + max(map(_first, items))).bit_length() + 1)
    fields = total_v + 1
    ones = ((1 << (width * fields)) - 1) // ((1 << width) - 1)
    guard = ones << (width - 1)
    mask = (1 << (width * fields)) - 1
    inf = 1 << (width - 2)
    dp = (inf * ones) & ~((1 << width) - 1)
    low_inf = {}
    for w, v in items:
        shift = v * width
        fill = low_inf.get(v)
        if fill is None:
            # Candidate fields below v have no source cell; they must
            # read INF, not 0, or they would win the elementwise min.
            fill = inf * (((1 << shift) - 1) // ((1 << width) - 1))
            low_inf[v] = fill
        cand = (((dp + w * ones) << shift) & mask) | fill
        diff = ((cand | guard) - dp) & guard
        sel = diff - (diff >> (width - 1))
        dp = cand ^ ((dp ^ cand) & sel)
    field_mask = (1 << width) - 1
    ans = total_v
    while ((dp >> (ans * width)) & field_mask) > cap:
        ans -= 1
    return ans


def meet_in_middle(items, cap, total_v):
    """Enumerate both halves as single ints (weight << VB | value),
    Pareto-prune the second half, then bisect it for each first subset."""
    vbits = total_v.bit_length() or 1
    vmask = (1 << vbits) - 1
    half = len(items) // 2
    keys1 = [0]
    for w, v in items[:half]:
        k = (w << vbits) | v
        keys1 += [x + k for x in keys1]
    keys2 = [0]
    for w, v in items[half:]:
        k = (w << vbits) | v
        keys2 += [x + k for x in keys2]
    keys2.sort()
    pw = []
    pv = []
    best = -1
    for k in keys2:
        w = k >> vbits
        if w > cap:
            break
        v = k & vmask
        if v > best:
            best = v
            pw.append(w)
            pv.append(v)
    ans = 0
    for k in keys1:
        w = k >> vbits
        if w <= cap:
            total = (k & vmask) + pv[bisect_right(pw, cap - w) - 1]
            if total > ans:
                ans = total
    return ans


def branch_and_bound(items, cap, node_limit, incumbent=0):
    """DFS branch and bound, items sorted by value/weight ratio, with the
    fractional-knapsack upper bound from prefix sums + bisect. Returns
    None if the node limit is exceeded (caller falls back to an exact
    DP / meet-in-the-middle), so worst cases stay bounded."""
    items = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    n = len(items)
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    ratios = [v / w for w, v in items]
    pw = [0] + list(accumulate(ws))
    pv = [0] + list(accumulate(vs))
    # Greedy incumbent (also at least the best single item).
    best = max(vs)
    room = cap
    val = 0
    for w, v in items:
        if w <= room:
            room -= w
            val += v
    if val > best:
        best = val
    if incumbent > best:
        best = incumbent
    nodes = 0
    stack = [(0, cap, 0)]
    while stack:
        i, room, val = stack.pop()
        nodes += 1
        if nodes > node_limit:
            return None
        if val > best:
            best = val
        if i >= n:
            continue
        if pw[n] - pw[i] <= room:
            total = val + pv[n] - pv[i]
            if total > best:
                best = total
            continue
        j = bisect_right(pw, pw[i] + room, i + 1, n + 1) - 1
        bound = val + pv[j] - pv[i]
        if j < n:
            bound += (room - (pw[j] - pw[i])) * ratios[j]
        if bound <= best + bound * 1e-12 + 1e-9:
            continue
        stack.append((i + 1, room, val))
        if ws[i] <= room:
            stack.append((i + 1, room - ws[i], val + vs[i]))
    return best


def reduce_by_weight(items, cap):
    """For a small capacity, at most cap//w items of weight w can ever be
    taken, so keep only that many highest-value ones per weight."""
    # cap is small here (n > 8*cap and n <= 20000), so index by weight.
    from heapq import nlargest

    groups = [[] for _ in range(cap + 1)]
    for w, v in items:
        groups[w].append(v)
    reduced = []
    for w in range(1, cap + 1):
        values = groups[w]
        if values:
            reduced += [(w, v) for v in nlargest(cap // w, values)]
    return reduced


def reduce_by_value(items, cap):
    """For tiny values, of items with value v only the lightest ones can
    matter: keep the lightest prefix whose total weight fits."""
    groups = {}
    for w, v in items:
        group = groups.get(v)
        if group is None:
            groups[v] = [w]
        else:
            group.append(w)
    reduced = []
    for v, weights in groups.items():
        weights.sort()
        total = 0
        for w in weights:
            total += w
            if total > cap:
                break
            reduced.append((w, v))
    return reduced


def core_reduce(items, cap):
    """Reduced-cost fixing around the fractional-knapsack break item.

    Sort by ratio; the LP optimum takes every item before the break
    item s, a fraction of s, and nothing after. Flipping item i away
    from its LP status loses at least w_i*|ratio_i - ratio_s| against
    the LP bound, so when that penalty exceeds the bound's gap over
    the greedy incumbent, no solution beating the incumbent flips i:
    items before s are fixed in, items after s fixed out. What remains
    is the core, usually far smaller than the whole case. Returns
    (incumbent, fixed_value, core_items, core_cap)."""
    items = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    ratios = [v / w for w, v in items]
    pw = [0] + list(accumulate(ws))
    pv = [0] + list(accumulate(vs))
    best = max(vs)
    room = cap
    val = 0
    for w, v in items:
        if w <= room:
            room -= w
            val += v
    if val > best:
        best = val
    s = bisect_right(pw, cap) - 1
    if s >= len(items):
        return pv[-1], pv[-1], [], 0
    bound = pv[s] + (cap - pw[s]) * ratios[s]
    gap = bound - best
    if gap < 0:
        gap = 0.0
    rs = ratios[s]
    core = []
    fixed_v = 0
    fixed_w = 0
    for i, (w, v) in enumerate(items):
        if i < s:
            penalty = w * (ratios[i] - rs)
            if penalty > gap + 1e-9 * (bound + penalty):
                fixed_v += v
                fixed_w += w
                continue
        elif i > s:
            penalty = w * (rs - ratios[i])
            if penalty > gap + 1e-9 * (bound + penalty):
                continue
        core.append((w, v))
    core_cap = cap - fixed_w
    core = [(w, v) for w, v in core if w <= core_cap]
    return best, fixed_v, core, core_cap


def solve_core(core, core_cap, incumbent):
    """Exact solve of the (small) core by whichever method is cheapest
    for its shape; branch and bound first when it might finish well
    inside the fallback's cost, with the incumbent pruning it."""
    n = len(core)
    if n == 0:
        return 0
    total_w = sum(map(_first, core))
    total_v = sum(map(_second, core))
    if total_w <= core_cap:
        return total_v
    eff_cap = core_cap if core_cap < total_w else total_w
    cap_units = n * eff_cap * (total_v.bit_length() + 1)
    val_units = n * total_v * (core_cap.bit_length() + 2)
    packed_units = cap_units if cap_units < val_units else val_units
    # Estimated microseconds: packed DP does ~2800 units/us in C loops,
    # meet-in-the-middle ~1.2us per enumerated subset of the half.
    mitm_us = (1 << (n // 2)) * 1.2 if n <= 34 else None
    if mitm_us is not None and n <= 24 and mitm_us <= packed_units / 2800:
        return meet_in_middle(core, core_cap, total_v)
    if mitm_us is not None and mitm_us < packed_units / 2800:
        node_limit = 2500
        fallback = 0
    else:
        node_limit = packed_units // 4000 + 200
        fallback = 1 if cap_units <= val_units else 2
    ans = branch_and_bound(core, core_cap, node_limit, incumbent)
    if ans is not None:
        return ans
    if fallback == 0:
        return meet_in_middle(core, core_cap, total_v)
    if fallback == 1:
        return packed_capacity(core, eff_cap, total_v)
    return packed_value(core, core_cap, total_v)


def solve_case(weights, values, cap):
    if not weights or cap == 0:
        return 0
    if max(weights) <= cap and sum(weights) <= cap:
        return sum(values)
    items = [(w, v) for w, v in zip(weights, values) if w <= cap and v]
    if not items:
        return 0
    total_w = sum(map(_first, items))
    total_v = sum(map(_second, items))
    if total_w <= cap:
        return total_v
    n = len(items)
    if n > 8 * cap:
        items = reduce_by_weight(items, cap)
        n = len(items)
        total_w = sum(map(_first, items))
        total_v = sum(map(_second, items))
        if total_w <= cap:
            return total_v
    elif total_v <= 4 * n and n > 60:
        items = reduce_by_value(items, cap)
        n = len(items)
        total_w = sum(map(_first, items))
        total_v = sum(map(_second, items))
        if total_w <= cap:
            return total_v
    eff_cap = cap if cap < total_w else total_w
    # Small cases: packed DP directly, no core-reduction overhead.
    if n <= 16 and eff_cap <= 256:
        return packed_capacity(items, eff_cap, total_v)
    best, fixed_v, core, core_cap = core_reduce(items, cap)
    if not core:
        return best
    ans = fixed_v + solve_core(core, core_cap, best - fixed_v)
    return ans if ans > best else best


def solve(data):
    if len(data) > 500000:
        # The C JSON parser converts a megabyte of ints faster than
        # map(int, ...) by more than its import costs at this size.
        import json

        nums = json.loads(
            b"[" + data.translate(bytes.maketrans(b"\n ", b",,"))[:-1] + b"]"
        )
    else:
        nums = list(map(int, data.split()))
    if not nums:
        return b""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        end = pos + 2 * n
        out.append(str(solve_case(nums[pos:end:2], nums[pos + 1:end:2], cap)))
        pos = end
    return ("\n".join(out) + "\n").encode()


def main():
    name = [f for f in os.listdir("/input") if f.endswith(".in")][0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "wb") as fh:
        fh.write(solve(data))


if __name__ == "__main__":
    main()
