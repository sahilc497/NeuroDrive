"""Conservative route planner for the known 2D simulator geometry."""
import heapq
import math


def point_segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else (
        (p[0] - a[0]) * dx + (p[1] - a[1]) * dy
    ) / length
    t = max(0.0, min(1.0, t))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def segment_distance(a, b, c, d):
    # Intersection for nonparallel segments; collinear overlaps are
    # covered by the endpoint-to-segment distance checks.
    ux, uy = b[0] - a[0], b[1] - a[1]
    vx, vy = d[0] - c[0], d[1] - c[1]
    wx, wy = c[0] - a[0], c[1] - a[1]
    cross = ux * vy - uy * vx
    if abs(cross) > 1e-12:
        t = (wx * vy - wy * vx) / cross
        s = (wx * uy - wy * ux) / cross
        if 0 <= t <= 1 and 0 <= s <= 1:
            return 0.0
    return min(
        point_segment(a, c, d), point_segment(b, c, d),
        point_segment(c, a, b), point_segment(d, a, b)
    )


def plan_route(start, goal, static, moving, vehicle_radius, margin=0.32):
    """A* over grid points, avoiding each circle's entire swept capsule."""
    capsules = [
        ((x, y), (x, y), r + vehicle_radius + margin)
        for x, y, r in static
    ] + [
        ((x1, y1), (x2, y2), r + vehicle_radius + margin)
        for x1, y1, x2, y2, r, _, _ in moving
    ]

    def clear(a, b):
        return all(segment_distance(a, b, c, d) > r for c, d, r in capsules)

    if not clear(start, start) or not clear(goal, goal):
        return []
    if clear(start, goal):
        return [start, goal]

    res = 0.20
    xs = [start[0], goal[0]]
    ys = [start[1], goal[1]]
    for a, b, r in capsules:
        xs += [a[0] - r, a[0] + r, b[0] - r, b[0] + r]
        ys += [a[1] - r, a[1] + r, b[1] - r, b[1] + r]
    lo_x, hi_x = math.floor((min(xs)-0.8)/res), math.ceil((max(xs)+0.8)/res)
    lo_y, hi_y = math.floor((min(ys)-0.8)/res), math.ceil((max(ys)+0.8)/res)
    def point(n):
        return (n[0] * res, n[1] * res)
    def cell(p):
        return (round(p[0] / res), round(p[1] / res))
    first, last = cell(start), cell(goal)
    if not clear(start, point(first)) or not clear(point(last), goal):
        return []

    queue = [(math.dist(point(first), point(last)), 0.0, first)]
    costs, parents = {first: 0.0}, {}
    while queue:
        _, g, node = heapq.heappop(queue)
        if g > costs[node] + 1e-10:
            continue
        if node == last:
            break
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if not (dx or dy):
                    continue
                nxt = (node[0] + dx, node[1] + dy)
                if not (lo_x <= nxt[0] <= hi_x and lo_y <= nxt[1] <= hi_y):
                    continue
                new_g = g + res * math.hypot(dx, dy)
                if new_g >= costs.get(nxt, float("inf")) - 1e-10:
                    continue
                if not clear(point(node), point(nxt)):
                    continue
                costs[nxt] = new_g
                parents[nxt] = node
                heapq.heappush(queue, (
                    new_g + math.dist(point(nxt), point(last)), new_g, nxt
                ))
    else:
        return []

    cells = [last]
    while cells[-1] != first:
        cells.append(parents[cells[-1]])
    raw = [start] + [point(n) for n in reversed(cells)] + [goal]
    # Remove redundant grid corners only where the exact segment is clear.
    smooth = [start]
    i = 0
    while i < len(raw) - 1:
        j = len(raw) - 1
        while j > i + 1 and not clear(raw[i], raw[j]):
            j -= 1
        smooth.append(raw[j])
        i = j
    return smooth
