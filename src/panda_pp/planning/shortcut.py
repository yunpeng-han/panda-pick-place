"""Path shortcutting: replaces detours of an RRT path by straight joint-space edges."""

import numpy as np


def path_length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def shortcut(path, edge_free, rng, iterations):
    """Repeatedly pick two random points on the path and connect them directly if possible.

    The points may lie inside edges, not only on waypoints, so corners get cut as well. By
    the triangle inequality a replacement never makes the path longer."""
    path = _prune(np.asarray(path, float), edge_free)
    for _ in range(iterations):
        if len(path) <= 2:
            break
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        s1, s2 = np.sort(rng.uniform(0, s[-1], 2))
        i, j = np.searchsorted(s, [s1, s2], side="right") - 1
        if i == j:
            continue  # both on the same straight edge
        p1, p2 = (path[k] + (x - s[k]) / (s[k + 1] - s[k]) * (path[k + 1] - path[k])
                  for k, x in ((i, s1), (j, s2)))
        if edge_free(p1, p2):
            path = _drop_duplicates(np.vstack([path[:i + 1], p1, p2, path[j + 1:]]))
    return _prune(path, edge_free)


def _prune(path, edge_free):
    """From every waypoint jump to the furthest waypoint that is directly reachable."""
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not edge_free(path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return np.array(out)


def _drop_duplicates(path):
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-9]
    return path[keep]
