import numpy as np


def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    grid = np.asarray(board, dtype=int)
    n = grid.shape[0]
    color = grid[row, col]

    visited = np.zeros((n, n), dtype=bool)
    visited[row, col] = True

    group = [[int(row), int(col)]]
    liberties = []
    stack = [(int(row), int(col))]

    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and not visited[nr, nc]:
                visited[nr, nc] = True
                val = grid[nr, nc]
                if val == color:
                    group.append([nr, nc])
                    stack.append((nr, nc))
                elif val == 0:
                    liberties.append([nr, nc])

    group.sort()
    liberties.sort()
    return group, liberties