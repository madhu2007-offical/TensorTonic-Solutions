import numpy as np
from collections import deque

def resolve_go_action(board: list, player: int, action: int, consecutive_passes: int, move_count: int) -> tuple:
    """
    Returns: a tuple: next board, player, captures, consecutive passes, move count, terminal.
    """
    next_board = np.array(board, dtype=int, copy=True)
    n = next_board.shape[0]
    area = n * n
    captures = 0

    if action == area:
        next_consecutive_passes = int(consecutive_passes + 1)
    else:
        r, c = divmod(action, n)
        next_board[r, c] = player
        opponent = -player
        next_consecutive_passes = 0

        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        checked_opponent = set()

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and next_board[nr, nc] == opponent:
                if (nr, nc) in checked_opponent:
                    continue

                # BFS to collect the opposing group and check for liberties
                group = [(nr, nc)]
                queue = deque([(nr, nc)])
                group_visited = {(nr, nc)}
                has_liberty = False

                while queue:
                    cr, cc = queue.popleft()
                    for ddr, ddc in directions:
                        nnr, nnc = cr + ddr, cc + ddc
                        if 0 <= nnr < n and 0 <= nnc < n:
                            val = next_board[nnr, nnc]
                            if val == 0:
                                has_liberty = True
                            elif val == opponent and (nnr, nnc) not in group_visited:
                                group_visited.add((nnr, nnc))
                                group.append((nnr, nnc))
                                queue.append((nnr, nnc))

                checked_opponent.update(group_visited)

                if not has_liberty:
                    for gr, gc in group:
                        next_board[gr, gc] = 0
                    captures += len(group)

    next_player = int(-player)
    next_move_count = int(move_count + 1)
    terminal = bool(next_consecutive_passes >= 2 or next_move_count >= 2 * area)

    return (
        next_board,
        next_player,
        int(captures),
        next_consecutive_passes,
        next_move_count,
        terminal,
    )