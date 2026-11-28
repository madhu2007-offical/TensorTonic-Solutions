import math


def roi_pool(feature_map: list, rois: list, output_size: int) -> list:
    """
    Returns a list of pooled grids.
    """
    results = []

    for x1, y1, x2, y2 in rois:
        roi_h = y2 - y1
        roi_w = x2 - x1
        pooled_grid = []

        for i in range(output_size):
            h_start = y1 + (i * roi_h) // output_size
            h_end = y1 + ((i + 1) * roi_h) // output_size
            if h_end <= h_start:
                h_end = h_start + 1

            row_out = []
            for j in range(output_size):
                w_start = x1 + (j * roi_w) // output_size
                w_end = x1 + ((j + 1) * roi_w) // output_size
                if w_end <= w_start:
                    w_end = w_start + 1

                max_val = max(
                    feature_map[r][c]
                    for r in range(h_start, h_end)
                    for c in range(w_start, w_end)
                )
                row_out.append(max_val)

            pooled_grid.append(row_out)

        results.append(pooled_grid)

    return results