"""Axis constants for the (n_frames, n_rows, n_reps, n_cols) data layout.

The constants name axis *positions* in that layout; they are not interchangeable.
"""

FRAME = 0  # axis 0: frames
ROW = 1  # axis 1: readout lines (n_rows)
REP = 2  # axis 2: repetitions (n_reps)
COL = 3  # axis 3: pixels per readout line (n_cols)
