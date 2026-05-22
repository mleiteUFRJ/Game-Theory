import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation

# ============================================================
# Spatial Prisoner's Dilemma on a 100x100 lattice
# ============================================================
# States:
#   1 = Cooperator (C)
#   0 = Defector  (D)
#
# Colors in the visualization:
#   Blue   : C that remained C
#   Red    : D that remained D
#   Green  : D became C
#   Yellow : C became D
#
# Payoff matrix:
#   C vs C -> 1
#   C vs D -> 0
#   D vs C -> b
#   D vs D -> 0
#
# Parameter:
#   b = 1,70
# ============================================================

# ---------------------- PARAMETERS --------------------------
L = 100                 # lattice size
b = 1.10                # temptation parameter
steps = 30             # number of time steps
np.random.seed(None)    # random seed

# ------------------------------------------------------------
# Initial configuration:
# 50% cooperators, 50% defectors
# ------------------------------------------------------------
state = np.random.choice([0, 1], size=(L, L))

# ------------------------------------------------------------
# Moore neighborhood (8 neighbors)
# periodic boundary conditions
# ------------------------------------------------------------
neighbor_offsets = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]


def payoff(i, j, grid):
    """
    Compute payoff of player at position (i,j).
    """

    player = grid[i, j]
    total = 0.0

    for di, dj in neighbor_offsets:
        ni = (i + di) % L
        nj = (j + dj) % L

        neighbor = grid[ni, nj]

        # Cooperator
        if player == 1:
            if neighbor == 1:
                total += 1
            else:
                total += 0

        # Defector
        else:
            if neighbor == 1:
                total += b
            else:
                total += 0

    return total


# ------------------------------------------------------------
# Visualization encoding
# ------------------------------------------------------------
# 0 -> red     : D remained D
# 1 -> blue    : C remained C
# 2 -> green   : D became C
# 3 -> yellow  : C became D
# ------------------------------------------------------------

visual_grid = np.zeros((L, L), dtype=int)

for i in range(L):
    for j in range(L):
        if state[i, j] == 1:
            visual_grid[i, j] = 1
        else:
            visual_grid[i, j] = 0


# Custom colormap
cmap = ListedColormap([
    'red',
    'blue',
    'green',
    'yellow'
])


# ------------------------------------------------------------
# Figure setup
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 8))

im = ax.imshow(visual_grid, cmap=cmap, vmin=0, vmax=3)

ax.set_title(f"Spatial Prisoner's Dilemma (b = {b})")
ax.set_xticks([])
ax.set_yticks([])


# ------------------------------------------------------------
# Statistics text
# ------------------------------------------------------------
text = ax.text(
    0.02,
    1.02,
    '',
    transform=ax.transAxes,
    fontsize=11
)


# ------------------------------------------------------------
# Evolution rule:
# each player copies the strategy of the highest-payoff
# individual among itself and neighbors.
# ------------------------------------------------------------

def update(frame):
    global state

    old_state = state.copy()

    payoff_grid = np.zeros((L, L))

    # Compute payoffs
    for i in range(L):
        for j in range(L):
            payoff_grid[i, j] = payoff(i, j, old_state)

    new_state = old_state.copy()

    # Strategy update
    for i in range(L):
        for j in range(L):

            best_payoff = payoff_grid[i, j]
            best_strategy = old_state[i, j]

            # Check neighbors
            for di, dj in neighbor_offsets:
                ni = (i + di) % L
                nj = (j + dj) % L

                if payoff_grid[ni, nj] > best_payoff:
                    best_payoff = payoff_grid[ni, nj]
                    best_strategy = old_state[ni, nj]

            new_state[i, j] = best_strategy

    # Build visual grid with transition colors
    visual = np.zeros((L, L), dtype=int)

    for i in range(L):
        for j in range(L):

            old = old_state[i, j]
            new = new_state[i, j]

            # D stayed D
            if old == 0 and new == 0:
                visual[i, j] = 0

            # C stayed C
            elif old == 1 and new == 1:
                visual[i, j] = 1

            # D became C
            elif old == 0 and new == 1:
                visual[i, j] = 2

            # C became D
            elif old == 1 and new == 0:
                visual[i, j] = 3

    state = new_state

    # Statistics
    cooperators = np.sum(state)
    defectors = L * L - cooperators

    cooperation_rate = cooperators / (L * L)

    text.set_text(
        f"Step: {frame}   "
        f"C: {cooperators}   "
        f"D: {defectors}   "
        f"Cooperation: {cooperation_rate:.3f}"
    )

    # --------------------------------------------------------
    # Print evolution step by step in the terminal
    # --------------------------------------------------------
    print("=" * 60)
    print(f"STEP {frame}")
    print(f"Cooperators : {cooperators}")
    print(f"Defectors   : {defectors}")
    print(f"Cooperation : {cooperation_rate:.4f}")

    became_c = np.sum((old_state == 0) & (new_state == 1))
    became_d = np.sum((old_state == 1) & (new_state == 0))

    print(f"D -> C transitions : {became_c}")
    print(f"C -> D transitions : {became_d}")

    im.set_array(visual)

    return [im, text]


# ------------------------------------------------------------
# Animation
# ------------------------------------------------------------
ani = FuncAnimation(
    fig,
    update,
    frames=steps,
    interval=50,
    blit=True
)

plt.show()
