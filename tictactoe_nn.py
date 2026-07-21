"""
tictactoe_nn.py — A minimal neural network that learns tic-tac-toe via self-play.

Only dependency: numpy.

============================================================================
HOW IT WORKS (overview)
============================================================================

Board representation
--------------------
The board is a flat numpy array of 9 floats:

        index:            cell numbers (what you type):
        0 | 1 | 2              1 | 2 | 3
        ---------              ---------
        3 | 4 | 5              4 | 5 | 6
        ---------              ---------
        6 | 7 | 8              7 | 8 | 9

    +1 = X,  -1 = O,  0 = empty.

Perspective trick: before feeding the board to the network we multiply it
by the player to move (+1 or -1). That way the network always sees the
board "from the mover's point of view" — its own stones are +1, the
opponent's are -1. One single network can therefore play both sides.

The network
-----------
A tiny feedforward net:

    9 inputs  --W1-->  36 hidden (ReLU)  --W2-->  9 outputs

Each output is a Q-value: "how good is it to play in this cell from the
current position?". To pick a move we take the legal cell with the highest
Q-value (illegal cells are masked out with -inf).

Learning algorithm: Monte-Carlo Q-learning
------------------------------------------
This is the simplest possible flavour of Q-learning:

1. Play a full game of self-play. Both sides use the same network with
   epsilon-greedy exploration (with probability eps pick a random legal
   move, otherwise the best move according to the network).
2. When the game ends, assign a final reward:
       winner's moves  -> +1
       loser's moves   -> -1
       draw            ->  0   for both players
3. Propagate that reward backwards through each player's moves with a
   discount factor gamma:  the move made t steps before the end of the
   player's own move sequence gets target = reward * gamma**t.
   (Later moves are more responsible for the outcome than earlier ones.)
4. Do one gradient-descent step pushing Q(state)[chosen action] toward
   that target (mean-squared-error loss, only on the actions actually
   played — the other 8 outputs receive no gradient).

Because rewards are only assigned at the end of the game there is no
bootstrapping / max-over-next-state involved, which keeps the code short
and very stable.

Exploration is annealed: eps decays from 1.0 (pure random) to 0.1 over
training, so the net first sees a broad variety of positions and then
refines its actual policy.

Progress reporting
------------------
Every 1000 self-play games we freeze the network and play 200 evaluation
games (greedy, no exploration) against a uniformly random opponent —
100 games as X and 100 as O — and print the win/draw/loss rate. A random
player wins ~44%/29% of games as X/O against another random player, so
you can watch the numbers climb well above that as the net learns.

After training you play against the net in the terminal: type 1-9 to
place your mark in the corresponding cell.
============================================================================
"""

import numpy as np

# ----------------------------------------------------------------------------
# Hyperparameters — tuned so training finishes in well under a minute
# ----------------------------------------------------------------------------
HIDDEN = 36           # hidden layer size
LR = 0.02             # learning rate for plain SGD
GAMMA = 0.9           # discount factor for propagating the final reward
N_GAMES = 20_000      # number of self-play training games
EPS_START = 1.0       # initial exploration rate (100% random moves)
EPS_END = 0.1         # final exploration rate
EVAL_EVERY = 1000     # print a progress report every this many games
EVAL_GAMES = 200      # evaluation games vs. random per report (100 as X, 100 as O)

# Reproducible runs; comment this out for a different net every time.
rng = np.random.default_rng(0)


# ----------------------------------------------------------------------------
# The neural network: 9 -> 36 (ReLU) -> 9, trained with plain SGD
# ----------------------------------------------------------------------------
class Net:
    """Tiny 2-layer feedforward network mapping a board to 9 Q-values."""

    def __init__(self):
        # He initialization: good default scale for ReLU layers.
        self.W1 = rng.normal(0, np.sqrt(2 / 9), (9, HIDDEN))
        self.b1 = np.zeros(HIDDEN)
        self.W2 = rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 9))
        self.b2 = np.zeros(9)

    def forward(self, x):
        """Forward pass.

        x: (batch, 9) array of boards (already in mover's perspective).
        Returns (q, h): Q-values (batch, 9) and hidden activations
        (batch, HIDDEN). The hidden activations are returned so the
        backward pass doesn't have to recompute them.
        """
        h = np.maximum(0.0, x @ self.W1 + self.b1)   # ReLU
        q = h @ self.W2 + self.b2                    # linear output = Q-values
        return q, h

    def train_step(self, states, actions, targets):
        """One SGD step on a batch of (state, chosen action, target Q) triples.

        Loss = mean over the batch of (Q(state)[action] - target)^2.
        Only the output unit of the action actually played receives a
        gradient — the other 8 outputs are untouched, exactly as in
        standard Q-learning.
        """
        n = len(states)
        q, h = self.forward(states)

        # dLoss/dq is zero everywhere except at the chosen actions.
        dq = np.zeros_like(q)                                  # (n, 9)
        dq[np.arange(n), actions] = (q[np.arange(n), actions] - targets) * (2 / n)

        # Backprop through the linear output layer.
        dW2 = h.T @ dq                                         # (HIDDEN, 9)
        db2 = dq.sum(axis=0)
        dh = dq @ self.W2.T                                    # (n, HIDDEN)

        # Backprop through the ReLU (gradient passes only where h > 0).
        dh[h <= 0] = 0.0

        # Backprop through the first layer.
        dW1 = states.T @ dh                                    # (9, HIDDEN)
        db1 = dh.sum(axis=0)

        # Plain gradient descent update.
        self.W1 -= LR * dW1
        self.b1 -= LR * db1
        self.W2 -= LR * dW2
        self.b2 -= LR * db2


# ----------------------------------------------------------------------------
# Game rules
# ----------------------------------------------------------------------------

# All 8 winning lines (rows, columns, diagonals) as index triples.
LINES = np.array([
    [0, 1, 2], [3, 4, 5], [6, 7, 8],   # rows
    [0, 3, 6], [1, 4, 7], [2, 5, 8],   # columns
    [0, 4, 8], [2, 4, 6],              # diagonals
])


def winner(board):
    """Return +1 if X has won, -1 if O has won, 0 otherwise."""
    sums = board[LINES].sum(axis=1)    # sum of each line; +3 or -3 means a win
    if (sums == 3).any():
        return 1
    if (sums == -3).any():
        return -1
    return 0


def legal_moves(board):
    """Indices of empty cells."""
    return np.flatnonzero(board == 0)


def choose_move(net, board, player, eps):
    """Pick a move for `player` using epsilon-greedy on the network's Q-values.

    eps = 0 gives the pure greedy policy (used for evaluation and for
    playing against the human).
    """
    legal = legal_moves(board)
    if eps > 0 and rng.random() < eps:
        return rng.choice(legal)                       # explore: random legal move
    # Exploit: evaluate the board from the mover's perspective and take
    # the legal cell with the highest Q-value.
    q, _ = net.forward((board * player)[None, :])      # shape (1, 9)
    q = q[0]
    masked = np.full(9, -np.inf)
    masked[legal] = q[legal]                           # illegal cells can never win argmax
    return int(np.argmax(masked))


# ----------------------------------------------------------------------------
# Self-play training
# ----------------------------------------------------------------------------

def play_selfplay_game(net, eps):
    """Play one game of the net against itself with exploration rate `eps`.

    Returns (experiences, outcome) where
      experiences: {+1: (states, actions), -1: (states, actions)} — every
                   position each player faced (in its own perspective) and
                   the move it chose there;
      outcome:     +1 (X won), -1 (O won) or 0 (draw).
    """
    board = np.zeros(9)
    states = {1: [], -1: []}
    actions = {1: [], -1: []}
    player = 1                                        # X always moves first

    while True:
        move = choose_move(net, board, player, eps)
        states[player].append(board * player)          # store in mover's perspective
        actions[player].append(move)
        board[move] = player

        w = winner(board)
        if w != 0 or not (board == 0).any():           # someone won, or board full
            return (states, actions), w
        player = -player                               # other player's turn


def train(net):
    """Run the full self-play training loop, printing progress every 1000 games."""
    print(f"Training on {N_GAMES} self-play games ...")
    print(f"{'games':>7}  {'eps':>5}  vs. random opponent (200 games, greedy)")

    for game in range(1, N_GAMES + 1):
        # Linearly anneal exploration from EPS_START down to EPS_END.
        eps = EPS_START + (EPS_END - EPS_START) * (game / N_GAMES)

        (states, actions), outcome = play_selfplay_game(net, eps)

        # Turn the single end-of-game outcome into per-move Q targets and
        # apply one gradient step per player.
        for player in (1, -1):
            s = np.array(states[player])               # (moves, 9)
            a = np.array(actions[player])              # (moves,)
            if outcome == 0:
                reward = 0.0                           # draw: neutral for both
            else:
                reward = 1.0 if outcome == player else -1.0
            # Discount backwards from the game's end: the player's last
            # move gets the full reward, earlier moves geometrically less.
            n = len(a)
            targets = reward * GAMMA ** np.arange(n - 1, -1, -1)
            net.train_step(s, a, targets)

        if game % EVAL_EVERY == 0:
            wins, draws, losses = evaluate(net)
            print(f"{game:>7}  {eps:>5.2f}  "
                  f"win {wins / EVAL_GAMES:5.1%}   "
                  f"draw {draws / EVAL_GAMES:5.1%}   "
                  f"loss {losses / EVAL_GAMES:5.1%}")


def evaluate(net):
    """Play EVAL_GAMES games (greedy net vs. uniform-random opponent).

    The net plays X in the first half and O in the second half so the
    reported numbers aren't skewed by first-move advantage.
    Returns (wins, draws, losses) from the net's point of view.
    """
    wins = draws = losses = 0
    for i in range(EVAL_GAMES):
        net_player = 1 if i < EVAL_GAMES // 2 else -1
        board = np.zeros(9)
        player = 1
        while True:
            if player == net_player:
                move = choose_move(net, board, player, eps=0.0)   # greedy
            else:
                move = rng.choice(legal_moves(board))             # random
            board[move] = player
            w = winner(board)
            if w != 0 or not (board == 0).any():
                if w == 0:
                    draws += 1
                elif w == net_player:
                    wins += 1
                else:
                    losses += 1
                break
            player = -player
    return wins, draws, losses


# ----------------------------------------------------------------------------
# Interactive play against the trained network
# ----------------------------------------------------------------------------

def print_board(board):
    """Pretty-print the board. Empty cells show their number (1-9)."""
    symbols = {1: "X", -1: "O"}
    rows = []
    for r in range(3):
        cells = []
        for c in range(3):
            i = 3 * r + c
            v = int(board[i])
            cells.append(symbols[v] if v != 0 else str(i + 1))
        rows.append(" " + " | ".join(cells))
    print("\n" + "\n-----------\n".join(rows) + "\n")


def human_move(board):
    """Ask the human for a cell number (1-9) until they enter a legal one."""
    legal = legal_moves(board)
    while True:
        raw = input("Your move (1-9): ").strip()
        if raw.isdigit() and 1 <= int(raw) <= 9:
            move = int(raw) - 1                        # 1-9 -> index 0-8
            if move in legal:
                return move
            print("That cell is taken — pick an empty one.")
        else:
            print("Please type a number from 1 to 9.")


def play_vs_human(net):
    """Loop of interactive games: human vs. the trained (greedy) network."""
    print("\n=== Play against the trained net! ===")
    print("Cells are numbered 1-9, left to right, top to bottom.")
    while True:
        # Let the human choose a side; the net takes the other one.
        side = ""
        while side not in ("x", "o"):
            side = input("\nPlay as X (first) or O (second)? [x/o]: ").strip().lower()
        human = 1 if side == "x" else -1

        board = np.zeros(9)
        player = 1                                     # X always starts
        print_board(board)
        while True:
            if player == human:
                move = human_move(board)
            else:
                move = choose_move(net, board, player, eps=0.0)  # greedy, no exploration
                print(f"Net plays cell {move + 1}.")
            board[move] = player
            print_board(board)

            w = winner(board)
            if w == human:
                print("You win! 🎉")
                break
            if w == -human:
                print("The net wins!")
                break
            if not (board == 0).any():
                print("Draw.")
                break
            player = -player

        if input("Play again? [y/n]: ").strip().lower() != "y":
            print("Thanks for playing!")
            break


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    net = Net()
    t0 = time.time()
    train(net)
    print(f"\nTraining finished in {time.time() - t0:.1f}s.")
    play_vs_human(net)
