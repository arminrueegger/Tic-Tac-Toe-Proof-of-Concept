# Tic-Tac-Toe Neural Network

A minimal neural network (pure Python + numpy, no ML frameworks) that teaches
itself tic-tac-toe through self-play — then lets you play against it in the
terminal.

- **Network**: 9 inputs → 36 hidden (ReLU) → 9 outputs (one Q-value per cell)
- **Training**: Monte-Carlo Q-learning over 20,000 self-play games
  (winner's moves rewarded, loser's punished, epsilon-greedy exploration)
- **Training time**: a few seconds

Everything lives in a single file: [`tictactoe_nn.py`](tictactoe_nn.py) —
it's heavily commented if you want to see how it works.

## Setup

Requires Python 3 and numpy. If your system Python doesn't have numpy
(or pip), use a virtual environment:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy
```

## Run

```bash
.venv/bin/python tictactoe_nn.py
```

(Or just `python3 tictactoe_nn.py` if numpy is already installed system-wide.)

The script first trains, printing its win rate against a random opponent
every 1000 games so you can watch it learn:

```
Training on 20000 self-play games ...
  games    eps  vs. random opponent (200 games, greedy)
   1000   0.95  win 80.0%   draw  4.5%   loss 15.5%
   5000   0.78  win 89.5%   draw  5.5%   loss  5.0%
  10000   0.55  win 94.0%   draw  3.0%   loss  3.0%
  20000   0.10  win 96.0%   draw  3.0%   loss  1.0%
Training finished in 3.1s
```

(For reference: a random player only wins ~44% as X / ~29% as O against
another random player — so it's clearly learning.)

## Play

After training you play against the net:

- Choose your side: `x` (you go first) or `o` (net goes first)
- Cells are numbered 1–9, left to right, top to bottom — type a number
  to place your mark:

```
 1 | 2 | 3
-----------
 4 | 5 | 6
-----------
 7 | 8 | 9
```

Fun fact: if the trained net plays against itself (both sides greedy),
the game ends in a draw — just like perfect tic-tac-toe play should.
