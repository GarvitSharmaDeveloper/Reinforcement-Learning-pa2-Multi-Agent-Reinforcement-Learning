# Checkers 6x6 Environment

## Environment Details
This is a custom PettingZoo AEC environment representing a 6x6 version of standard Checkers.

### Observation Space
The observation is a `Dict` space holding:
- `observation`: A `Box(low=0, high=1, shape=(6, 6, 4), dtype=np.int8)` space providing a 4-channel image 
  representing the current agent's normal pieces, current agent's kings, opponent's normal pieces, 
  and opponent's kings respectively.
- `action_mask`: A `Box(low=0, high=1, shape=(144,), dtype=np.int8)` space marking the legality of actions. 1 means legal, 0 means illegal.

### Action Space
The action space is a `Discrete(144)` space. 
An action index uniquely encodes the combination of a starting board square `(row, col)` and the movement direction `(NW, NE, SW, SE)`. 
Specifically, the encoding formula is: `action = (row * 6 + col) * 4 + direction`, where `direction` maps to:
- 0: North-West
- 1: North-East
- 2: South-West
- 3: South-East

### Rewards
- **Win**: `+1` overall cumulative reward for the winner upon checkmate or blocking the enemy.
- **Loss**: `-1` overall cumulative reward for the loser at the end of the game.
- **Jumps**: `0.0` intermediate step rewards. The environment utilizes a strictly sparse, terminal-only reward structure to enforce learning absolute victory conditions rather than prioritizing greedy immediate captures.

### Rules & Terminations
- **Board Configuration:** 6 pieces per player setup on the dark squares of the 6x6 board's extrema. Player 0 moves 'Down' (increasing row index) and Player 1 moves 'Up' (decreasing row index).
- **Movement:** Standard Checkers diagonal movement strictly applies.
- **Piece Promotion:** Standard rank completion immediately promotes pieces into kings which are uniquely equipped to move backwards.
- **Mandatory Jump Logic:** Per standard Checkers rules, any available jump *must* be chosen. Multiple chained jumps are autonomously handled while isolating turns respectively.
- **Terminations:** A game concludes (and both agents `terminate`) when an active agent runs out of standard pieces, or when their `action_mask` falls strictly zeros meaning no legal move sequence is natively available. A hard cutoff limits steps at 400 where games will `truncate` as a draw to mitigate cyclic looping policies.
