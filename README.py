# README.py
# This script prints out the environment documentation required directly inside standard out.

if __name__ == "__main__":
    documentation = """
# Checkers 6x6 Environment

## Environment Details
This is a custom PettingZoo AEC environment representing a 6x6 version of standard Checkers.

### Observation Space
The observation is a `Dict` space holding:
- `observation`: A `Box(low=0, high=1, shape=(6, 6, 4), dtype=np.int8)` space providing a 4-channel image 
  representing the current agent's normal pieces, kings, opponent's normal pieces, and opponent's kings respectively.
- `action_mask`: A `Box(low=0, high=1, shape=(144,), dtype=np.int8)` space marking the legality of actions.

### Action Space
The action space is a `Discrete(144)` space. 
An action index uniquely encodes the combination of a starting board square `(row, col)` and the movement direction `(NW, NE, SW, SE)`. 
Encoding formula: `action = (row * 6 + col) * 4 + direction`, where `direction` maps to 0(NW), 1(NE), 2(SW), 3(SE).

### Rewards
- **Win/Loss**: `+1` overall cumulative reward for the winner, `-1` for the loser.
- **Jumps/Steps**: `0` intermediate rewards. The environment assigns a purely sparse, delayed payout exclusively for absolute terminal checkmates.

### Rules & Terminations
- 6 pieces per player setup on the dark squares of the 6x6 board's extrema. 
- Standard Checkers diagonal movement and Mandatory Jump constraints strictly apply.
- Terminations conditionally depend on active `action_mask` emptiness or loss of available board units.
    """
    print(documentation)
