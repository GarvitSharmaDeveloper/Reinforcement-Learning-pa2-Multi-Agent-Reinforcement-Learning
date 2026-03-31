import functools
import numpy as np
from gymnasium.spaces import Box, Dict, Discrete
from pettingzoo import AECEnv
from pettingzoo.utils import wrappers
from pettingzoo.utils.agent_selector import agent_selector

EMPTY = 0
P0_NORMAL = 1
P0_KING = 2
P1_NORMAL = -1
P1_KING = -2

def env(**kwargs):
    _env = raw_env(**kwargs)
    _env = wrappers.TerminateIllegalWrapper(_env, illegal_reward=-1)
    _env = wrappers.AssertOutOfBoundsWrapper(_env)
    _env = wrappers.OrderEnforcingWrapper(_env)
    return _env

class raw_env(AECEnv):
    metadata = {
        "render_modes": ["ansi", "human"],
        "name": "checkers_6x6_v0",
        "is_parallelizable": False
    }

    def __init__(self, render_mode="ansi"):
        super().__init__()
        self.render_mode = render_mode
        self.agents = ["player_0", "player_1"]
        self.possible_agents = self.agents[:]
        
        # Action space: 144 discrete actions.
        # Action index = (row * 6 + col) * 4 + direction
        # where direction is 0: NW, 1: NE, 2: SW, 3: SE
        self.action_spaces = {agent: Discrete(144) for agent in self.agents}
        
        # Observation space: 6x6 grid with 4 channels
        # channels: own_pieces, own_kings, enemy_pieces, enemy_kings
        self.observation_spaces = {
            agent: Dict(
                {
                    "observation": Box(low=0, high=1, shape=(6, 6, 4), dtype=np.int8),
                    "action_mask": Box(low=0, high=1, shape=(144,), dtype=np.int8),
                }
            )
            for agent in self.agents
        }

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        
        self.board = np.zeros((6, 6), dtype=np.int8)
        
        # Player 0 starts at top (rows 0, 1), moves down towards 5
        for r in range(2):
            for c in range(6):
                if (r + c) % 2 == 1:
                    self.board[r, c] = P0_NORMAL
                    
        # Player 1 starts at bottom (rows 4, 5), moves up towards 0
        for r in range(4, 6):
            for c in range(6):
                if (r + c) % 2 == 1:
                    self.board[r, c] = P1_NORMAL
                    
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()
        self.must_jump_piece = None
        self.steps = 0

    def observe(self, agent):
        board = self.board
        obs = np.zeros((6, 6, 4), dtype=np.int8)
        if agent == "player_0":
            obs[:, :, 0] = (board == P0_NORMAL)
            obs[:, :, 1] = (board == P0_KING)
            obs[:, :, 2] = (board == P1_NORMAL)
            obs[:, :, 3] = (board == P1_KING)
        else:
            obs[:, :, 0] = (board == P1_NORMAL)
            obs[:, :, 1] = (board == P1_KING)
            obs[:, :, 2] = (board == P0_NORMAL)
            obs[:, :, 3] = (board == P0_KING)
            
        mask = np.zeros(144, dtype=np.int8)
        # We only return valid action mask for the active agent if the game isn't over.
        if agent == self.agent_selection and not (self.terminations[agent] or self.truncations[agent]):
            valid_moves = self._get_valid_moves(agent)
            for (sr, sc, d) in valid_moves:
                idx = (sr * 6 + sc) * 4 + d
                mask[idx] = 1
                
        return {"observation": obs, "action_mask": mask}

    def _get_valid_moves(self, agent):
        valid_moves = []
        jumps = []
        board = self.board
        
        cand_pieces = []
        if self.must_jump_piece is not None:
            cand_pieces.append(self.must_jump_piece)
        else:
            for r in range(6):
                for c in range(6):
                    val = board[r, c]
                    if agent == "player_0" and val in [P0_NORMAL, P0_KING]:
                        cand_pieces.append((r, c))
                    elif agent == "player_1" and val in [P1_NORMAL, P1_KING]:
                        cand_pieces.append((r, c))
                        
        for (r, c) in cand_pieces:
            val = board[r, c]
            is_king = (abs(val) == 2)
            
            dirs = []
            if agent == "player_0":
                dirs.extend([2, 3]) # Forward is down (SW, SE)
                if is_king: dirs.extend([0, 1]) # Backward is up (NW, NE)
            else:
                dirs.extend([0, 1]) # Forward is up (NW, NE)
                if is_king: dirs.extend([2, 3]) # Backward is down (SW, SE)
                
            for d in dirs:
                dr, dc = [(-1, -1), (-1, 1), (1, -1), (1, 1)][d]
                nr, nc = r + dr, c + dc
                if 0 <= nr < 6 and 0 <= nc < 6:
                    target_val = board[nr, nc]
                    if target_val == EMPTY:
                        if self.must_jump_piece is None: # Can't do simple move if forced to jump
                            valid_moves.append((r, c, d))
                    elif (agent == "player_0" and target_val < 0) or (agent == "player_1" and target_val > 0):
                        jr, jc = nr + dr, nc + dc
                        if 0 <= jr < 6 and 0 <= jc < 6 and board[jr, jc] == EMPTY:
                            jumps.append((r, c, d))
                            
        if len(jumps) > 0:
            return jumps
        return valid_moves

    def step(self, action):
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            self._was_dead_step(action)
            return

        agent = self.agent_selection
        opponent = self.agents[1] if agent == self.agents[0] else self.agents[0]
        
        self._cumulative_rewards[agent] = 0
        self._clear_rewards()
        self.steps += 1
        
        # Max steps to prevent infinite loop (draw)
        if self.steps > 400:
            self.truncations[agent] = True
            self.truncations[opponent] = True
            self._accumulate_rewards()
            self.agent_selection = opponent
            return

        valid_moves = self._get_valid_moves(agent)
        
        sr = action // 24
        sc = (action % 24) // 4
        d = action % 4
        
        if (sr, sc, d) not in valid_moves:
            self.terminations[agent] = True
            self.terminations[opponent] = True
            self.rewards[agent] = -1.0
            self.rewards[opponent] = 1.0
            self._accumulate_rewards()
            self.agent_selection = opponent
            return
            
        dr, dc = [(-1, -1), (-1, 1), (1, -1), (1, 1)][d]
        nr, nc = sr + dr, sc + dc
        piece = self.board[sr, sc]
        
        is_jump = (self.board[nr, nc] != EMPTY)
        if is_jump:
            self.board[nr, nc] = EMPTY
            nr, nc = nr + dr, nc + dc
            # Removing intermittent jump rewards so the final total is strictly driven by the +1.0 terminal win 
            self.rewards[agent] = 0.0
            self.rewards[opponent] = 0.0
            
        self.board[sr, sc] = EMPTY
        self.board[nr, nc] = piece
        
        promoted = False
        if agent == "player_0" and piece == P0_NORMAL and nr == 5:
            self.board[nr, nc] = P0_KING
            promoted = True
        elif agent == "player_1" and piece == P1_NORMAL and nr == 0:
            self.board[nr, nc] = P1_KING
            promoted = True
            
        continue_turn = False
        if is_jump and not promoted:
            self.must_jump_piece = (nr, nc)
            if len(self._get_valid_moves(agent)) > 0:
                continue_turn = True
            
        if not continue_turn:
            self.must_jump_piece = None
            self.agent_selection = opponent
            
        # Check if next agent has moves
        next_agent = self.agent_selection
        if not continue_turn and len(self._get_valid_moves(next_agent)) == 0:
            self.terminations[next_agent] = True
            self.terminations[agent] = True
            self.rewards[next_agent] = -1.0
            self.rewards[agent] = 1.0
            
        self._accumulate_rewards()

    def render(self):
        if self.render_mode is None:
            return

        chars = {EMPTY: '.', P0_NORMAL: 'r', P0_KING: 'R', P1_NORMAL: 'b', P1_KING: 'B'}
        res = "  0 1 2 3 4 5\n"
        for r in range(6):
            res += f"{r} "
            for c in range(6):
                res += chars[self.board[r, c]] + " "
            res += "\n"
            
        if self.render_mode == "human":
            print(res)
        return res
