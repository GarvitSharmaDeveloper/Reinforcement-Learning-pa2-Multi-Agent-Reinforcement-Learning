import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class CheckersActorCritic(nn.Module):
    def __init__(self, num_actions=144):
        """
        Actor-Critic architecture for 6x6 Checkers environment.
        Uses a shared CNN base with separate heads for policy (actor) and value (critic).
        """
        super(CheckersActorCritic, self).__init__()
        
        self.conv1 = nn.Conv2d(4, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        self.fc1 = nn.Linear(64 * 6 * 6, 256)
        
        self.actor = nn.Linear(256, num_actions)
        self.critic = nn.Linear(256, 1)

    def forward(self, x):
        """
        Input x: Tensor of shape (Batch, 6, 6, 4)
        """
        x = x.permute(0, 3, 1, 2)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        
        logits = self.actor(x)
        value = self.critic(x)
        
        return logits, value

    def get_action_and_value(self, obs, action_mask):
        """
        Samples an action for a single observation using the masked policy.
        """
        if not isinstance(obs, torch.Tensor):
            obs = torch.tensor(obs, dtype=torch.float32)
        if not isinstance(action_mask, torch.Tensor):
            action_mask = torch.tensor(action_mask, dtype=torch.bool)
            
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)
            
        logits, value = self.forward(obs)
        logits = logits.squeeze(0)
        
        # Mask invalid actions
        logits = torch.where(action_mask, logits, torch.tensor(-1e9).to(logits.device))
        
        probs = F.softmax(logits, dim=0)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        
        return action.item(), value.squeeze(0), dist.log_prob(action)
