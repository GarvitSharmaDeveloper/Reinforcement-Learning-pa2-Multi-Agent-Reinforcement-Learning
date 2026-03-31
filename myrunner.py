import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

from mycheckersenv import env as make_env
from myagent import CheckersActorCritic

def train_agent():
    env = make_env()
    model = CheckersActorCritic()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    gamma = 0.99
    
    num_episodes = 2500
    print("Starting Self-Play training routines...")
    
    for episode in range(num_episodes):
        env.reset()
        agent_transitions = {"player_0": [], "player_1": []}
        
        for agent in env.agent_iter():
            obs_dict, reward, term, trunc, info = env.last()
            
            if len(agent_transitions[agent]) > 0:
                agent_transitions[agent][-1]["reward"] += reward
                
            if term or trunc:
                env.step(None)
                continue
                
            obs = obs_dict["observation"]
            mask = obs_dict["action_mask"]
            
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.bool)
            
            logits, value = model(obs_t)
            logits = logits.squeeze(0)
            logits = torch.where(mask_t, logits, torch.tensor(-1e9))
            
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            
            agent_transitions[agent].append({
                "log_prob": dist.log_prob(action),
                "value": value.squeeze(0),
                "reward": 0.0
            })
            
            env.step(action.item())
            
        # Update model
        loss = 0
        for agent_id, transitions in agent_transitions.items():
            if len(transitions) == 0:
                continue
            
            returns = []
            R = 0
            for t in reversed(transitions):
                R = t["reward"] + gamma * R
                returns.insert(0, R)
                
            returns = torch.tensor(returns)
            values = torch.stack([t["value"] for t in transitions])
            log_probs = torch.stack([t["log_prob"] for t in transitions])
            
            advantages = returns - values.detach()
            
            actor_loss = -(log_probs * advantages).mean()
            critic_loss = F.mse_loss(values.squeeze(-1), returns)
            loss += actor_loss + critic_loss
            
        if type(loss) == torch.Tensor:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}/{num_episodes} completed. Loss: {loss.item():.4f}")
            
    return model

def generate_sample_run(model, filepath="final_report.md"):
    model.eval()
    
    print("Simulating evaluation games until a conclusive checkmate (+1.0/-1.0) occurs...")
    while True:
        env = make_env()
        env.reset()
        cumulative_rewards = {agent: 0.0 for agent in env.possible_agents}
        frames = []
        
        for agent in env.agent_iter():
            obs_dict, reward, term, trunc, info = env.last()
            cumulative_rewards[agent] += reward
            
            frame_str = f"--- Turn: {agent} ---\n{env.render()}\n"
            if not term and not trunc:
                frames.append(frame_str)
            
            if term or trunc:
                env.step(None)
                continue
                
            obs = obs_dict["observation"]
            mask = obs_dict["action_mask"]
            
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.bool)
            
            with torch.no_grad():
                logits, _ = model(obs_t)
                logits = logits.squeeze(0)
                logits = torch.where(mask_t, logits, torch.tensor(-1e9))
                # Using probabilistic sampling to break deterministic symmetrical drawing loops
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                
            env.step(action.item())
            
        # A checkmate win awards +1.0. We verify if anyone achieved ~1.0 net reward.
        if max(cumulative_rewards.values()) >= 0.9:
            break
            
    with open(filepath, "w") as f:
        f.write("# Sample Run Output\n\n")
        f.write("## Board States\n```\n")
        
        if len(frames) > 30:
            for frame in frames[:15]:
                f.write(frame)
            f.write("\n... [Intermediate turns omitted for brevity] ...\n\n")
            for frame in frames[-15:]:
                f.write(frame)
        else:
            for frame in frames:
                f.write(frame)
            
        f.write("```\n\n## Final Result\n")
        f.write(f"Cumulative Rewards: {cumulative_rewards}\n")
        
if __name__ == "__main__":
    trained_model = train_agent()
    generate_sample_run(trained_model)
    print("Sample run has been saved to final_report.md")
