import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import namedtuple, deque
import random
import copy
import logging
import time
import os
DEVICE = torch.device("cpu")

class Actor(nn.Module):
    def __init__(self, state_size, action_size, hidden_sizes):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_sizes[0])
        self.fc2 = nn.Linear(hidden_sizes[0], hidden_sizes[1])
        self.fc3 = nn.Linear(hidden_sizes[1], action_size)

    def forward(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if state.size(1) != self.fc1.in_features:
            temp_state = torch.zeros(state.size(0), self.fc1.in_features).to(state.device)
            copy_len = min(state.size(1), self.fc1.in_features)
            temp_state[:, :copy_len] = state[:, :copy_len]
            state = temp_state

        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.tanh(x) 
        return x  

class Critic(nn.Module):
    def __init__(self, state_size, action_size, hidden_sizes):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_size + action_size, hidden_sizes[0])
        self.fc2 = nn.Linear(hidden_sizes[0], hidden_sizes[1])
        self.fc3 = nn.Linear(hidden_sizes[1], 1)

    def forward(self, state, action):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
        expected_input_size = self.fc1.in_features
        current_input_size = state.size(1) + action.size(1)

        if current_input_size != expected_input_size:
            combined_input = torch.cat((state, action), dim=1)
            temp_input = torch.zeros(combined_input.size(0), expected_input_size).to(combined_input.device)
            copy_len = min(current_input_size, expected_input_size)
            temp_input[:, :copy_len] = combined_input[:, :copy_len]
            x = temp_input
        else:
            x = torch.cat((state, action), dim=1) 

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
    
class DDPGAgent:
    def __init__(self, state_size, action_size, hidden_sizes, actor_learning_rate, critic_learning_rate, gamma, tau):
        self.actor = Actor(state_size, action_size, hidden_sizes).to(DEVICE)
        self.critic = Critic(state_size, action_size, hidden_sizes).to(DEVICE)
        self.target_actor = copy.deepcopy(self.actor).to(DEVICE)
        self.target_critic = copy.deepcopy(self.critic).to(DEVICE)
        self.state_size = state_size
        self.action_size = action_size

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_learning_rate)

        self.gamma = gamma
        self.tau = tau
        self.memory = deque(maxlen=10000)
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])

    def step(self, state, action, reward, next_state, done):
        exp = self.experience(state, action, reward, next_state, done)
        self.memory.append(exp)

    def learn(self, batch_size):
        # logging.info("start learning")
        learn_start = time.time()
        for epoch in range(2): 
            experiences = random.sample(self.memory, k=batch_size)
            states = torch.vstack([e.state for e in experiences if e is not None])
            actions = torch.from_numpy(np.vstack([e.action for e in experiences if e is not None])).float()
            rewards = torch.from_numpy(np.vstack([e.reward for e in experiences if e is not None])).float()
            next_states = torch.vstack([e.next_state for e in experiences if e is not None])
            dones = torch.from_numpy(np.vstack([e.done for e in experiences if e is not None]).astype(np.uint8)).float()

            next_actions = self.target_actor(next_states)
            Q_targets_next = self.target_critic(next_states, next_actions)
            Q_targets = rewards + (self.gamma * Q_targets_next * (1 - dones))
            Q_expected = self.critic(states, actions)
            critic_loss = F.mse_loss(Q_expected, Q_targets)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            actions_pred = self.actor(states)
            actor_loss = -self.critic(states, actions_pred).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            self.soft_update(self.critic, self.target_critic)
            self.soft_update(self.actor, self.target_actor)
        torch.cuda.synchronize()
        learn_stop = time.time()
        learn_time = learn_stop - learn_start
        # logging.info("Finish learning {}".format(learn_time))

    def soft_update(self, local_model, target_model):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1.0 - self.tau) * target_param.data)

class OUNoise:
    def __init__(self, size, mu=0.0, theta=0.15, sigma=0.2):
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset(self):
        self.state = copy.copy(self.mu)

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(len(x))
        self.state = x + dx
        return self.state
    
def softmax(x):
    e_x = np.exp(x - np.max(x)) 
    return e_x / e_x.sum(axis=0)

def is_last_three_descending(lst):
    if len(lst) < 3:
        return False 
    last_three = lst[-3:]
    return last_three[0] > last_three[1] > last_three[2]

def ddpg_train(
        agent,
        env,
        n_episodes=100,
        max_t=400,
        batch_size=64,
        run_inference=False,
        convergence_threshold=0.05
    ):
    scores = []
    noise  = OUNoise(agent.action_size)
    convergence_window = 10 

    for i_episode in range(1, n_episodes + 1):
        noise.reset()                                
        state = env.reset().to(DEVICE)
        if state.dim() == 1:
            state = state.unsqueeze(0)
        score = 0
        for t in range(max_t):
            # ---------- actor forward ----------
            action_tensor = agent.actor(state).detach().cpu()
            if action_tensor.dim() > 1:
                action_tensor = action_tensor.squeeze(0)
            action_raw = action_tensor.numpy()
            action     = softmax(action_raw + noise.sample()).flatten()
            next_state_np, reward, done, _ = env.step(action)
            next_state = next_state_np.to(DEVICE)
            if next_state.dim() == 1:
                next_state = next_state.unsqueeze(0)
            agent.step(state, action_raw, reward, next_state, done)
            if len(agent.memory) > batch_size:
                agent.learn(batch_size)

            state, score = next_state, score + reward
            if done: break

        scores.append(score)
        logging.info(f'Episode {i_episode:3d}  Score {score:.2f}')

        if len(scores) >= convergence_window:
            recent_scores = scores[-convergence_window:]
            avg_score = np.mean(recent_scores)
            score_std = np.std(recent_scores)
            variation = score_std / (abs(avg_score) + 1e-6)
            
            logging.info(f"Performance stability: variation={variation:.4f}, avg={avg_score:.4f}, std={score_std:.4f}")
            if variation < convergence_threshold and i_episode > convergence_window * 2:
                logging.info(f"Training converged (variation={variation:.4f} < {convergence_threshold}), switching to inference mode")
                os.makedirs('./ckpt', exist_ok=True)
                torch.save(agent.actor.state_dict(), './ckpt/ddpg_actor.pth')
                torch.save(agent.critic.state_dict(), './ckpt/ddpg_critic.pth')
                return "switch_to_inference"

        if is_last_three_descending(scores): break
        if i_episode % 10 == 0:
            os.makedirs('./ckpt', exist_ok=True)
            torch.save(agent.actor.state_dict(), './ckpt/ddpg_actor.pth')
            torch.save(agent.critic.state_dict(), './ckpt/ddpg_critic.pth')
            logging.info(f'Episode {i_episode}: Model saved')

    os.makedirs('./ckpt', exist_ok=True)
    torch.save(agent.actor.state_dict(),  './ckpt/ddpg_actor.pth')
    torch.save(agent.critic.state_dict(), './ckpt/ddpg_critic.pth')
    logging.info('DDPG training completed, model saved')

    if run_inference:                
        ddpg_inference(agent, env)

    return scores

def ddpg_inference(agent, env, n_runs=10, online_learning=True, batch_size=64, update_frequency=5, performance_threshold=-0.2):

    state = env.reset().to(DEVICE)
    if state.dim() == 1:
        state = state.unsqueeze(0)
    step_count = 0
    save_interval = 100  
    
    reward_history = []
    performance_window_size = 50 
    
    while True:
        action_tensor = agent.actor(state).detach().cpu()
        if action_tensor.dim() > 1:
            action_tensor = action_tensor.squeeze(0)
        action_raw = action_tensor.numpy()
        action = softmax(action_raw).flatten()
        
        # Execute action
        next_state_np, reward, done, _ = env.step(action)
        next_state = next_state_np.to(DEVICE)
        if next_state.dim() == 1:
            next_state = next_state.unsqueeze(0)
        
        reward_history.append(reward)
        if len(reward_history) > performance_window_size:
            reward_history.pop(0)
        
        if online_learning:
            agent.step(state, action_raw, reward, next_state, done)
            step_count += 1
            if step_count % update_frequency == 0 and len(agent.memory) > batch_size:
                logging.info(f"Online learning update, steps: {step_count}")
                agent.learn(batch_size)
            if step_count % save_interval == 0:
                os.makedirs('./ckpt', exist_ok=True)
                torch.save(agent.actor.state_dict(), './ckpt/ddpg_actor_online.pth')
                logging.info(f"Online learning model saved, steps: {step_count}")
                
                if len(reward_history) >= performance_window_size:
                    half_window = performance_window_size // 2
                    recent_avg = np.mean(reward_history[-half_window:])
                    previous_avg = np.mean(reward_history[:-half_window])
                    performance_change = (recent_avg - previous_avg) / (abs(previous_avg) + 1e-6)
                    
                    logging.info(f"Performance change: {performance_change:.4f}, recent avg: {recent_avg:.4f}, previous avg: {previous_avg:.4f}")
                    
                    if performance_change < performance_threshold:
                        logging.info(f"Performance degradation detected ({performance_change:.4f} < {performance_threshold}), switching to training mode")
                        return "switch_to_train"
        
        state = next_state
        
        if done:
            state_np = env.reset()
            state = torch.tensor(state_np, dtype=torch.float32).to(DEVICE)