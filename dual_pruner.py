"""
Dual-Pruner: A Unified Framework for Fine and Coarse Grained Model Pruning
Implementation based on the ICDCS'26 paper
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import copy


class PruningEnvironment:
    """
    Environment for model pruning that maintains global state
    """
    def __init__(self, model: nn.Module, device: torch.device, 
                 memory_constraint: float = 100.0,  # MB
                 flops_constraint: float = 1e9):    # FLOPs
        self.original_model = copy.deepcopy(model)
        self.model = model
        self.device = device
        self.memory_constraint = memory_constraint
        self.flops_constraint = flops_constraint
        
        # Initialize state components
        self.channel_state = []
        self.kernel_state = []
        self.neuron_states = {}
        self.synapse_states = {}
        
        self._initialize_states()
    
    def _initialize_states(self):
        """Initialize pruning states for all layers"""
        layer_idx = 0
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                # Channel state (output channels)
                self.channel_state.append(torch.ones(module.out_channels))
                # Kernel state
                self.kernel_state.append(torch.ones(module.out_channels))
                # Neuron state for this layer
                self.neuron_states[layer_idx] = torch.ones(module.out_channels)
                # Synapse state (weights)
                self.synapse_states[layer_idx] = torch.ones_like(module.weight.data)
                layer_idx += 1
            elif isinstance(module, nn.Linear):
                # Neuron state for FC layers
                self.neuron_states[layer_idx] = torch.ones(module.out_features)
                # Synapse state
                self.synapse_states[layer_idx] = torch.ones_like(module.weight.data)
                layer_idx += 1
    
    def get_global_state(self) -> Dict:
        """Get current global pruning state"""
        accuracy = self.evaluate_model()
        memory_usage = self.calculate_memory_usage()
        flops = self.calculate_flops()
        
        return {
            'channel_state': self.channel_state,
            'kernel_state': self.kernel_state,
            'neuron_states': self.neuron_states,
            'synapse_states': self.synapse_states,
            'accuracy': accuracy,
            'memory_usage': memory_usage,
            'flops': flops,
            'memory_constraint': self.memory_constraint,
            'flops_constraint': self.flops_constraint
        }
    
    def apply_joint_actions(self, actions: Dict):
        """Apply pruning actions from all agents"""
        # This will be implemented to actually prune the model
        pass
    
    def evaluate_model(self) -> float:
        """Evaluate current model accuracy"""
        # Placeholder - will be implemented with actual evaluation
        return 0.0
    
    def calculate_memory_usage(self) -> float:
        """Calculate model memory usage in MB"""
        total_params = sum(p.numel() for p in self.model.parameters())
        # Assuming float32 (4 bytes per parameter)
        memory_mb = (total_params * 4) / (1024 ** 2)
        return memory_mb
    
    def calculate_flops(self) -> float:
        """Calculate model FLOPs (simplified)"""
        total_flops = 0
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                # Simplified FLOPs calculation
                out_channels = module.out_channels
                kernel_size = module.kernel_size[0] * module.kernel_size[1]
                in_channels = module.in_channels
                # Approximate output spatial dimensions (this is simplified)
                flops = out_channels * kernel_size * in_channels
                total_flops += flops
            elif isinstance(module, nn.Linear):
                flops = module.in_features * module.out_features
                total_flops += flops
        return total_flops


class PruningAgent:
    """Base class for pruning agents"""
    def __init__(self, agent_id: str, state_dim: int, action_dim: int, 
                 learning_rate: float = 1e-3):
        self.agent_id = agent_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        
        # Simple Q-network (can be replaced with more sophisticated networks)
        self.q_network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Experience replay buffer
        self.memory = []
        self.max_memory_size = 10000
        
        # Epsilon-greedy parameters
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
    
    def select_action(self, state: torch.Tensor, training: bool = True) -> int:
        """Select action using epsilon-greedy policy"""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        else:
            with torch.no_grad():
                q_values = self.q_network(state)
                return q_values.argmax().item()
    
    def store_experience(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        if len(self.memory) >= self.max_memory_size:
            self.memory.pop(0)
        self.memory.append((state, action, reward, next_state, done))
    
    def update(self, batch_size: int = 32, gamma: float = 0.99):
        """Update Q-network using experience replay"""
        if len(self.memory) < batch_size:
            return
        
        # Sample batch
        batch = np.random.choice(len(self.memory), batch_size, replace=False)
        
        for idx in batch:
            state, action, reward, next_state, done = self.memory[idx]
            
            # Q-learning update
            q_values = self.q_network(state)
            next_q_values = self.q_network(next_state)
            
            target = reward
            if not done:
                target += gamma * next_q_values.max()
            
            loss = nn.MSELoss()(q_values[action], target)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class ChannelAgent(PruningAgent):
    """Agent for channel pruning (coarse-grained)"""
    def __init__(self, num_channels: int, learning_rate: float = 1e-3):
        # Action: keep or prune each channel (binary for each)
        # For simplicity, we'll use discrete actions representing pruning ratios
        action_dim = 11  # 0%, 10%, 20%, ..., 100% pruning
        super().__init__(f"ChannelAgent", state_dim=64, action_dim=action_dim, 
                        learning_rate=learning_rate)
        self.num_channels = num_channels
    
    def get_pruning_mask(self, action: int) -> torch.Tensor:
        """Convert action to pruning mask"""
        pruning_ratio = action / 10.0  # 0.0 to 1.0
        num_to_prune = int(self.num_channels * pruning_ratio)
        
        # Random pruning for now (can be importance-based)
        mask = torch.ones(self.num_channels)
        if num_to_prune > 0:
            prune_indices = np.random.choice(self.num_channels, num_to_prune, 
                                            replace=False)
            mask[prune_indices] = 0
        return mask


class KernelAgent(PruningAgent):
    """Agent for kernel pruning (coarse-grained)"""
    def __init__(self, num_kernels: int, learning_rate: float = 1e-3):
        action_dim = 11  # 0%, 10%, 20%, ..., 100% pruning
        super().__init__(f"KernelAgent", state_dim=64, action_dim=action_dim, 
                        learning_rate=learning_rate)
        self.num_kernels = num_kernels


class NeuronAgent(PruningAgent):
    """Agent for layer-wise neuron pruning (coarse-grained)"""
    def __init__(self, layer_id: int, num_neurons: int, learning_rate: float = 1e-3):
        action_dim = 11  # 0%, 10%, 20%, ..., 100% pruning
        super().__init__(f"NeuronAgent_Layer{layer_id}", state_dim=64, 
                        action_dim=action_dim, learning_rate=learning_rate)
        self.layer_id = layer_id
        self.num_neurons = num_neurons


class SynapseAgent(PruningAgent):
    """Agent for layer-wise synapse pruning (fine-grained)"""
    def __init__(self, layer_id: int, weight_shape: Tuple, learning_rate: float = 1e-3):
        action_dim = 11  # 0%, 10%, 20%, ..., 100% pruning
        super().__init__(f"SynapseAgent_Layer{layer_id}", state_dim=64, 
                        action_dim=action_dim, learning_rate=learning_rate)
        self.layer_id = layer_id
        self.weight_shape = weight_shape


class DualPruner:
    """
    Main Dual-Pruner framework coordinating coarse and fine-grained agents
    """
    def __init__(self, model: nn.Module, device: torch.device,
                 memory_constraint: float = 100.0,
                 flops_constraint: float = 1e9,
                 accuracy_threshold: float = 0.90,
                 alpha: float = 0.5, beta: float = 0.5):
        """
        Args:
            model: Neural network model to prune
            device: torch device
            memory_constraint: Memory constraint in MB
            flops_constraint: FLOPs constraint
            accuracy_threshold: Minimum acceptable accuracy (τ)
            alpha: Weight for accuracy in reward
            beta: Weight for fittable degree in reward
        """
        self.model = model
        self.device = device
        self.env = PruningEnvironment(model, device, memory_constraint, flops_constraint)
        self.accuracy_threshold = accuracy_threshold
        self.alpha = alpha
        self.beta = beta
        
        # Initialize agents
        self.coarse_agents = []
        self.fine_agents = []
        
        self._initialize_agents()
    
    def _initialize_agents(self):
        """Initialize all coarse and fine-grained agents"""
        layer_idx = 0
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                # Neuron agent for this conv layer
                neuron_agent = NeuronAgent(layer_idx, module.out_channels)
                self.coarse_agents.append(neuron_agent)
                
                # Synapse agent for this conv layer
                synapse_agent = SynapseAgent(layer_idx, module.weight.shape)
                self.fine_agents.append(synapse_agent)
                
                layer_idx += 1
            elif isinstance(module, nn.Linear):
                # Neuron agent for FC layer
                neuron_agent = NeuronAgent(layer_idx, module.out_features)
                self.coarse_agents.append(neuron_agent)
                
                # Synapse agent for FC layer
                synapse_agent = SynapseAgent(layer_idx, module.weight.shape)
                self.fine_agents.append(synapse_agent)
                
                layer_idx += 1
    
    def calculate_reward(self, accuracy: float, memory_usage: float, 
                        flops: float) -> float:
        """
        Calculate global reward based on Equation (1) from the paper
        
        R = α·N(A') + β·N(R - h(M')), if A' ≥ τ and M' ≤ R
            -N(A'), if A' < τ
        """
        if accuracy >= self.accuracy_threshold:
            # Positive reward case
            normalized_accuracy = accuracy  # Already in [0, 1]
            
            # Fittable degree
            memory_fit = max(0, (self.env.memory_constraint - memory_usage) / 
                           self.env.memory_constraint)
            flops_fit = max(0, (self.env.flops_constraint - flops) / 
                          self.env.flops_constraint)
            fittable_degree = (memory_fit + flops_fit) / 2
            
            reward = self.alpha * normalized_accuracy + self.beta * fittable_degree
        else:
            # Negative reward case
            reward = -accuracy
        
        return reward
    
    def get_state_representation(self, global_state: Dict) -> torch.Tensor:
        """Convert global state to tensor representation"""
        # Simplified state representation
        state_features = [
            global_state['accuracy'],
            global_state['memory_usage'] / global_state['memory_constraint'],
            global_state['flops'] / global_state['flops_constraint'],
            len(self.coarse_agents) / 10.0,  # Normalized layer count
        ]
        return torch.tensor(state_features, dtype=torch.float32)
    
    def train(self, train_loader, val_loader, num_episodes: int = 100,
              max_steps_per_episode: int = 20):
        """
        Train the Dual-Pruner using multi-agent reinforcement learning
        """
        best_reward = -float('inf')
        best_model = None
        
        for episode in range(num_episodes):
            print(f"\n{'='*50}")
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"{'='*50}")
            
            # Reset environment
            self.env.model = copy.deepcopy(self.env.original_model)
            total_reward = 0
            
            for step in range(max_steps_per_episode):
                # Get global state
                global_state = self.env.get_global_state()
                state_tensor = self.get_state_representation(global_state)
                
                # Collect actions from all agents
                coarse_actions = []
                for agent in self.coarse_agents:
                    action = agent.select_action(state_tensor)
                    coarse_actions.append(action)
                
                fine_actions = []
                for agent in self.fine_agents:
                    action = agent.select_action(state_tensor)
                    fine_actions.append(action)
                
                # Apply joint actions (pruning)
                self._apply_pruning_actions(coarse_actions, fine_actions)
                
                # Fine-tune pruned model
                self._fine_tune_model(train_loader, epochs=1)
                
                # Evaluate pruned model
                accuracy = self._evaluate_model(val_loader)
                memory_usage = self.env.calculate_memory_usage()
                flops = self.env.calculate_flops()
                
                # Calculate reward
                reward = self.calculate_reward(accuracy, memory_usage, flops)
                total_reward += reward
                
                # Get next state
                next_global_state = self.env.get_global_state()
                next_state_tensor = self.get_state_representation(next_global_state)
                
                # Store experience and update all agents
                done = (step == max_steps_per_episode - 1)
                for agent in self.coarse_agents + self.fine_agents:
                    agent.store_experience(state_tensor, 0, reward, 
                                         next_state_tensor, done)
                    agent.update(batch_size=16)
                
                print(f"  Step {step + 1}: Acc={accuracy:.4f}, "
                      f"Memory={memory_usage:.2f}MB, "
                      f"FLOPs={flops:.2e}, Reward={reward:.4f}")
                
                # Early stopping if accuracy drops too much
                if accuracy < self.accuracy_threshold * 0.8:
                    print(f"  Early stopping due to low accuracy")
                    break
            
            print(f"\nEpisode {episode + 1} Total Reward: {total_reward:.4f}")
            
            # Save best model
            if total_reward > best_reward:
                best_reward = total_reward
                best_model = copy.deepcopy(self.env.model)
                print(f"  New best model saved! Reward: {best_reward:.4f}")
        
        return best_model
    
    def _apply_pruning_actions(self, coarse_actions: List[int], 
                               fine_actions: List[int]):
        """Apply pruning based on agent actions"""
        layer_idx = 0
        for name, module in self.env.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if layer_idx < len(coarse_actions):
                    # Apply coarse-grained pruning (structured)
                    pruning_ratio = coarse_actions[layer_idx] / 10.0
                    self._prune_structured(module, pruning_ratio)
                
                if layer_idx < len(fine_actions):
                    # Apply fine-grained pruning (unstructured)
                    pruning_ratio = fine_actions[layer_idx] / 10.0
                    self._prune_unstructured(module, pruning_ratio)
                
                layer_idx += 1
    
    def _prune_structured(self, module: nn.Module, pruning_ratio: float):
        """Apply structured pruning to a layer"""
        if isinstance(module, nn.Conv2d):
            # Prune output channels based on L1 norm
            num_channels = module.out_channels
            num_to_prune = int(num_channels * pruning_ratio)
            
            if num_to_prune > 0 and num_to_prune < num_channels:
                # Calculate importance (L1 norm of each filter)
                importance = torch.norm(module.weight.data.view(num_channels, -1), 
                                      p=1, dim=1)
                # Get indices of least important channels
                _, indices = torch.topk(importance, num_to_prune, largest=False)
                # Zero out those channels
                module.weight.data[indices] = 0
                if module.bias is not None:
                    module.bias.data[indices] = 0
        
        elif isinstance(module, nn.Linear):
            # Prune output neurons
            num_neurons = module.out_features
            num_to_prune = int(num_neurons * pruning_ratio)
            
            if num_to_prune > 0 and num_to_prune < num_neurons:
                importance = torch.norm(module.weight.data, p=1, dim=1)
                _, indices = torch.topk(importance, num_to_prune, largest=False)
                module.weight.data[indices] = 0
                if module.bias is not None:
                    module.bias.data[indices] = 0
    
    def _prune_unstructured(self, module: nn.Module, pruning_ratio: float):
        """Apply unstructured pruning to a layer"""
        if pruning_ratio > 0:
            # Magnitude-based pruning
            weight_abs = torch.abs(module.weight.data)
            num_to_prune = int(weight_abs.numel() * pruning_ratio)
            
            if num_to_prune > 0:
                threshold = torch.topk(weight_abs.flatten(), num_to_prune, 
                                      largest=False)[0][-1]
                mask = weight_abs > threshold
                module.weight.data *= mask.float()
    
    def _fine_tune_model(self, train_loader, epochs: int = 1):
        """Fine-tune the pruned model"""
        self.env.model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(self.env.model.parameters(), lr=0.001, 
                                   momentum=0.9, weight_decay=5e-4)
        
        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = self.env.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                if batch_idx >= 10:  # Quick fine-tuning
                    break
    
    def _evaluate_model(self, val_loader) -> float:
        """Evaluate model accuracy"""
        self.env.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                data, target = data.to(self.device), target.to(self.device)
                output = self.env.model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                if batch_idx >= 20:  # Quick evaluation
                    break
        
        accuracy = correct / total if total > 0 else 0.0
        return accuracy


def print_model_info(model: nn.Module):
    """Print model size and parameter information"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    memory_mb = (total_params * 4) / (1024 ** 2)
    
    print(f"\nModel Information:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Estimated memory: {memory_mb:.2f} MB")
    print(f"  Sparsity: {(1 - torch.count_nonzero(torch.cat([p.flatten() for p in model.parameters()])).item() / total_params) * 100:.2f}%")
