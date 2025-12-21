import numpy as np
import random
import pickle
import torch

class QLearningAgent:
    """
    Q-learning agent for dynamic inference in branchy networks.
    
    This agent learns when to exit early based on confidence scores.
    """
    def __init__(self, n_exits=2, n_confidence_bins=10, learning_rate=0.1, 
                 discount_factor=0.95, exploration_rate=0.5, 
                 exploration_decay=0.995, min_exploration_rate=0.01):
        self.n_exits = n_exits  # Number of early exits (excluding final)
        self.n_confidence_bins = n_confidence_bins  # Discretization of confidence
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = min_exploration_rate
        
        # Initialize Q-table: [exit_idx][confidence_bin][action]
        # Action 0: exit now, Action 1: continue to next exit
        self.q_table = [
            [[0.0, 0.5] for _ in range(n_confidence_bins)]  # Slight bias to continue
            for _ in range(n_exits)
        ]
        
        # Default confidence thresholds (will be learned)
        self._confidence_thresholds = [0.8, 0.9]  # One per exit
        
        # Track training progress
        self.training_steps = 0
    
    def get_state(self, exit_idx, confidence):
        """
        Convert exit index and confidence to a state representation.
        
        Args:
            exit_idx: Index of the current exit (0-based)
            confidence: Confidence score (0.0-1.0)
            
        Returns:
            Tuple of (exit_idx, confidence_bin)
        """
        # Discretize confidence into bins
        confidence_bin = min(int(confidence * self.n_confidence_bins), 
                            self.n_confidence_bins - 1)
        return (exit_idx, confidence_bin)
    
    def select_action(self, state):
        """
        Select action based on current state using epsilon-greedy policy.
        
        Args:
            state: Tuple of (exit_idx, confidence_bin)
            
        Returns:
            Action (0: exit now, 1: continue)
        """
        exit_idx, confidence_bin = state
        
        # Exploration: random action
        if random.random() < self.exploration_rate:
            return random.randint(0, 1)
        
        # Exploitation: best action from Q-table
        q_values = self.q_table[exit_idx][confidence_bin]
        return 0 if q_values[0] >= q_values[1] else 1
    
    def update(self, state, action, reward, next_state=None, done=False):
        """
        Update Q-table based on experience.
        
        Args:
            state: Current state (exit_idx, confidence_bin)
            action: Action taken (0: exit, 1: continue)
            reward: Reward received
            next_state: Next state (None if done)
            done: Whether episode is done
        """
        exit_idx, confidence_bin = state
        
        # Current Q-value
        current_q = self.q_table[exit_idx][confidence_bin][action]
        
        # Calculate target Q-value
        if done:
            # Terminal state
            target_q = reward
        else:
            # Non-terminal state
            next_exit_idx, next_confidence_bin = next_state
            next_max_q = max(self.q_table[next_exit_idx][next_confidence_bin])
            target_q = reward + self.discount_factor * next_max_q
        
        # Update Q-value
        self.q_table[exit_idx][confidence_bin][action] += \
            self.learning_rate * (target_q - current_q)
        
        # Decay exploration rate
        self.exploration_rate = max(
            self.min_exploration_rate,
            self.exploration_rate * self.exploration_decay
        )
        
        self.training_steps += 1
        
        # Update confidence thresholds periodically
        if self.training_steps % 100 == 0:
            self._update_confidence_thresholds()
    
    def _update_confidence_thresholds(self):
        """
        Update confidence thresholds based on learned Q-values.
        """
        thresholds = []
        
        for exit_idx in range(self.n_exits):
            # Find the confidence threshold where action switches from exit to continue
            threshold = 0.0
            for bin_idx in range(self.n_confidence_bins):
                q_exit = self.q_table[exit_idx][bin_idx][0]  # Q-value for exiting
                q_continue = self.q_table[exit_idx][bin_idx][1]  # Q-value for continuing
                
                if q_exit > q_continue:
                    # If exiting is better, update threshold
                    threshold = (bin_idx + 0.5) / self.n_confidence_bins
                    break
            
            thresholds.append(threshold)
        
        self._confidence_thresholds = thresholds
    
    def get_confidence_thresholds(self):
        """
        Get the current confidence thresholds for each exit.
        
        Returns:
            List of confidence thresholds
        """
        return self._confidence_thresholds
    
    def save(self, path):
        """
        Save agent state to file.
        
        Args:
            path: Path to save file
        """
        state = {
            'q_table': self.q_table,
            'exploration_rate': self.exploration_rate,
            'confidence_thresholds': self._confidence_thresholds,
            'training_steps': self.training_steps
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
    
    def load(self, path):
        """
        Load agent state from file.
        
        Args:
            path: Path to load file
        """
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        self.q_table = state['q_table']
        self.exploration_rate = state['exploration_rate']
        self._confidence_thresholds = state['confidence_thresholds']
        self.training_steps = state['training_steps']