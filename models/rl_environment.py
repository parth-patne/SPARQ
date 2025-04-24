import numpy as np
import torch
import random
import pickle

class QLearningAgent:
    """Q-learning agent for early exit decisions based on confidence thresholds."""
    def __init__(self, n_exits=2, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.1):
        self.n_exits = n_exits  # Number of early exits (not counting final)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.epsilon_decay = 0.995  # Added epsilon decay
        self.epsilon_min = 0.01     # Minimum epsilon value
        
        # Initialize Q-table: state = (exit_idx, confidence_bin), action = (exit, continue)
        # exit_idx: 0 to n_exits-1
        # confidence_bin: 0 to 9 (discretized confidence from 0.0-1.0)
        # action: 0 = exit, 1 = continue
        self.n_confidence_bins = 10
        self.q_table = {}
        self._initialize_q_table()
        
        print("Q-learning agent initialized with confidence-based values")
    
    def _initialize_q_table(self):
        """Initialize Q-table with values that encourage early exits for high confidence."""
        for exit_idx in range(self.n_exits):
            for conf_bin in range(self.n_confidence_bins):
                state = (exit_idx, conf_bin)
                self.q_table[state] = [0.0, 0.0]  # [exit_value, continue_value]
                
                # For high confidence (bins 7-9), favor exiting
                if conf_bin >= 7:
                    self.q_table[state][0] = 1.0  # Exit
                    self.q_table[state][1] = 0.2  # Continue
                # For medium confidence (bins 4-6), be neutral
                elif conf_bin >= 4:
                    self.q_table[state][0] = 0.5  # Exit
                    self.q_table[state][1] = 0.5  # Continue
                # For low confidence (bins 0-3), favor continuing
                else:
                    self.q_table[state][0] = 0.2  # Exit
                    self.q_table[state][1] = 1.0  # Continue
    
    def get_state(self, exit_idx, confidence):
        """Convert exit index and confidence to a state tuple."""
        conf_bin = min(int(confidence * self.n_confidence_bins), self.n_confidence_bins - 1)
        return (exit_idx, conf_bin)
    
    def select_action(self, state, training=True):
        """
        Select action based on epsilon-greedy policy with decaying epsilon.
        
        Returns:
            0 = exit, 1 = continue
        """
        if training and random.random() < self.exploration_rate:
            return random.randint(0, 1)  # Random action: 0=exit, 1=continue
        else:
            # Exploit: choose best action from Q-table
            return np.argmax(self.q_table[state])
    
    def update(self, state, action, reward, next_state=None, done=False):
        """Update Q-table using Q-learning update rule."""
        if done or next_state is None:
            # Terminal state or last exit
            self.q_table[state][action] = (1 - self.learning_rate) * self.q_table[state][action] + \
                                         self.learning_rate * reward
        else:
            # Non-terminal state
            max_next_q = max(self.q_table[next_state])
            self.q_table[state][action] = (1 - self.learning_rate) * self.q_table[state][action] + \
                                         self.learning_rate * (reward + self.discount_factor * max_next_q)
        
        # Decay exploration rate
        if self.exploration_rate > self.epsilon_min:
            self.exploration_rate *= self.epsilon_decay
    
    def get_confidence_thresholds(self):
        """
        Extract confidence thresholds from the Q-table.
        
        For each exit, find the confidence level where the agent switches from continue to exit.
        
        Returns:
            List of confidence thresholds for each exit
        """
        thresholds = []
        for exit_idx in range(self.n_exits):
            # Find the lowest confidence bin where exit is preferred
            for conf_bin in range(self.n_confidence_bins):
                state = (exit_idx, conf_bin)
                if self.q_table[state][0] > self.q_table[state][1]:  # Exit > Continue
                    # Convert bin to confidence threshold
                    threshold = conf_bin / self.n_confidence_bins
                    thresholds.append(threshold)
                    break
            else:
                # If no bin prefers exit, use a high threshold
                thresholds.append(0.9)
        
        return thresholds
    
    def save(self, path):
        """Save Q-table to file."""
        with open(path, 'wb') as f:
            pickle.dump(self.q_table, f)
    
    def load(self, path):
        """Load Q-table from file."""
        with open(path, 'rb') as f:
            self.q_table = pickle.load(f)
