import numpy as np
import torch
import random
import pickle
from collections import deque

class QLearningAgent:
    """Q-learning agent for early exit decisions based on confidence thresholds."""
    def __init__(self, n_exits=2, n_confidence_bins=10, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.1):
        self.n_exits = n_exits  # Number of early exits (not counting final)
        self.n_confidence_bins = n_confidence_bins  # Now a parameter
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.epsilon_decay = 0.998  # Slower decay for long training
        self.epsilon_min = 0.01     # Minimum epsilon value
        # Experience replay buffer
        self.memory = deque(maxlen=10000)
        # Initialize Q-table: state = (exit_idx, confidence_bin), action = (exit, continue)
        # exit_idx: 0 to n_exits-1
        # confidence_bin: 0 to 9 (discretized confidence from 0.0-1.0)
        # action: 0 = exit, 1 = continue
        self.q_table = {}
        self._initialize_q_table()
        print("Q-learning agent initialized with confidence-based values and experience replay")

    def calibrate_thresholds(self, model, val_loader, device, target_exit_rate=0.9, max_batches=10):
        """
        Calibrate confidence thresholds using a validation loader to achieve a desired early exit rate.
        Sets self.confidence_thresholds for use in dynamic inference.
        Args:
            model: The SNN model with early exits.
            val_loader: Validation DataLoader.
            device: torch.device.
            target_exit_rate: Target fraction of samples to exit early (default 0.9).
            max_batches: Number of batches to use for calibration (default 10).
        """
        model.eval()
        exit_confidences = [[] for _ in range(self.n_exits)]
        with torch.no_grad():
            for batch_idx, (inputs, _) in enumerate(val_loader):
                if batch_idx >= max_batches:
                    break
                inputs = inputs.to(device)
                outputs = model(inputs)
                # Expect model to return (exit_outputs, dequant_final, exit_points)
                if isinstance(outputs, tuple) and len(outputs) == 3:
                    exit_outputs, _, _ = outputs
                else:
                    continue
                for i, out in enumerate(exit_outputs):
                    conf = torch.softmax(out, dim=1).max(dim=1)[0].detach().cpu().numpy()
                    exit_confidences[i].extend(conf.tolist())
        thresholds = []
        for confs in exit_confidences:
            if len(confs) == 0:
                thresholds.append(0.9)
                continue
            sorted_confs = np.sort(confs)[::-1]  # Descending
            idx = int(len(sorted_confs) * target_exit_rate)
            if idx >= len(sorted_confs):
                idx = len(sorted_confs) - 1
            thresholds.append(sorted_confs[idx])
        self.confidence_thresholds = thresholds
        print(f"[RL Calibration] Set confidence thresholds: {thresholds}")

    def _initialize_q_table(self):
        """Initialize Q-table with values that encourage early exits for high confidence."""
        for exit_idx in range(self.n_exits):
            for conf_bin in range(self.n_confidence_bins):
                state = (exit_idx, conf_bin)
                # Random initialization for exploration
                self.q_table[state] = [np.random.uniform(0.4,0.6), np.random.uniform(0.4,0.6)]
                
                # For high confidence (bins 7-9), favor exiting
                # if conf_bin >= 7:
                #     self.q_table[state][0] = 1.0  # Exit
                #     self.q_table[state][1] = 0.2  # Continue
                # # For medium confidence (bins 4-6), be neutral
                # elif conf_bin >= 4:
                #     self.q_table[state][0] = 0.5  # Exit
                #     self.q_table[state][1] = 0.5  # Continue
                # # For low confidence (bins 0-3), favor continuing
                # else:
                #     self.q_table[state][0] = 0.2  # Exit
                #     self.q_table[state][1] = 1.0  # Continue
    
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
        """Update Q-table using Q-learning update rule, with entropy bonus. Store transition in replay buffer."""
        # Entropy regularization
        q_values = self.q_table[state]
        q_probs = np.exp(q_values - np.max(q_values))
        q_probs = q_probs / np.sum(q_probs)
        entropy = -np.sum(q_probs * np.log(q_probs + 1e-8))
        entropy_bonus = 0.1 * entropy  # Temperature parameter (can be tuned)
        reward_with_entropy = reward + entropy_bonus

        if done or next_state is None:
            # Terminal state or last exit
            self.q_table[state][action] = (1 - self.learning_rate) * self.q_table[state][action] + \
                                         self.learning_rate * reward_with_entropy
        else:
            # Non-terminal state
            max_next_q = max(self.q_table[next_state])
            self.q_table[state][action] = (1 - self.learning_rate) * self.q_table[state][action] + \
                                         self.learning_rate * (reward_with_entropy + self.discount_factor * max_next_q)
        # Store transition in replay buffer
        self.memory.append((state, action, reward, next_state, done))

        # Decay exploration rate
        if self.exploration_rate > self.epsilon_min:
            self.exploration_rate *= self.epsilon_decay
    
    def batch_update(self, batch_size=32):
        """
        Perform a batch Q-learning update using transitions sampled from the replay buffer.
        Each update uses entropy-regularized reward.
        """
        import random
        if len(self.memory) < batch_size:
            return  # Not enough samples
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            # Entropy regularization
            q_values = self.q_table[state]
            q_probs = np.exp(q_values - np.max(q_values))
            q_probs = q_probs / np.sum(q_probs)
            entropy = -np.sum(q_probs * np.log(q_probs + 1e-8))
            entropy_bonus = 0.1 * entropy  # Temperature parameter
            reward_with_entropy = reward + entropy_bonus

            if done or next_state is None:
                self.q_table[state][action] = (1 - self.learning_rate) * self.q_table[state][action] + \
                                              self.learning_rate * reward_with_entropy
            else:
                max_next_q = max(self.q_table[next_state])
                self.q_table[state][action] = (1 - self.learning_rate) * self.q_table[state][action] + \
                                              self.learning_rate * (reward_with_entropy + self.discount_factor * max_next_q)

    def get_confidence_thresholds(self):
        """
        Return explicit confidence thresholds if set, otherwise extract from the Q-table.
        """
        if hasattr(self, 'confidence_thresholds') and self.confidence_thresholds is not None:
            return self.confidence_thresholds
        thresholds = []
        print("\n[DEBUG RL Agent get_confidence_thresholds]")
        for exit_idx in range(self.n_exits):
            print(f"  Determining threshold for exit_idx: {exit_idx}")
            # Find the lowest confidence bin where exit is preferred
            for conf_bin in range(self.n_confidence_bins):
                state = (exit_idx, conf_bin)
                # Ensure state exists in q_table, provide default if not for safety
                q_exit, q_continue = self.q_table.get(state, [0.0, 1.0])
                print(f"    State ({exit_idx}, {conf_bin}): Q(exit)={q_exit:.4f}, Q(continue)={q_continue:.4f}")

                if self.q_table[state][0] > self.q_table[state][1]:  # Exit > Continue
                    # Convert bin to confidence threshold
                    threshold = conf_bin / self.n_confidence_bins
                    thresholds.append(threshold)
                    print(f"    >>> Threshold for exit {exit_idx} set to {threshold:.4f} (based on conf_bin {conf_bin})")
                    break
            else:
                # If no bin prefers exit, use a high threshold
                thresholds.append(0.9)
                print(f"    >>> No confidence bin preferred exit for exit_idx {exit_idx}. Defaulting to 0.9")
        print(f"  Final derived thresholds: {thresholds}\n")
        return thresholds
    
    def save(self, path):
        """Save Q-table to file."""
        with open(path, 'wb') as f:
            pickle.dump(self.q_table, f)
    
    def load(self, path):
        """Load Q-table from file."""
        with open(path, 'rb') as f:
            self.q_table = pickle.load(f)
