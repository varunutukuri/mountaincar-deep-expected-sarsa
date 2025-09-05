import numpy as np
import pandas as pd
import gymnasium as gym

def load_offline_data(path, min_score):    
    state_data = []
    action_data = []
    reward_data = []
    next_state_data = []
    terminated_data = []
    
    dataset = pd.read_csv(path)
    dataset_group = dataset.groupby('Play #')
    for play_no, df in dataset_group:
        # Skip first row if it contains a dictionary format
        start_idx = 0
        if isinstance(df.iloc[0, 1], str) and '{}' in df.iloc[0, 1]:
            start_idx = 1
        
        df = df[start_idx:]
        
        # Parse state - handle both string representation and array format
        state = []
        for s in df.iloc[:, 1]:
            if isinstance(s, str):
                # Handle string format like "[-0.5944583, 0.0]"
                s = s.replace('[', '').replace(']', '').split()
                state.append([float(val.strip(',')) for val in s])
            else:
                # It's already an array format
                state.append(s)
        state = np.array(state)
        
        action = np.array(df.iloc[:, 2]).astype(int)
        reward = np.array(df.iloc[:, 3]).astype(np.float32)
        
        # Parse next_state with the same approach
        next_state = []
        for s in df.iloc[:, 4]:
            if isinstance(s, str):
                s = s.replace('[', '').replace(']', '').split()
                next_state.append([float(val.strip(',')) for val in s])
            else:
                next_state.append(s)
        next_state = np.array(next_state)
        
        terminated = np.array(df.iloc[:, 5]).astype(int)
        
        total_reward = np.sum(reward)
        if total_reward >= min_score:
            state_data.append(state)
            action_data.append(action)
            reward_data.append(reward)
            next_state_data.append(next_state)
            terminated_data.append(terminated)
    
    if not state_data:  # Check if any data was collected
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
            
    state_data = np.concatenate(state_data)
    action_data = np.concatenate(action_data)
    reward_data = np.concatenate(reward_data)
    next_state_data = np.concatenate(next_state_data)
    terminated_data = np.concatenate(terminated_data)
    
    return state_data, action_data, reward_data, next_state_data, terminated_data


def plot_reward(total_reward_per_episode, window_length):
    # This function should display:
    # (i)  total reward per episode.
    # (ii) moving average of the total reward. The window for moving average
    #      should slide by one episode every time.
    pass


def DQN_training(env, offline_data, use_offline_data):
    # The function should return the final trained predict DQN model and
    # total reward of every episode.
    pass


# Initiate the mountain car environment.
# NO RENDERING. It will slow the training process.
env = gym.make('MountainCar-v0')

# Load the offline data collected in step 3. Also, process the dataset.
path = 'car_dataset.csv' # This should contain the path to the collected dataset.
min_score = -np.inf # The minimum total reward of an episode that should be used for training.
offline_data = load_offline_data(path, min_score)

# Train DQN model of Architecture type 1
use_offline_data = True # If True then the offline data will be used. Else, offline data will not be used.
final_model, total_reward_per_episode = DQN_training(env, offline_data, use_offline_data)

# Save the final model
final_model.save('mountain_car_model.h5') # This line is for Keras. Replace this appropriate code.

# Plot reward per episode and moving average reward
window_length = 50    # Window length for moving average reward.
plot_reward(total_reward_per_episode, window_length)

env.close()