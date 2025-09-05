# Deep Expected SARSA for MountainCar

Train a DQN (architecture type 1) with Expected SARSA targets on Gymnasium’s MountainCar‑v0. Includes optional offline replay collected via keyboard play.

Important rules:
- Do NOT use prebuilt Deep RL libraries (no Stable Baselines, TF‑Agents, etc.). Use deep learning libraries only (Keras/TensorFlow or PyTorch).
- Use DQN architecture 1 (not architecture 2) for this assignment.
- Implement Deep Expected SARSA, not plain DQN.
- Behavioral policy must match Assignment 3: ε‑greedy sampling from a SoftMax over normalized Q‑values (i.e., the exploration distribution), not simple argmax with ε.
- No reward shaping. Use the environment’s reward as‑is.

## 1) Repo contents
- `CartPole_DQN_training.py`: complete training example for CartPole with predict/target DQNs, replay buffer, and scheduling
- `MountainCar_PlayGame.py`: keyboard play (A/S/D) that displays running total reward
- `MountainCar_CollectOfflineData.py`: collects human play data and appends to `car_dataset.csv`
- `training.py`: scaffolds to implement `load_offline_data`, `DQN_training` (Deep Expected SARSA), and `plot_reward`
- `testing.py`: scaffold to load the trained MountainCar model and run one episode
- `car_dataset.csv`: dataset file for offline data collection
- `programming_assignment_4.pdf`: full instructions and grading

## 2) Installation
```bash
pip install gymnasium pygame numpy pandas tensorflow  # or torch+torchvision instead of tensorflow
```
Notes:
- Use Gymnasium’s `Classic Control` package which includes MountainCar.
- `pygame` is needed for keyboard play and rendering.

## 3) Get familiar with MountainCar
- Read the Gymnasium docs for MountainCar: action space, observation space, terminations, and reward.
- Play via `MountainCar_PlayGame.py` to understand dynamics and to prepare for data collection.

## 4) Offline data collection (Step 3)
Run:
```bash
python MountainCar_CollectOfflineData.py
```
Guidelines from the PDF:
- Collect at least 30 plays; try to maintain a consistent strategy across all plays
- Data columns: `Play #, State, Action, Reward, Next State, Terminated`
- The script handles episodic rollouts and concatenates to the CSV (it also fixes interrupted last episodes)

## 5) Deep Expected SARSA design
- Architecture: Type 1 DQN with predict and target networks
- Replay buffer with tuples `(s, a, r, s', terminated)`; use `s'=0` vector for terminal transitions
- Target construction for Expected SARSA:
  - Compute π(a'|s') using the ε‑greedy SoftMax rule over normalized Q(s',·)
  - Compute expected bootstrap: `E_{a'~π} Q_target(s', a')`
  - Target: `r + β * E_{a'}[Q_target(s', a')] * (1 - terminated)`
- Exploration during interaction MUST use the same ε‑greedy SoftMax over normalized Q(s,·)
- Schedule ε per your design (e.g., piecewise schedule like in `CartPole_DQN_training.py`)

## 6) Training with and without offline data
Implement in `training.py`:
- `load_offline_data(path, min_score)` is provided; use it to seed the replay buffer when `use_offline_data=True`
- `DQN_training(env, offline_data, use_offline_data)` should:
  - Build predict/target networks; compile predict with MSE and Adam
  - Initialize replay buffer; optionally preload from `offline_data`
  - Interact for up to `Nepisodes` (tuneable), add samples, train every `Nu` steps on mini‑batches of size `Nb`
  - Periodically sync target network every `Nt` predict updates
  - Save predict model as `mountain_car_model.h5`
- `plot_reward(total_reward_per_episode, window_length)` should plot per‑episode reward and its moving average (window slides by one)

Deliverables call for two trained models:
- `use_offline_data=False` ("DQN_offline_false")
- `use_offline_data=True` ("DQN_offline_true")
Keep models under 2 MB (avoid overly large networks; 2–3 hidden layers with ≤128 units are sufficient).

## 7) Testing
Complete `testing.py` to:
- Load the trained model
- Run one episode of MountainCar with `render_mode='human'`
- Print total reward and close the env (use `pygame.display.quit()` if a window persists)

## 8) Run guide
```bash
# Train CartPole example (sanity check)
python CartPole_DQN_training.py

# Collect MountainCar human data
python MountainCar_CollectOfflineData.py

# Train MountainCar with offline data
python training.py

# Test the trained model
python testing.py
```

## 9) Tips and constraints
- Use ordinal action indices as DQN outputs; avoid one‑hot input for actions
- Save models periodically during training to guard against long runs or notebook timeouts
- Keep the network small; prefer 2 hidden layers (e.g., 64–128 units) to stay under 2 MB
- GPU is optional; CPU is fine for this assignment

## 10) Academic integrity
Follow the assignment’s rules strictly; no prebuilt RL libraries. Use this repository for educational/portfolio purposes only.
