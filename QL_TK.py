
import tkinter as tk
import gymnasium as gym
import numpy as np
import threading


# -------------------- Configuration --------------------

MAP_NAME = "4x4"

TOTAL_EPISODES = 1000
MAX_STEPS = 100

LEARNING_RATE = 0.8
GAMMA = 0.95

EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995

# Custom rewards used by this project
HOLE_PENALTY = -5
WALL_PENALTY = -1


# -------------------- Environment and Q-table --------------------

env = gym.make(
    "FrozenLake-v1",
    map_name=MAP_NAME,
    is_slippery=False
)

action_size = env.action_space.n
state_size = env.observation_space.n

qtable = np.zeros((state_size, action_size))

env.close()


# -------------------- Global variables --------------------

env2 = None
state = None
training_thread = None
evaluation_steps = 0
evaluation_reward = 0


# -------------------- Q-learning functions --------------------

def choose_action(current_state, epsilon):
    """Epsilon-greedy action selection."""

    if np.random.random() < epsilon:
        return np.random.randint(action_size)

    # Randomly select among actions with the highest Q-value
    best_actions = np.flatnonzero(
        qtable[current_state] == np.max(qtable[current_state])
    )

    return np.random.choice(best_actions)


def train_model(show_info):
    """Train the Q-learning agent."""

    global qtable

    training_env = gym.make(
        "FrozenLake-v1",
        map_name=MAP_NAME,
        is_slippery=False
    )

    epsilon = EPSILON
    successful_episodes = 0

    try:
        for episode in range(TOTAL_EPISODES):

            current_state, info = training_env.reset()

            total_reward = 0

            for step in range(MAX_STEPS):

                # Select action using epsilon-greedy
                action = choose_action(current_state, epsilon)

                new_state, reward, terminated, truncated, info = (
                    training_env.step(action)
                )

                # Apply custom rewards
                if terminated and reward == 0:
                    reward = HOLE_PENALTY

                if new_state == current_state:
                    reward = WALL_PENALTY

                # Standard Q-learning update
                old_value = qtable[current_state, action]

                if terminated:
                    next_max = 0
                else:
                    next_max = np.max(qtable[new_state])

                new_value = reward + GAMMA * next_max

                qtable[current_state, action] = (
                    old_value
                    + LEARNING_RATE * (new_value - old_value)
                )

                total_reward += reward
                current_state = new_state

                if terminated or truncated:
                    if terminated and reward > 0:
                        successful_episodes += 1
                    break

            # Reduce exploration gradually
            epsilon = max(
                EPSILON_MIN,
                epsilon * EPSILON_DECAY
            )

            if show_info and (
                episode % 100 == 0 or episode == TOTAL_EPISODES - 1
            ):
                print(
                    f"Episode: {episode + 1}, "
                    f"Reward: {total_reward:.2f}, "
                    f"Epsilon: {epsilon:.3f}"
                )

        return successful_episodes

    finally:
        training_env.close()


# -------------------- GUI functions --------------------

def set_training_finished(successful_episodes=None, error=None):
    """Update GUI after training finishes."""

    train_btn.configure(state="normal")
    show_chk.configure(state="normal")

    if error:
        msg_lbl.configure(
            text="Training failed",
            fg="red"
        )
        print("Training error:", error)
        return

    eval_btn.configure(state="normal")

    msg_lbl.configure(
        text="Training completed",
        fg="green"
    )

    print("\nTraining completed.")
    print("Successful training episodes:", successful_episodes)
    print("\nFinal Q-table:")
    print(qtable)


def training_worker(show_info):
    """Run training in a separate thread."""

    try:
        successful_episodes = train_model(show_info)

        win.after(
            0,
            lambda: set_training_finished(successful_episodes)
        )

    except Exception as error:
        win.after(
            0,
            lambda: set_training_finished(error=str(error))
        )


def mTrain():
    """Start model training."""

    global training_thread

    show_info = bool(var.get())

    show_chk.configure(state="disabled")
    train_btn.configure(state="disabled")
    eval_btn.configure(state="disabled")

    msg_lbl.configure(
        text="Model is training...",
        fg="orange"
    )

    training_thread = threading.Thread(
        target=training_worker,
        args=(show_info,),
        daemon=True
    )

    training_thread.start()


# -------------------- Evaluation --------------------

def runResult():
    """Start visual evaluation of the trained agent."""

    global env2, state
    global evaluation_steps, evaluation_reward

    eval_btn.configure(state="disabled")
    train_btn.configure(state="disabled")

    msg_lbl.configure(
        text="Running trained agent...",
        fg="orange"
    )

    env2 = gym.make(
        "FrozenLake-v1",
        map_name=MAP_NAME,
        is_slippery=False,
        render_mode="human"
    )

    state, info = env2.reset()

    evaluation_steps = 0
    evaluation_reward = 0

    env2.render()

    win.after(500, evaluation_step)


def evaluation_step():
    """Execute one evaluation step without blocking Tkinter."""

    global state, env2
    global evaluation_steps, evaluation_reward

    if evaluation_steps >= MAX_STEPS:
        finish_evaluation("Maximum steps reached")
        return

    action = int(np.argmax(qtable[state]))

    new_state, reward, terminated, truncated, info = env2.step(action)

    evaluation_steps += 1
    evaluation_reward += reward

    state = new_state

    if terminated or truncated:
        if terminated and reward > 0:
            finish_evaluation("Goal reached!")
        elif terminated:
            finish_evaluation("Agent fell into a hole.")
        else:
            finish_evaluation("Episode truncated.")
        return

    win.after(500, evaluation_step)


def finish_evaluation(message):
    """Close evaluation environment and update GUI."""

    global env2

    if env2 is not None:
        env2.close()
        env2 = None

    msg_lbl.configure(
        text=message,
        fg="green" if message == "Goal reached!" else "red"
    )

    print("\nEvaluation result:", message)
    print("Steps:", evaluation_steps)
    print("Total reward:", evaluation_reward)

    train_btn.configure(state="normal")
    show_chk.configure(state="normal")


# -------------------- Create GUI --------------------

win = tk.Tk()

win.geometry("320x170")
win.title("Q-Learning Project")
win.resizable(False, False)

var = tk.IntVar()

show_chk = tk.Checkbutton(
    win,
    text="Show training info in console",
    variable=var,
    pady=5
)
show_chk.pack()

train_btn = tk.Button(
    win,
    text="Train Model",
    width=15,
    command=mTrain
)
train_btn.pack()

eval_btn = tk.Button(
    win,
    text="Run Result",
    width=15,
    state="disabled",
    command=runResult
)
eval_btn.pack()

msg_lbl = tk.Label(
    win,
    text="Ready to Train",
    fg="green",
    pady=5
)
msg_lbl.pack()


# -------------------- Start GUI --------------------

win.mainloop()
