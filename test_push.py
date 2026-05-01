import numpy as np
import imageio.v2 as imageio
import cathsim.gym.envs
import gymnasium as gym

env = gym.make(
    "cathsim/CathSim-v0",
    phantom="phantom_2d",
    target=np.array([0.1, 0.1, 0.1]),
)

obs, info = env.reset()
frames = []

for i in range(150):
    action = np.array([0.3, 0.0])
    obs, reward, terminated, truncated, info = env.step(action)

    if i % 2 == 0:
        img = env.render_frame(image_size=480, camera_id=0)
        frames.append(img)

    print(i, "reward:", reward, "head:", env.unwrapped.head_pos)

    if terminated or truncated:
        break

imageio.mimsave("push_test2.mp4", frames, fps=20)
print("saved push_test2.mp4")