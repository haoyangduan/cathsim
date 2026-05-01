import cv2
import numpy as np
import cathsim.gym.envs
import gymnasium as gym

env = gym.make(
    "cathsim/CathSim-v0",
    phantom="phantom_2d",
    target=np.array([0.1, 0.1, 0.1]),
)

obs, info = env.reset()

print("Controls:")
print("w = push one step")
print("s = pull one step")
print("a = rotate left one step")
print("d = rotate right one step")
print("space = no action")
print("q = quit")

while True:
    # 0 = top camera, 1 = close top camera, 2 = side camera
    img = env.unwrapped.render_frame(image_size=480, camera_id=0)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imshow("CathSim realtime", img)

    key = cv2.waitKey(30) & 0xFF

    action = np.array([0.0, 0.0])

    if key == ord("q"):
        break
    elif key == ord("w"):
        action = np.array([0.3, 0.0])
    elif key == ord("s"):
        action = np.array([-0.3, 0.0])
    elif key == ord("a"):
        action = np.array([0.1, -0.8])
    elif key == ord("d"):
        action = np.array([0.1, 0.8])
    elif key == ord(" "):
        action = np.array([0.0, 0.0])

    obs, reward, terminated, truncated, info = env.step(action)

    print("action:", action, "head:", env.unwrapped.head_pos, "reward:", reward)

    if terminated or truncated:
        print("episode finished")
        break

cv2.destroyAllWindows()
env.close()

