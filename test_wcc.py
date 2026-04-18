import os
import sys

get_data_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
    "rm75_act/src/useforRL")

sys.path.insert(0, get_data_path)

import rclpy
import threading
import time
import numpy as np
from useforRL.sub_data_rl import Data2RL_Subscriber
from useforRL.pub_data_rl import RL2DATA_Publisher

# do not change the above import

def main():

    print(get_data_path)
    rclpy.init()
    node = Data2RL_Subscriber()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    commander = RL2DATA_Publisher()
    # do not change the below code
    # write your code in the below place

    for step in range(10000):

        six_force = node.get_sixforce() 
        qpos = node.get_qpos()
        qvel = node.get_qvel()
        eef_po = node.get_eef_position()  # [x, y, z, w, ox, oy, oz]
        time1 = node.get_time()
        gripper_state = node.get_gripper_state()

    #     print(f"Step {step}, Observation: {six_force}")
        print(f"Step {step}, Observation: {eef_po}")
    #     print(f"Step {step}, Observation: {qvel}")
        # print(f"Step {step}, Observation: {time1}")
        print(time.time())
        time.sleep(0.001)
    #     print(f"Step {step}, Observation: {gripper_state}")
    # commander.send_arm_joint_cmd(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # commander.send_gripper_cmd(0.5)
        
if __name__ == "__main__":
    main()
