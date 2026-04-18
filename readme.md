启动机械臂
cd ~/Workspace/rm75_act
source install/setup.bash
ros2 launch rm_driver dual_arm_driver.launch.py

启动爪子
python /home/rm/Workspace/rm75_act/src/gripper/gripper_control.py

