启动机械臂

    bash

    cd ~/Workspace/rm75_act
    source install/setup.bash
    ros2 launch rm_driver dual_arm_driver.launch.py

启动爪子

    bash

    python /home/rm/Workspace/rm75_act/src/gripper/gripper_control.py

每次启动需手动设置udp广播（否则不输出关节角速度）

    bash
    
    ros2 topic pub --once /left/rm_driver/set_realtime_push_cmd rm_ros_interfaces/msg/Setrealtimepush "{cycle: 1, port: 8089, force_coordinate: 0, ip: '192.168.1.20', hand_enable: false, aloha_state_enable: false, arm_current_status_enable: true, expand_state_enable: true, joint_speed_enable: true, lift_state_enable: true, plus_base_enable: true, plus_state_enable: true}"

常用demo介绍：

demo_reset_pre_rl.py：

    模式1：
    
        要求：夹爪未抓取物块
    
        该模式从转运台抓取物块，移动至虎钳上方

    模式2：

        要求：夹爪已抓取物块

        该模式直接移动至虎钳上方

    模式3：

        要求：夹爪已抓取物块

        该模式随机重置至虎钳上方区域

    bash:
        conda activate rm75
        python demo/demo_reset_pre_rl.py
        然后根据终端提示完成任务

demo_reset_put_stock.py

    要求：已夹取物块

    功能：将物块放置回转运台上
    
    ！！！注意：如果物块还插在虎钳中，请先通过demo_reset_pre_rl.py的模式2拿出，否则会出现物块与虎钳间的剧烈碰撞！！！

    bash:
        conda activate rm75
        python demo/demo_reset_put_stock.py

demo_rl_policy_run_rbf_comp2.py

    要求：物块已位于虎钳上方区域

    功能：RL策略 + RBFNN对接触段的导纳参数自适应调整
        K = K_rl + K_rbf
        D = D_rl + D_rbf

    当前默认模式：
        1. 默认使用RBFNN修正导纳参数，即 apply_to_control=True
        2. 默认优先加载 result/rbf_spsa_res_1/rbf_weight_onpolicy_best.json
        3. 默认不输出RBF输入CSV日志

    配置加载优先级：
        result/rbf_spsa_res_1/rbf_weight_onpolicy_best.json
        result/rbf_spsa_res_1/rbf_weight_onpolicy_next.json
        result/rbf_spsa_res_1/rbf_weight_init_supervised2.json
        result/rbf_spsa_res_1/rbf_weight_init_supervised.json
        result/rbf_spsa_res_1/rbf_cluster_config.json

    bash:
        conda activate rm75

        # 模式1：全功能运行
        # 使用best json，RBFNN残差直接作用到控制，不输出CSV
        python demo/demo_rl_policy_run_rbf_comp2.py
        
        # 模式2：不使用RBFNN调整
        # 仍会计算RBF相关信息，但不会把RBF残差加到导纳控制参数上
        python demo/demo_rl_policy_run_rbf_comp2.py --disable-rbf-control

        # 模式3：全功能运行，并输出RBF输入CSV日志
        # apply模式下输出到 result/rbf_spsa_res_1/rbf_input_samples.csv
        python demo/demo_rl_policy_run_rbf_comp2.py --enable-rbf-csv-logging

        # 模式4：不使用RBFNN调整，但输出shadow CSV日志
        # shadow模式下输出到 result/rbf_spsa_res_1/rbf_input_samples_shadow.csv
        python demo/demo_rl_policy_run_rbf_comp2.py --disable-rbf-control --enable-rbf-csv-logging

        # 模式5：指定另一套RBF结果目录
        # 该目录中仍按上面的配置加载优先级查找json
        python demo/demo_rl_policy_run_rbf_comp2.py --rbf-result-dir result/rbf_spsa_res_1

demo_test_rbf_onpolicy2.py

    要求：物块已位于虎钳上方区域

    功能：测试comp2版本RBFNN补偿效果，不训练，不更新W

    当前默认模式：
        1. 默认使用RBFNN修正导纳参数，即 apply_to_control=True
        2. 默认优先加载 result/rbf_spsa_res_1/rbf_weight_onpolicy_best.json
        3. 默认不输出RBF输入CSV日志
        4. 默认测试10次
        5. 默认测试结果写入 result/rbf_spsa_res_1/test_runs2/

    配置加载优先级：
        result/rbf_spsa_res_1/rbf_weight_onpolicy_best.json
        result/rbf_spsa_res_1/auto_run_spsa/best/rbf_weight_onpolicy_next.json
        result/rbf_spsa_res_1/rbf_weight_onpolicy_next.json
        result/rbf_spsa_res_1/auto_run_spsa/latest/rbf_weight_onpolicy_next.json
        result/rbf_spsa_res_1/rbf_weight_init_supervised2.json
        result/rbf_spsa_res_1/rbf_weight_init_supervised.json
        result/rbf_spsa_res_1/rbf_cluster_config.json

    默认输出文件：
        result/rbf_spsa_res_1/test_runs2/test_YYYYmmdd_HHMMSS/test_config.json
        result/rbf_spsa_res_1/test_runs2/test_YYYYmmdd_HHMMSS/reset_poses.json
        result/rbf_spsa_res_1/test_runs2/test_YYYYmmdd_HHMMSS/test_result.json

    bash:
        conda activate rm75

        # 模式1：默认测试
        # 使用best json，RBFNN残差直接作用到控制，不输出CSV，测试10次
        python demo/demo_test_rbf_onpolicy2.py

        # 模式2：指定测试次数
        python demo/demo_test_rbf_onpolicy2.py --num-evals 5

        # 模式3：不使用RBFNN调整
        # 仍会计算RBF相关信息，但不会把RBF残差加到导纳控制参数上
        python demo/demo_test_rbf_onpolicy2.py --no-enable-rbf-correction

        # 模式4：输出RBF输入CSV日志
        # CSV会写入本次test run目录下的candidate/目录
        python demo/demo_test_rbf_onpolicy2.py --enable-rbf-csv-logging

        # 模式5：指定待测试的RBF配置
        python demo/demo_test_rbf_onpolicy2.py --config-path result/rbf_spsa_res_1/rbf_weight_onpolicy_best.json

        # 模式6：指定另一套RBF结果目录
        python demo/demo_test_rbf_onpolicy2.py --result-dir result/rbf_spsa_res_1

    终端启动后会打印：
        config = 当前实际测试的json路径
        num_evals = 当前测试次数
        enable_rbf_correction = True/False
        enable_rbf_csv_logging = True/False
        test_dir = 当前测试结果目录
