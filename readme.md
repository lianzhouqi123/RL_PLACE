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


一般使用流程：
    
    1、开机（打开机器人电源，等待硬件初始化完毕），打开ros节点（以上部分）
    2、物块摆放在转运台黄线内
    3、python demo/demo_reset_pre_rl.py 然后y，然后用选项1,把物块抓到虎钳上方
    4、python demo/demo_auto_run_my_opt.py 自动循环执行随机重置、插入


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

demo_auto_run_baseline_paper.py

    ******************************************************
    人写的部分：
        测试baseline使用，一般不建议运行

        使用MLP还是TCN网络（51行处），当前为TCN：

        # DEFAULT_BASELINE_ACTOR_PATH = PROJECT_ROOT / "result" / "mlp_single_frame_2/actor_best.pth"  # 默认RL策略权重路径；切换网络架构时同步改成对应权重。
        # DEFAULT_POLICY_ARCH = "mlp"  # baseline使用的RL策略网络架构；可选"mlp"或"tcn"。
        DEFAULT_BASELINE_ACTOR_PATH = PROJECT_ROOT / "result" / "142/actor_best.pth"  # 默认RL策略权重路径；切换网络架构时同步改成对应权重。
        DEFAULT_POLICY_ARCH = "tcn"  # baseline使用的RL策略网络架构；可选"mlp"或"tcn"。

        是否使用在线自适应（对比论文中的配置），效果一般，当前为否：
        DEFAULT_ENABLE_ONLINE_ADMITTANCE_OPTIMIZATION = False

        设置了种子DEFAULT_RANDOM_SEED = 7，因此每次重置位置一样
        注意每次重置时，用手扶正物块与夹爪对齐（上沿对齐）
        设置了
            DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN = 0.00
            DEFAULT_VISE_POSE_XY_RANDOM_RADIUS = 0.005
        因此，rl策略得到虎钳位置是不对准的

    ******************************************************

    要求：
        1. 机械臂、夹爪、UDP实时推送已启动
        2. 夹爪已夹取物块
        3. 运行前确认工作空间安全，脚本会自动多轮reset至虎钳上方并执行策略

    功能：论文baseline自动评估
        1. 每轮自动采样reset位姿
        2. 运行原始RL策略，不使用RBFNN补偿
        3. 默认不启用online admittance optimization，即只测baseline策略
        4. 自动记录每轮成功率、执行时间、峰值接触力、失败原因等统计

    当前默认模式：
        1. 默认策略权重：result/142/actor_best.pth
        2. 默认策略结构：tcn
        3. 默认TCN历史长度：8
        4. 默认评估次数：20
        5. 默认随机种子：7
        6. 默认结果目录：result/baseline_paper_1/
        7. 默认自动评估目录：result/baseline_paper_1/auto_run_baseline/
        8. 默认记录servo loop trace，并保存力曲线图
        9. 默认结束后执行一次nominal vise_pose_w的最终reset

    默认输出文件：
        result/baseline_paper_1/baseline_rollout_samples.csv
        result/baseline_paper_1/auto_run_baseline/baseline_summary.csv
        result/baseline_paper_1/auto_run_baseline/baseline_state.json
        result/baseline_paper_1/auto_run_baseline/run_YYYYmmdd_HHMMSS/baseline_results.json
        result/baseline_paper_1/auto_run_baseline/run_YYYYmmdd_HHMMSS/eval_metrics.csv

    bash:
        conda activate rm75

        # 模式1：默认baseline评估
        python demo/demo_auto_run_baseline_paper.py

        # 模式2：指定评估次数
        python demo/demo_auto_run_baseline_paper.py --num-evals 5

        # 模式3：失败后继续后续轮次，而不是中断整次评估
        python demo/demo_auto_run_baseline_paper.py --keep-going-on-rollout-failure

        # 模式4：dry run，只测试自动评估流程，不运动机器人
        python demo/demo_auto_run_baseline_paper.py --dry-run

        # 模式5：指定策略权重和策略结构
        python demo/demo_auto_run_baseline_paper.py --actor-path result/142/actor_best.pth --policy-arch tcn --tcn-history-len 8

        # 模式6：指定结果目录
        python demo/demo_auto_run_baseline_paper.py --result-dir result/baseline_paper_1

        # 模式7：关闭servo loop trace或力曲线图
        python demo/demo_auto_run_baseline_paper.py --no-enable-servo-loop-trace --no-enable-force-xyz-plot

        # 模式8：关闭最终nominal reset
        python demo/demo_auto_run_baseline_paper.py --no-enable-final-nominal-reset

        # 模式9：如需测试baseline框架内置的online admittance optimization，可显式打开
        python demo/demo_auto_run_baseline_paper.py --enable-online-admittance-optimization

    终端结束后会打印：
        baseline done | success_rate=...
        peak_contact_force_norm_world | mean/max/min/std/count
        execution_time_sec | mean/max/min/std/count
        details = 本次baseline_results.json路径
        eval_metrics_csv = 本次eval_metrics.csv路径
        summary_csv = 汇总CSV路径

demo_auto_run_my_opt.py

    ******************************************************
    人写的部分：
        默认模式为目前的最优配置，启动命令：python demo/demo_auto_run_my_opt.py

        以下可修改使用的策略网络：
            DEFAULT_BASELINE_ACTOR_PATH = PROJECT_ROOT / "result" / "142" / "actor_best.pth"
            DEFAULT_POLICY_ARCH = "tcn"

        仅在接触段生效，建议打开：
            DEFAULT_APPLY_COMPENSATION_ONLY_DURING_CONTACT = True
        无碰阶段步长x_actual和xc的差值，效果很差，别开：
            DEFAULT_ENABLE_FREE_SPACE_TRACKING_COMPENSATION = False
        使用在线自适应，建议打开：
            DEFAULT_ENABLE_MY_OPT = True
        
        设置了种子DEFAULT_RANDOM_SEED = 7，因此每次重置位置一样
        注意每次重置时，用手扶正物块与夹爪对齐（上沿对齐）
        设置了
            DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN = 0.00
            DEFAULT_VISE_POSE_XY_RANDOM_RADIUS = 0.005
        因此，rl策略得到虎钳位置是不对准的

    ******************************************************


    要求：
        1. 机械臂、夹爪、UDP实时推送已启动
        2. 夹爪已夹取物块
        3. 运行前确认工作空间安全，脚本会自动多轮reset至虎钳上方并执行策略

    功能：RL策略 + 自定义短时域record/replay导纳残差优化自动评估
        1. 每轮自动采样reset位姿
        2. 使用原始RL输出的K/D作为基准
        3. 接触段在线优化delta_K、delta_D，并叠加到控制参数上
        4. 自动记录成功率、执行时间、峰值接触力、tracking error、优化器状态等统计

    当前默认模式：
        1. 默认启用my-opt，即 enable_my_opt=True
        2. 默认策略权重：result/142/actor_best.pth
        3. 默认策略结构：tcn
        4. 默认TCN历史长度：8
        5. 默认评估次数：20
        6. 默认随机种子：7
        7. 默认结果目录：result/my_opt_paper_1/
        8. 默认自动评估目录：result/my_opt_paper_1/auto_run_my_opt/
        9. 默认优化周期：0.05s，预测时域：0.20s，优化dt：0.01s
        10. 默认只在检测到接触时施加和优化补偿
        11. 默认记录servo loop trace，并保存力曲线图
        12. 默认结束后执行一次nominal vise_pose_w的最终reset

    默认输出文件：
        result/my_opt_paper_1/my_opt_rollout_samples.csv
        result/my_opt_paper_1/auto_run_my_opt/my_opt_summary.csv
        result/my_opt_paper_1/auto_run_my_opt/my_opt_state.json
        result/my_opt_paper_1/auto_run_my_opt/run_YYYYmmdd_HHMMSS/my_opt_results.json
        result/my_opt_paper_1/auto_run_my_opt/run_YYYYmmdd_HHMMSS/eval_metrics.csv

    bash:
        conda activate rm75

        # 模式1：默认my-opt评估
        python demo/demo_auto_run_my_opt.py

        # 模式2：指定评估次数
        python demo/demo_auto_run_my_opt.py --num-evals 5

        # 模式3：关闭my-opt补偿，只跑同一自动评估流程下的RL策略
        python demo/demo_auto_run_my_opt.py --no-enable-my-opt

        # 模式4：失败后继续后续轮次，而不是中断整次评估
        python demo/demo_auto_run_my_opt.py --keep-going-on-rollout-failure

        # 模式5：dry run，只测试自动评估流程，不运动机器人
        python demo/demo_auto_run_my_opt.py --dry-run

        # 模式6：指定策略权重和策略结构
        python demo/demo_auto_run_my_opt.py --actor-path result/142/actor_best.pth --policy-arch tcn --tcn-history-len 8

        # 模式7：指定结果目录
        python demo/demo_auto_run_my_opt.py --result-dir result/my_opt_paper_1

        # 模式8：调整优化周期、预测时域和迭代次数
        python demo/demo_auto_run_my_opt.py --optimize-period-sec 0.05 --horizon-sec 0.20 --opt-dt 0.01 --opt-maxiter 30

        # 模式9：启用接触门控alpha_c平滑爬升/下降
        python demo/demo_auto_run_my_opt.py --enable-contact-gate

        # 模式10：启用力安全门控，接触力超过F-safe的方向禁止正向增大刚度
        python demo/demo_auto_run_my_opt.py --enable-force-safety-gate --F-safe 15 15 15 5 5 5

        # 模式11：限制相邻优化窗口delta_K/delta_D变化量
        python demo/demo_auto_run_my_opt.py --enable-delta-eta-step-limit --delta-eta-step-max 3 3 3 3 3 3 8 8 8 8 8 8

        # 模式12：输出actual - x_c平移误差曲线
        python demo/demo_auto_run_my_opt.py --enable-actual-xc-translation-plot

        # 模式13：关闭servo loop trace或力曲线图
        python demo/demo_auto_run_my_opt.py --no-enable-servo-loop-trace --no-enable-force-xyz-plot

        # 模式14：关闭最终nominal reset
        python demo/demo_auto_run_my_opt.py --no-enable-final-nominal-reset

    终端结束后会打印：
        my-opt done | success_rate=...
        peak_contact_force_norm_world | mean/max/min/std/count
        execution_time_sec | mean/max/min/std/count
        tracking x_c_minus_x_d position_norm | free/contact mean/max
        tracking x_actual_minus_x_c position_norm | free/contact mean/max
        details = 本次my_opt_results.json路径
        eval_metrics_csv = 本次eval_metrics.csv路径
        summary_csv = 汇总CSV路径
