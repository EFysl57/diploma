# Autonomous Warehouse Safety & Collaborative Palletizing (Isaac Sim + ROS 2 + YOLO)

A simulation and software framework for industrial safety monitoring in a shared workspace featuring a collaborative **UR10** palletizing robot and autonomous mobile robots (**AGV `iw.hub`**), built on **NVIDIA Isaac Sim**, **ROS 2 (FastDDS)**, and **YOLOv8 / YOLO11**.

## Overview

The project addresses dynamic safety control in human-robot-AGV shared industrial environments. Instead of static physical fencing, the workspace is monitored by a dual-camera computer vision pipeline coupled with a real-time safety decision system that dynamically adjusts robot behavior based on zone intrusions, personnel roles, AGV authorization status, and foreign object detection.

## Key Features

* **Collaborative Palletizing Cell (Cortex UR10):** Automated picking of KLT bins from a conveyor and stacking onto a pallet with support for external safety states: `RESUME`, `SLOWDOWN` (25% speed scaling), and `ESTOP` (emergency stop).
* **AGV Fleet Management (`iw.hub`):**
  * 2D occupancy grid path planning using smoothed **A\*** (`WarehousePathPlanner`) combined with local PhysX LiDAR obstacle avoidance.
  * Autonomous longitudinal docking beneath the pallet dolly (`AGV-01`, `AGV-02`), lifting, hauling loaded pallets to drop-off, and returning empty carriers.
  * Intrusion and anomaly scenarios (`AgvScenarioDirector`): transit rover entry (`AGV-03`) into the warning buffer zone and foreign cargo drop (`AGV-04`) inside the monitored area.
* **Dual-Camera Visual Safety Monitoring:**
  * **Overhead Camera (`/World/SafetyCamera_Overhead`):** Monitors concentric safety zones (Red Stop Zone `R = 2.55 m` and Yellow Warning Buffer `R = 4.20 m`), detecting personnel roles (`robotics_engineer`, `electrician`, `tech_staff`, `warehouse_worker`), AGVs, and dropped foreign objects.
  * **Side Camera (`/World/SafetyCamera_Side`):** Detects AGVs and reads high-contrast side identification plates (`AGV-01`..`AGV-04`).
* **ROS 2 OmniGraph Integration:** Real-time publishing of camera streams (`/safety/overhead/image_raw`, `/safety/side/image_raw`) and fleet telemetry (`/ur10/status`), alongside command subscription on `/ur10/safety_cmd`.
* **Synthetic YOLO Dataset Generator:** Synchronized export of RGB frames and 2D bounding-box annotations with **Domain Randomization** (varying shadow direction, light softness, color temperature, and intensity) to improve sim-to-real generalization.

## Project Structure

```text
scripts/
├── main_palletizing.py         # Main scene orchestrator, UR10 task, ROS 2 OmniGraph bridge, and AGV scenarios
├── agv_manager.py              # iw.hub fleet controller, A* planner, LiDAR, docking, and cargo drop logic
├── camera_sensor.py            # Overhead and side safety camera setup
├── safety_module.py            # Safety zone geometry and interlock logic
├── generate_yolo_dataset.py    # Asynchronous YOLO dataset recorder with Domain Randomization
└── fastdds_isaacsim.xml        # FastDDS unicast/transport profile for Windows <-> WSL2 ROS 2 communication
```