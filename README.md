# Autonomous Warehouse Safety & Collaborative Palletizing (Isaac Sim + ROS 2 + YOLO)

A simulation and software framework for industrial safety monitoring in a shared workspace featuring a collaborative **UR10** palletizing robot and autonomous mobile robots (**AGV `iw.hub`**), built on **NVIDIA Isaac Sim**, **ROS 2 (FastDDS)**, and **YOLOv8 / YOLO11**.

## Key Features

* **Collaborative Palletizing Cell (Cortex UR10):** Automated picking of KLT bins from a conveyor and stacking onto a pallet with support for external safety states: `RESUME`, `SLOWDOWN` (25% speed scaling), and `ESTOP` (emergency stop).
* **AGV Fleet Management (`iw.hub`):**
  * 2D occupancy grid path planning using smoothed **A\*** (`WarehousePathPlanner`) combined with local PhysX LiDAR obstacle avoidance.
  * Autonomous longitudinal docking beneath the pallet dolly (`AGV-01`, `AGV-02`), lifting, hauling loaded pallets to drop-off, and returning empty carriers.
  * Intrusion and anomaly scenarios (`AgvScenarioDirector`): unauthorized/transit rover entry (`AGV-03`) into the warning buffer zone and foreign cargo drop (`AGV-04`) inside the monitored area.
* **Dual-Camera Visual Safety Monitoring:**
  * **Overhead Camera (`/World/SafetyCamera_Overhead`):** Monitors concentric safety zones (Red Stop Zone `R = 2.55 m` and Yellow Warning Buffer `R = 4.20 m`), detecting personnel roles (`robotics_engineer`, `electrician`, `tech_staff`, `warehouse_worker`), AGVs, and dropped foreign objects.
  * **Side Camera (`/World/SafetyCamera_Side`):** Detects AGVs and reads high-contrast side identification plates (`AGV-01`..`AGV-04`).
* **ROS 2 OmniGraph Integration:** Real-time publishing of camera streams (`/safety/overhead/image_raw`, `/safety/side/image_raw`) and fleet telemetry (`/ur10/status`), alongside command subscription on `/ur10/safety_cmd`.
* **Synthetic YOLO Dataset Generator:** Synchronized export of RGB frames and 2D bounding-box annotations with **Domain Randomization** (varying shadow direction, light softness, color temperature, and intensity).

## Project Structure

```text
scripts/
├── main_palletizing.py         # Main scene orchestrator, UR10 task, ROS 2 OmniGraph bridge, and AGV scenarios
├── agv_manager.py              # iw.hub fleet controller, A* planner, LiDAR, docking, and cargo drop logic
├── camera_sensor.py            # Overhead and side safety camera setup
├── safety_module.py            # Safety zone geometry and interlock logic
├── generate_yolo_dataset.py    # Asynchronous YOLO dataset recorder with Domain Randomization
├── fastdds_isaacsim.xml        # FastDDS unicast/transport profile for Windows <-> WSL2 ROS 2 communication
└── decals/                     # Generated side ID plate textures for AGV-01..AGV-04
```

## Requirements

* **NVIDIA Isaac Sim** (4.5 / 5.1+)
* **GPU:** NVIDIA RTX GPU (12–16 GB VRAM recommended for `1280x720` / `1280x960` dual-camera rendering)
* **ROS 2** (Humble / Jazzy) on native Linux or **WSL2** configured with `rmw_fastrtps_cpp`
* **Python Dependencies** (inside Isaac Sim Python environment): `numpy`, `Pillow` (`PIL`)

## Quick Start

### 1. Configure ROS 2 / FastDDS Networking

Verify that the environment variables at the top of `main_palletizing.py` match your ROS domain ID and FastDDS XML profile path:

```python
os.environ["ROS_DOMAIN_ID"] = "42"
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = r"D:\diploma\scripts\fastdds_isaacsim.xml"
```

### 2. Launch the Simulation in Isaac Sim

1. Open the warehouse USD stage (or start from an empty stage to spawn assets automatically).
2. Open **Window -> Script Editor**, load `main_palletizing.py`, and click **Run**.
3. Once initialized, the following ROS 2 topics become active:
   * `std_msgs/String` -> `/ur10/status` (cell state and AGV fleet telemetry)
   * `std_msgs/String` <- `/ur10/safety_cmd` (accepted commands: `RESUME`, `SLOWDOWN`, `ESTOP`)
   * `sensor_msgs/Image` -> `/safety/overhead/image_raw` and `/safety/side/image_raw`

### 3. Generate the Synthetic YOLO Dataset

1. While the simulation (`main_palletizing.py`) is running, open `generate_yolo_dataset.py` in a second tab of the **Script Editor**.
2. Adjust the dataset parameters at the top of the script if needed:
   ```python
   DATASET_ROOT = r"D:\diploma\scripts\dataset_yolo"
   NUM_FRAMES = 800
   CAPTURE_EVERY_N_TICKS = 4
   ```
3. Click **Run**. The script tags scene semantics, captures synchronized frame pairs with randomized lighting, and restores nominal scene lighting upon completion.

Two ready-to-train YOLO datasets are generated:

* `dataset_yolo/overhead_yolo/` (`images/`, `labels/`, `data.yaml`) — 6 classes (`robotics_engineer`, `electrician`, `tech_staff`, `warehouse_worker`, `agv`, `cargo_box`).
* `dataset_yolo/side_plate_yolo/` (`images/`, `labels/`, `data.yaml`) — 2 classes (`agv`, `agv_plate`).

## Model Training

After splitting `images/` and `labels/` into `train` and `val` subsets, train the detectors using Ultralytics CLI:

```bash
# Overhead detector (personnel, AGVs, dropped cargo)
yolo detect train data=dataset_yolo/overhead_yolo/data.yaml model=yolo11s.pt imgsz=1280 epochs=80 hsv_h=0.02 hsv_s=0.7 hsv_v=0.5

# Side camera detector (AGVs and side ID plates)
yolo detect train data=dataset_yolo/side_plate_yolo/data.yaml model=yolo11n.pt imgsz=1280 epochs=60
```