@echo off
setlocal

if not defined ISAACSIM_ROOT set "ISAACSIM_ROOT=C:\isaacsim"
set "JAZZY_ROOT=%ISAACSIM_ROOT%\exts\isaacsim.ros2.bridge\jazzy"

if not exist "%ISAACSIM_ROOT%\isaac-sim.bat" (
    >&2 echo Isaac Sim launcher not found. Set ISAACSIM_ROOT to the Isaac Sim installation directory.
    exit /b 1
)
if not exist "%JAZZY_ROOT%\lib\rmw_fastrtps_cpp.dll" (
    >&2 echo ROS 2 Jazzy Fast DDS runtime not found at "%JAZZY_ROOT%\lib".
    >&2 echo See the Jazzy runtime setup in AGENTS.md.
    exit /b 1
)

set "ROS_DISTRO=jazzy"
set "RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
if not defined ROS_DOMAIN_ID set "ROS_DOMAIN_ID=42"
if not defined FASTRTPS_DEFAULT_PROFILES_FILE (
    set "FASTRTPS_DEFAULT_PROFILES_FILE=%~dp0scripts\fastdds_isaacsim.xml"
    set "ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT"
)
set "PATH=%JAZZY_ROOT%\lib;%PATH%"
if exist "%JAZZY_ROOT%\python\rclpy\__init__.py" set "PYTHONPATH=%JAZZY_ROOT%\python;%PYTHONPATH%"

call "%ISAACSIM_ROOT%\isaac-sim.bat" --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge %*
exit /b %errorlevel%
