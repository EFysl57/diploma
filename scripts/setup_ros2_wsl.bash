#!/usr/bin/env bash
# Source this file from the Ubuntu 24.04 WSL shell.
source /opt/ros/jazzy/setup.bash || return
export ROS_DOMAIN_ID="${1:-42}"
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT
profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || return
export FASTRTPS_DEFAULT_PROFILES_FILE="$profile_dir/fastdds_wsl.xml"
unset profile_dir
