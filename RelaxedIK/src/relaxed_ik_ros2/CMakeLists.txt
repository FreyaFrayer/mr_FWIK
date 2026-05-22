cmake_minimum_required(VERSION 3.16)
project(relaxed_ik_ros2)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

option(RELAXED_IK_BUILD_CORE "Build relaxed_ik_core Rust shared library" ON)

if(RELAXED_IK_BUILD_CORE)
  find_program(CARGO_EXECUTABLE cargo)
  if(NOT CARGO_EXECUTABLE)
    message(FATAL_ERROR "cargo was not found. Install Rust with rustup before building relaxed_ik_ros2, or configure with -DRELAXED_IK_BUILD_CORE=OFF and build relaxed_ik_core manually.")
  endif()

  add_custom_target(relaxed_ik_core ALL
    COMMAND ${CARGO_EXECUTABLE} build --quiet --manifest-path ${CMAKE_CURRENT_SOURCE_DIR}/relaxed_ik_core/Cargo.toml
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/relaxed_ik_core
    COMMENT "Building relaxed_ik_core Rust shared library"
    VERBATIM
  )
endif()

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/EEPoseGoals.msg"
  "msg/EEVelGoals.msg"
  "srv/IKPose.srv"
  "srv/IKVelocity.srv"
  DEPENDENCIES std_msgs geometry_msgs builtin_interfaces
)

install(
  DIRECTORY launch relaxed_ik_core rviz config
  DESTINATION share/${PROJECT_NAME}
  PATTERN "target" EXCLUDE
)

install(
  PROGRAMS
    scripts/relaxed_ik_rust.py
    scripts/relaxed_ik_batch_performance.py
    scripts/rviz_viewer.py
    scripts/keyboard_input.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  FILES
    scripts/kdl_parser.py
    scripts/robot.py
    scripts/transformations.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  FILES ${CMAKE_CURRENT_SOURCE_DIR}/relaxed_ik_core/target/debug/librelaxed_ik_lib.so
  DESTINATION share/${PROJECT_NAME}/relaxed_ik_core/target/debug
  OPTIONAL
)

install(
  FILES ${CMAKE_CURRENT_SOURCE_DIR}/relaxed_ik_core/target/release/librelaxed_ik_lib.so
  DESTINATION share/${PROJECT_NAME}/relaxed_ik_core/target/release
  OPTIONAL
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
