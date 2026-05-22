cmake_minimum_required(VERSION 3.16)
project(stampede)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch scripts
  DESTINATION share/${PROJECT_NAME}
  USE_SOURCE_PERMISSIONS
  PATTERN "*.launch" EXCLUDE
)

install(
  DIRECTORY src/Stampede
  DESTINATION share/${PROJECT_NAME}/src
  USE_SOURCE_PERMISSIONS
)

install(
  PROGRAMS
    scripts/stampede_batch_performance.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY scripts/stampede_support
  DESTINATION lib/${PROJECT_NAME}
  USE_SOURCE_PERMISSIONS
)

install(
  PROGRAMS
    src/stampede_batch_ik.jl
  DESTINATION share/${PROJECT_NAME}/src
)

ament_package()
