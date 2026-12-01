cmake_minimum_required(VERSION 3.16)
project(drdp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(drdpcore STATIC src/graph.cpp src/drdf.cpp src/greedy.cpp src/reduce.cpp src/ls.cpp)
target_include_directories(drdpcore PUBLIC src)
if(MSVC)
  target_compile_options(drdpcore PRIVATE /W4)
else()
  target_compile_options(drdpcore PRIVATE -Wall -Wextra -Wpedantic)
endif()

set(app_extra_sources "")
if(MINGW)
  # UTF-8 code page manifest: non-ASCII paths on the command line work on Windows.
  enable_language(RC)
  set(app_extra_sources src/utf8.rc)
endif()

foreach(app drdp_check drdp_greedy drdp_ls drdp_convert)
  add_executable(${app} apps/${app}.cpp ${app_extra_sources})
  target_link_libraries(${app} PRIVATE drdpcore)
endforeach()
