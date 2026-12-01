#!/bin/sh
# Builds the programs into ./build with g++ (C++17) on Linux or macOS: sh build.sh
# (On Windows use build.ps1, which was used for the paper; CMakeLists.txt is an alternative.)
set -e
cd "$(dirname "$0")"
mkdir -p build
for app in drdp_check drdp_greedy drdp_ls drdp_convert; do
  g++ -std=c++17 -O2 -Isrc "apps/$app.cpp" src/graph.cpp src/drdf.cpp src/greedy.cpp \
      src/reduce.cpp src/ls.cpp -o "build/$app"
  echo "built build/$app"
done
