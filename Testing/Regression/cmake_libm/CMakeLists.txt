# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.14)
project(libmConsumer C)
get_filename_component(DSP "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
add_subdirectory("${DSP}" cmsisdsp)
add_executable(consumer consumer.c)
# CMSISDSP alone: the C library math it needs must come with it.
target_link_libraries(consumer PRIVATE CMSISDSP)
