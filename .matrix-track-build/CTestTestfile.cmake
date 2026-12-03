# CMake generated Testfile for 
# Source directory: /home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake
# Build directory: /home/runner/work/CMSIS-DSP/CMSIS-DSP/.matrix-track-build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[MatrixTrackGF16]=] "/usr/bin/python3.12" "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/suite_status.py" "--" "/home/runner/work/CMSIS-DSP/CMSIS-DSP/.matrix-track-build/MatrixTrackGF16")
set_tests_properties([=[MatrixTrackGF16]=] PROPERTIES  _BACKTRACE_TRIPLES "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;374;add_test;/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;406;add_dsp_test_suite;/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;0;")
add_test([=[planted_failure_control]=] "/usr/bin/python3.12" "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/suite_status.py" "--expect-failures" "--" "/home/runner/work/CMSIS-DSP/CMSIS-DSP/.matrix-track-build/planted_failure_control")
set_tests_properties([=[planted_failure_control]=] PROPERTIES  _BACKTRACE_TRIPLES "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;374;add_test;/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;424;add_dsp_test_suite;/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;0;")
add_test([=[framework_nan_control]=] "/home/runner/work/CMSIS-DSP/CMSIS-DSP/.matrix-track-build/framework_nan_control")
set_tests_properties([=[framework_nan_control]=] PROPERTIES  FAIL_REGULAR_EXPRESSION "NAN-CONTROL FAIL;E: HardFault" PASS_REGULAR_EXPRESSION "NAN-CONTROL PASS" _BACKTRACE_TRIPLES "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;477;add_test;/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;0;")
add_test([=[suite_status_selftest]=] "/usr/bin/python3.12" "-m" "unittest" "-v" "test_suite_status" "test_generate_suite" "test_host_coverage" "test_decode_gcov" "test_variants")
set_tests_properties([=[suite_status_selftest]=] PROPERTIES  ENVIRONMENT "CMAKE_COMMAND=/usr/local/bin/cmake" WORKING_DIRECTORY "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake" _BACKTRACE_TRIPLES "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;508;add_test;/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;0;")
add_test([=[coverage_inventory_selftest]=] "/usr/bin/python3.12" "-m" "unittest" "-v" "test_inventory" "test_ci_plan")
set_tests_properties([=[coverage_inventory_selftest]=] PROPERTIES  WORKING_DIRECTORY "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing//coverage" _BACKTRACE_TRIPLES "/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;515;add_test;/home/runner/work/CMSIS-DSP/CMSIS-DSP/Testing/cmake/CMakeLists.txt;0;")
subdirs("dsp")
