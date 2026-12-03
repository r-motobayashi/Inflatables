# CMake generated Testfile for 
# Source directory: /Users/ryosukemotobayashi/Inflatables/mesh_plane_cut
# Build directory: /Users/ryosukemotobayashi/Inflatables/build-py310/mesh_plane_cut
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(mesh_plane_cut_geometry "/Users/ryosukemotobayashi/Inflatables/build-py310/mesh_plane_cut/mesh_plane_cut_tests")
set_tests_properties(mesh_plane_cut_geometry PROPERTIES  _BACKTRACE_TRIPLES "/Users/ryosukemotobayashi/Inflatables/mesh_plane_cut/CMakeLists.txt;34;add_test;/Users/ryosukemotobayashi/Inflatables/mesh_plane_cut/CMakeLists.txt;0;")
add_test(mesh_plane_cut_cli "/Users/ryosukemotobayashi/miniconda3/bin/python3.13" "/Users/ryosukemotobayashi/Inflatables/mesh_plane_cut/tests/test_cli.py" "/Users/ryosukemotobayashi/Inflatables/build-py310/mesh_plane_cut/mesh_plane_cut")
set_tests_properties(mesh_plane_cut_cli PROPERTIES  _BACKTRACE_TRIPLES "/Users/ryosukemotobayashi/Inflatables/mesh_plane_cut/CMakeLists.txt;36;add_test;/Users/ryosukemotobayashi/Inflatables/mesh_plane_cut/CMakeLists.txt;0;")
