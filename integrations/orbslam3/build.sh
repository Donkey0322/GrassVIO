#!/bin/sh
set -eu

jobs="$1"

# Keep the upstream library and replace only build flags and observability hooks.
sed -i -e 's/-march=native//g' -e 's/-std=c++11/-std=c++17/g' \
    CMakeLists.txt Thirdparty/DBoW2/CMakeLists.txt Thirdparty/g2o/CMakeLists.txt
sed -i 's/-O3/-O2/g' CMakeLists.txt
# C++17 removed incrementing bool; the older operator set the flag to true.
sed -i 's/mnFullBAIdx++;/mnFullBAIdx = true;/g' src/LoopClosing.cc
sed -i '/    int GetTrackingState();/a\    bool HasTrackingPose() const;\n    unsigned long ObservedMapId();\n    unsigned long AppliedActiveMapResets() const { return activeMapResets; }\n    bool HasExportableKeyFrames();\n    void WaitForWorkers();' include/System.h
sed -i '/    Atlas\* mpAtlas;/a\    unsigned long activeMapResets = 0;' include/System.h
# Increment only when TrackRGBD actually applies the queued reset.
sed -i '/^Sophus::SE3f System::TrackRGBD(/,/^Sophus::SE3f System::TrackMonocular(/{ /mpTracker->ResetActiveMap();/a\            ++activeMapResets;
}' src/System.cc
cat >> src/System.cc <<'CPP'

bool ORB_SLAM3::System::HasTrackingPose() const
{
    return mpTracker->mCurrentFrame.isSet();
}

unsigned long ORB_SLAM3::System::ObservedMapId()
{
    return mpAtlas->GetCurrentMap()->GetId();
}

bool ORB_SLAM3::System::HasExportableKeyFrames()
{
    return !mpAtlas->GetAllKeyFrames().empty();
}

void ORB_SLAM3::System::WaitForWorkers()
{
    mptLocalMapping->join();
    mptLoopClosing->join();
    while (mpLoopCloser->isRunningGBA())
        usleep(5000);
}
CPP

cmake -S Thirdparty/DBoW2 -B Thirdparty/DBoW2/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build Thirdparty/DBoW2/build -j "$jobs"
tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary

# Bundle mem-heavy graph optimization with the retained mapping and loop closure.
cat >> CMakeLists.txt <<'CMAKE'

target_compile_options(ORB_SLAM3 PRIVATE -O1)
add_dependencies(ORB_SLAM3 g2o)
add_executable(grassvio_rgbd /opt/grassvio/rgbd_headless.cc)
set_target_properties(grassvio_rgbd PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_link_libraries(grassvio_rgbd ORB_SLAM3)
CMAKE
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build --target grassvio_rgbd -j "$jobs"
install -m 755 build/grassvio_rgbd /usr/local/bin/orbslam3-rgbd
