// Offline RGB-D feeder for ORB-SLAM3 v1.0, using its GPLv3 System API.
// See the upstream LICENSE in the pinned checkout.
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "System.h"

namespace {
const char* state_name(int state) {
    using T = ORB_SLAM3::Tracking;
    switch (state) {
        case T::SYSTEM_NOT_READY: return "SYSTEM_NOT_READY";
        case T::NO_IMAGES_YET: return "NO_IMAGES_YET";
        case T::NOT_INITIALIZED: return "NOT_INITIALIZED";
        case T::OK: return "OK";
        case T::RECENTLY_LOST: return "RECENTLY_LOST";
        case T::LOST: return "LOST";
        case T::OK_KLT: return "OK_KLT";
        default: return "UNKNOWN";
    }
}

void run(const std::string& input, const std::string& output, const std::string& vocabulary,
         int limit) {
    const std::string settings = input + "/camera.yaml";
    cv::FileStorage config(settings, cv::FileStorage::READ);
    if (!config.isOpened())
        throw std::runtime_error("cannot open " + settings);
    const bool wants_rgb = static_cast<int>(config["Camera.RGB"]) == 1;
    const cv::Size size(config["Camera.width"], config["Camera.height"]);
    std::ifstream feed(input + "/feed.txt");
    std::ofstream log(output + "/tracker.csv");
    if (!feed || !log)
        throw std::runtime_error("cannot open feed.txt or tracker.csv");
    log << "input_index,source_frame,timestamp_ns,state,state_name,track_ms,pose_valid,"
           "map_id,active_map_resets,x_m,y_m,z_m,qx,qy,qz,qw\n" << std::flush;
    cv::setNumThreads(1);
    ORB_SLAM3::System slam(vocabulary, settings, ORB_SLAM3::System::RGBD, false);
    bool complete = false;
    try {
        using Clock = std::chrono::steady_clock;
        auto release = Clock::now();
        int index = 0, source_frame = 0, count = 0;
        std::int64_t timestamp_ns = 0;
        double seconds = 0.0, previous = -1.0;
        std::string rgb_path, depth_path;
        while ((limit == 0 || count < limit) &&
               (feed >> index >> source_frame >> timestamp_ns >> seconds >> rgb_path >> depth_path)) {
            if (index != count || seconds <= previous)
                throw std::runtime_error("unexpected feed index or timestamp");
            cv::Mat rgb = cv::imread(input + "/" + rgb_path, cv::IMREAD_COLOR);
            const cv::Mat depth = cv::imread(input + "/" + depth_path, cv::IMREAD_UNCHANGED);
            if (rgb.type() != CV_8UC3 || depth.type() != CV_16UC1 ||
                rgb.size() != size || depth.size() != size)
                throw std::runtime_error("invalid RGB/depth image at frame " + std::to_string(source_frame));
            if (wants_rgb)
                cv::cvtColor(rgb, rgb, cv::COLOR_BGR2RGB);
            if (count > 0) {
                release += std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(seconds - previous));
                std::this_thread::sleep_until(release);
            } else {
                release = Clock::now();
            }
            const auto start = Clock::now();
            const Sophus::SE3f tcw = slam.TrackRGBD(rgb, depth, seconds, {}, rgb_path);
            const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
            const auto state = slam.GetTrackingState();
            const bool valid = state == ORB_SLAM3::Tracking::OK &&
                               slam.HasTrackingPose() && tcw.matrix().allFinite();
            log << std::setprecision(10) << index << ',' << source_frame << ',' << timestamp_ns
                << ',' << state << ',' << state_name(state) << ',' << elapsed.count() << ','
                << valid << ',' << slam.ObservedMapId() << ',' << slam.AppliedActiveMapResets();
            if (valid) {
                const auto twc = tcw.inverse();
                const auto p = twc.translation();
                const auto q = twc.unit_quaternion();
                log << ',' << p.x() << ',' << p.y() << ',' << p.z() << ','
                    << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w();
            } else {
                log << ",,,,,,,";
            }
            log << '\n' << std::flush;
            previous = seconds;
            ++count;
        }
        complete = count > 0 && (feed.eof() || (limit > 0 && count == limit));
    } catch (...) {
        slam.Shutdown();
        slam.WaitForWorkers();
        throw;
    }
    slam.Shutdown();
    slam.WaitForWorkers();
    if (slam.HasExportableKeyFrames()) {
        slam.SaveTrajectoryTUM(output + "/CameraTrajectory.txt");
        slam.SaveKeyFrameTrajectoryTUM(output + "/KeyFrameTrajectory.txt");
    } else {
        std::ofstream(output + "/CameraTrajectory.txt").close();
        std::ofstream(output + "/KeyFrameTrajectory.txt").close();
    }
    if (!complete || !log)
        throw std::runtime_error("incomplete feed or tracker log");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        std::cerr << "usage: orbslam3-rgbd INPUT OUTPUT VOCABULARY [FRAME_LIMIT]\n";
        return 2;
    }
    try {
        run(argv[1], argv[2], argv[3], argc == 5 ? std::stoi(argv[4]) : 0);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
