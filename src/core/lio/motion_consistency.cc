#include "core/lio/motion_consistency.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>
#include <glog/logging.h>

namespace lightning {
namespace {
SE3 SensorPose(const NavState& state) {
    return state.GetPose() * SE3(state.offset_R_lidar_, state.offset_t_lidar_);
}
}  // namespace

void MotionConsistency::Predict(const PointCloudType& scan, const NavState& prior, double timestamp) {
    while (!history_.empty() && (timestamp - history_.front().time > .85 || history_.size() >= 12))
        history_.pop_front();
    weights_.clear();
    const SE3 sensor = SensorPose(prior);
    const Vec3d up = sensor.so3().inverse() * (-prior.grav_.vec_).normalized().eval();
    // Estimate a local base level for segmentation only. Do not prescribe
    // the height or direction of any surface in the pose estimation.
    std::vector<double> heights;
    for (const auto& point : scan) {
        const Vec3d p = point.getVector3fMap().cast<double>();
        if (p.squaredNorm() < 49. && p.dot(up) < -.20) heights.push_back(p.dot(up));
    }
    if (heights.size() < 40) return;
    auto middle = heights.begin() + heights.size() / 2;
    std::nth_element(heights.begin(), middle, heights.end());
    const double base = *middle;
    const int support = std::count_if(heights.begin(), heights.end(), [base](double z) {
        return std::abs(z - base) < .15;
    });
    if (support < int(heights.size() / 2)) return;
    const Vec3d ex = up.unitOrthogonal(), ey = up.cross(ex);
    using Cell = std::pair<int, int>;
    std::map<Cell, std::vector<size_t>> cells;
    for (size_t i = 0; i < scan.size(); ++i) {
        const Vec3d p = scan[i].getVector3fMap().cast<double>();
        const double range = p.squaredNorm();
        if (!(range > 1. && range < 400. && p.dot(up) > base + .30)) continue;
        cells[{int(std::floor(p.dot(ex) / .45)), int(std::floor(p.dot(ey) / .45))}].push_back(i);
    }

    Frame current{timestamp, {}};
    int moving = 0;
    while (!cells.empty()) {
        std::vector<Cell> todo{cells.begin()->first};
        std::vector<size_t> indices;
        while (!todo.empty()) {
            const auto cell = todo.back();
            todo.pop_back();
            auto it = cells.find(cell);
            if (it == cells.end()) continue;
            indices.insert(indices.end(), it->second.begin(), it->second.end());
            cells.erase(it);
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    todo.emplace_back(cell.first + dx, cell.second + dy);
        }
        if (indices.size() < 6) continue;
        Vec3d sum = Vec3d::Zero(), low = Vec3d::Constant(1e6), high = -low;
        for (auto i : indices) {
            const Vec3d p = scan[i].getVector3fMap().cast<double>();
            const Vec3d q(p.dot(ex), p.dot(ey), p.dot(up));
            sum += p;
            low = low.cwiseMin(q);
            high = high.cwiseMax(q);
        }
        const Vec3d extent = high - low;
        if (extent.z() < .36 || extent.head<2>().norm() > 3.2) continue;
        current.objects.push_back({sum / indices.size(), extent.z(), indices.size()});
        const auto& c = current.objects.back();
        const Vec3d prediction = sensor * c.center;

        // Compare to at least two older centroids, in the predicted frame
        // before the current scan can pull the pose towards a moving object.
        Vec3d velocity = Vec3d::Zero();
        double square = 0.;
        int matches = 0;
        for (const auto& frame : history_) {
            const double dt = timestamp - frame.time;
            if (dt < .30) continue;
            const Component* nearest = nullptr;
            double best = 4. * dt;
            for (const auto& prev : frame.objects) {
                if (std::abs(c.height - prev.height) > .8 || prev.count > 5 * c.count || c.count > 5 * prev.count)
                    continue;
                const double d = (prediction - prev.center).norm();
                if (d < best) {
                    best = d;
                    nearest = &prev;
                }
            }
            if (!nearest) continue;
            const Vec3d estimate = (prediction - nearest->center) / dt;
            velocity += estimate;
            square += estimate.squaredNorm();
            ++matches;
        }
        if (matches < 2) continue;
        velocity /= matches;
        const double speed2 = velocity.squaredNorm();
        const double spread = std::max(0., square / matches - speed2);
        if (speed2 < .25 || speed2 < 4. * spread) continue;
        if (weights_.empty()) weights_.assign(scan.size(), 1.f);
        // Inflate measurement variance with uncertainty due to displacement
        // since the previous correction. Keep all returns in the keyframe.
        const double dt = timestamp - history_.back().time;
        const float weight = std::sqrt(.001 / (.001 + dt * dt * speed2));
        for (auto i : indices) weights_[i] = weight;
        moving += indices.size();
    }
    if (moving) LOG(INFO) << "Moving patch points: " << moving << " of " << scan.size();
    history_.push_back(std::move(current));
}

void MotionConsistency::Correct(const NavState& state) {
    if (history_.empty() || history_.back().time != state.timestamp_) return;
    const SE3 pose = SensorPose(state);
    for (auto& object : history_.back().objects) object.center = pose * object.center;
}
}  // namespace lightning
