#include "core/loop_closing/structure_search.h"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <map>
#include "utils/pointcloud_utils.h"

namespace lightning {
namespace {
constexpr double pitch = .85;

bool SupportFrame(const CloudPtr& surface, SE3& frame) {
    if (surface->size() < 150) return false;
    const auto samples = VoxelGrid(surface, .18f);
    if (samples->size() < 80) return false;
    // Fit z = ax + by + c by iteratively reweighted least squares. This
    // gives a local seed even on a slope, with bounded influence of obstacles.
    Vec3d p = Vec3d::Zero();
    for (double sigma : {0., .32, .225, .15, .10, .08, .06, .04}) {
        Mat3d H = Mat3d::Zero();
        Vec3d b = Vec3d::Zero();
        for (const auto& x : *samples) {
            const Vec3d a(x.x, x.y, 1.);
            const double r = sigma > 0 ? (x.z - a.dot(p)) / sigma : 0.;
            const double w = 1. / (1. + r * r);
            H.noalias() += w * a * a.transpose();
            b.noalias() += (w * x.z) * a;
        }
        if (H.determinant() < 1e-5) return false;
        p = H.ldlt().solve(b);
        if (!p.allFinite()) return false;
    }
    const Vec3d n = Vec3d(-p.x(), -p.y(), 1.).normalized();
    if (n.z() < .8) return false;
    const double height = n.z() * p.z();
    size_t count = 0;
    for (const auto& x : *samples) if (std::abs(n.dot(ToVec3d(x)) - height) < .12) ++count;
    if (count < samples->size() * .7) return false;
    const Vec3d axis = n.cross(Vec3d::UnitZ());
    const double angle = std::atan2(axis.norm(), n.z());
    const SO3 rotation = SO3::exp(axis * (angle / std::max(1e-12, axis.norm())));
    frame = SE3(rotation, Vec3d(0., 0., -height));
    return true;
}
}  // namespace

bool SearchView::Build(const std::vector<Keyframe::Ptr>& kfs, int anchor, int first, int last) {
    const SE3 center = kfs[anchor]->GetOptPose();
    points.reset(new PointCloudType);
    CloudPtr support(new PointCloudType);
    // Both neighborhoods use the same axes. Use only near returns for
    // fitting the local dominant surface, but retain distant structures.
    for (int i = first; i <= last; ++i) {
        const auto& k = kfs.at(i);
        const auto state = k->GetState();
        const SE3 pose = k->GetOptPose() * SE3(state.offset_R_lidar_, state.offset_t_lidar_);
        const auto R = pose.so3().matrix().cast<float>().eval();
        const auto t = (pose.translation() - center.translation()).cast<float>().eval();
        for (const auto& x : *k->GetCloud()) {
            const double r2 = x.getVector3fMap().squaredNorm();
            if (!(r2 > 1.05 * 1.05 && r2 < 55 * 55)) continue;
            PointType y = x;
            y.getVector3fMap() = R * x.getVector3fMap() + t;
            y.data[3] = 1.f;
            y.timestamp = 0.;
            if (r2 < 81 && x.z < -.1 && x.z > -2.) support->push_back(y);
            if (r2 > 1.25 * 1.25) points->push_back(y);
        }
    }
    if (!SupportFrame(support, frame)) return false;
    CloudPtr detail(new PointCloudType);
    const auto R = frame.so3().matrix().cast<float>().eval();
    const auto t = frame.translation().cast<float>().eval();
    for (auto& p : *points) {
        p.getVector3fMap() = (R * p.getVector3fMap() + t).eval();
        if (p.z > .45 && p.z < 8.) detail->push_back(p);
    }
    if (detail->size() < 60) return false;
    const auto cells = VoxelGrid(detail, pitch);
    struct Column {
        Vec2d xy = Vec2d::Zero();
        int count = 0;
    };
    std::map<std::pair<int, int>, Column> grid;
    for (const auto& p : *cells) {
        auto& c = grid[{int(std::floor(p.x / pitch)), int(std::floor(p.y / pitch))}];
        c.xy += Vec2d(p.x, p.y);
        ++c.count;
    }
    // Uniform subsampling in sorted cell order bounds the voting workload.
    const size_t stride = std::max<size_t>(1, (grid.size() + 849) / 850);
    size_t index = 0;
    columns.clear();
    for (const auto& e : grid) {
        if ((index++ % stride) != 0) continue;
        const auto& c = e.second;
        columns.emplace_back(c.xy.x() / c.count, c.xy.y() / c.count, std::sqrt(std::min(5, c.count)));
    }
    return columns.size() >= 35;
}

std::vector<SE3> StructureSeeds(const SearchView& target, const SearchView& source, const Vec3d& prediction,
                                double radius) {
    // Correlate well-separated columns instead of repeatedly counting
    // coincident samples from the same patch of road.
    const Vec3d d = target.frame.so3() * prediction;
    const int extent = std::min(32, int(std::ceil(radius / pitch)) + 1);
    const int side = 2 * extent + 1;
    constexpr int half = 12, angles = 2 * half + 1;
    constexpr double step = 2. * M_PI / 180.;
    std::vector<float> votes(side * side * angles, 0.);
    for (int i = 0; i < angles; ++i) {
        const double angle = (i - half) * step;
        const double a = std::cos(angle), b = std::sin(angle);
        for (const auto& p : source.columns) {
            const double x = a * p.x() - b * p.y() + d.x();
            const double y = b * p.x() + a * p.y() + d.y();
            for (const auto& q : target.columns) {
                const int u = extent + int(std::nearbyint((q.x() - x) / pitch));
                const int v = extent + int(std::nearbyint((q.y() - y) / pitch));
                if (u < 0 || v < 0 || u >= side || v >= side) continue;
                votes[(i * side + v) * side + u] += q.z() * p.z();
            }
        }
    }
    std::vector<float> tmp(votes.size());
    for (int stride : {1, side, side * side}) {
        const int length = stride == side * side ? angles : side;
        const float w = stride == side * side ? .25f : .36f;
        for (int i = 0; i < int(votes.size()); ++i) {
            const int x = i / stride % length;
            tmp[i] = votes[i] + w * ((x ? votes[i - stride] : 0.f) + (x + 1 < length ? votes[i + stride] : 0.f));
        }
        votes.swap(tmp);
    }
    std::vector<SE3> seeds;
    for (int k = 0; k < 3; ++k) {
        int best = -1;
        float max_vote = 0.;
        for (int i = 0; i < int(votes.size()); ++i) {
            if (votes[i] <= max_vote) continue;
            const int u = i % side - extent, v = i / side % side - extent;
            if (pitch * pitch * (u * u + v * v) > (radius + 1.) * (radius + 1.)) continue;
            best = i;
            max_vote = votes[i];
        }
        if (best < 0) break;
        const int u = best % side, v = best / side % side, a = best / (side * side);
        seeds.emplace_back(SO3::exp(Vec3d(0., 0., (a - half) * step)),
                           Vec3d(d.x() + pitch * (u - extent), d.y() + pitch * (v - extent), 0.));
        for (int i = std::max(0, a - 3); i <= std::min(angles - 1, a + 3); ++i)
            for (int y = std::max(0, v - 3); y <= std::min(side - 1, v + 3); ++y)
                for (int x = std::max(0, u - 3); x <= std::min(side - 1, u + 3); ++x)
                    votes[(i * side + y) * side + x] = 0.f;
    }
    return seeds;
}
}  // namespace lightning
