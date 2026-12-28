#include "core/loop_closing/loop_closing.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <utility>

namespace lightning {
namespace {
Mat6d Noise(double position, double rotation) {
    Mat6d q = Mat6d::Zero();
    q.diagonal().head<3>().setConstant(position * position);
    // EdgeSE3 stores the imaginary quaternion part, the tangent uses radians.
    q.diagonal().tail<3>().setConstant(4. * rotation * rotation);
    return q;
}
}  // namespace

bool LoopClosing::SeparatesModes(const LoopCandidate& candidate, const SE3& best, const SE3& other) const {
    // An isolated ambiguous match cannot disambiguate itself. Build short
    // cycles using previously accepted measurements and raw relative motion.
    // Each cycle i -> a -> b -> j has two disjoint odometry intervals.
    const int i = int(candidate.idx1_), j = int(candidate.idx2_);
    std::vector<std::pair<int, size_t>> paths;
    for (size_t k = 0; k < edge_loops_.size(); ++k) {
        const auto& e = edge_loops_[k];
        if (e->Level() != 0 || e->GetRobustKernel()) continue;
        const int a = e->GetVertex(0)->GetId(), b = e->GetVertex(1)->GetId();
        if (std::max(i, a) >= b || b >= j) continue;
        paths.emplace_back(std::abs(i - a) + j - b, k);
    }
    if (paths.size() < 2) return false;
    std::sort(paths.begin(), paths.end());

    const Mat6d motion = Noise(options_.motion_trans_noise_, options_.motion_rot_noise_);
    const Mat6d registration = Noise(options_.loop_trans_noise_, options_.loop_rot_noise_);
    int checked = 0, last = -1;
    bool separated = false;
    for (const auto& path : paths) {
        const auto& edge = edge_loops_[path.second];
        const int a = edge->GetVertex(0)->GetId(), b = edge->GetVertex(1)->GetId();
        if (b == last) continue;
        last = b;
        SE3 prediction;
        Mat6d covariance = Mat6d::Zero();
        auto append = [&](const SE3& step, const Mat6d& noise) {
            // With right perturbations, changing the endpoint transports all
            // earlier errors by Ad(step^-1), including the translation lever.
            const Mat6d A = step.inverse().Adj();
            covariance = (A * covariance * A.transpose() + noise).eval();
            prediction = prediction * step;
        };
        auto traverse = [&](int start, int end) {
            const int dir = start < end ? 1 : -1;
            for (int u = start; u != end; u += dir) {
                const SE3 step = all_keyframes_[u]->GetLIOPose().inverse() * all_keyframes_[u + dir]->GetLIOPose();
                if (dir > 0) {
                    append(step, motion);
                } else {
                    const Mat6d A = step.inverse().Adj();
                    append(step, A * motion * A.transpose());
                }
            }
        };
        traverse(i, a);
        append(edge->GetMeasurement(), registration);
        traverse(b, j);
        const Eigen::LDLT<Mat6d> solver(covariance + registration);
        if (solver.info() != Eigen::Success || !solver.isPositive()) return false;
        auto cost = [&](const SE3& fit) {
            const Vec6d residual = (prediction.inverse() * fit).log();
            return residual.dot(solver.solve(residual));
        };
        const double preferred = cost(best), rival = cost(other);
        LOG(INFO) << "Loop cycle " << i << " -> " << j << " via " << a << " -> " << b
                  << " distances squared " << preferred << " vs " << rival;
        // Nearby cycles can share measurements. Test each separately, never
        // accumulate confidence by treating them as statistically independent.
        if (!(std::isfinite(rival) && preferred <= options_.rk_loop_th_ && rival > options_.rk_loop_th_)) return false;
        if (rival > 3. * options_.rk_loop_th_) separated = true;
        if (++checked == 2) return separated;
    }
    return false;
}
}  // namespace lightning
