#include "core/loop_closing/loop_closing.h"

#include <algorithm>
#include <cmath>

#include "core/robust_kernel/huber.h"
#include "core/types/edge_se3_prior.h"

namespace lightning {
namespace {
double Median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return .5 * (values[(values.size() - 1) / 2] + values[values.size() / 2]);
}
}  // namespace

void LoopClosing::UpdateHeading() {
    // Use only previously accepted registrations. A candidate cannot
    // calibrate its own heading reference before its graph consistency test.
    for (auto& edge : heading_) {
        if (edge) edge->SetLevel(1);
    }
    if (edge_loops_.size() < 5 || all_keyframes_.front()->GetAttitude().isZero()) return;

    std::vector<double> rates, angles, spans, tilt;
    for (const auto& edge : edge_loops_) {
        if (edge->Level() != 0 || edge->GetRobustKernel()) continue;
        const auto& a = all_keyframes_[edge->GetVertex(0)->GetId()];
        const auto& b = all_keyframes_[edge->GetVertex(1)->GetId()];
        if (a->GetAttitude().isZero() || b->GetAttitude().isZero()) continue;
        const double dt = b->GetTimestamp() - a->GetTimestamp();
        if (!(dt > 0.)) continue;
        const SO3 qa{Quatd(a->GetAttitude())}, qb{Quatd(b->GetAttitude())};
        // Q_k = Rz(rate * t_k) D R_k. The unknown alignment D cancels in
        // Q_j R_ij^-1 Q_i^-1. The residual twist is in the driver's frame.
        const Vec3d error = (qb * edge->GetMeasurement().so3().inverse() * qa.inverse()).log();
        if (!error.allFinite() || error.head<2>().norm() > .08) continue;
        rates.push_back(error.z() / dt);
        tilt.push_back(error.head<2>().norm());
        angles.push_back(error.z());
        spans.push_back(dt);
    }
    if (rates.size() < 5) return;
    const double rate = Median(rates);
    for (size_t i = 0; i < rates.size(); ++i) angles[i] -= rate * spans[i];
    const double center = Median(angles);
    for (double& value : angles) value = std::abs(value - center);
    const double sigma = std::max(2. * options_.loop_rot_noise_, 1.4826 * Median(angles));
    if (std::abs(rate) > .02 || sigma > .035 || std::abs(center) > .035) return;
    const double tilt_sigma = std::max(2. * sigma, Median(tilt));

    const auto& first = all_keyframes_.front();
    const SO3 alignment = first->GetLIOPose().so3() * SO3(Quatd(first->GetAttitude())).inverse();
    heading_.resize(kf_vert_.size());
    size_t count = 0;
    for (size_t i = 1; i < heading_.size(); ++i) {
        const auto& kf = all_keyframes_[i];
        if (kf->GetAttitude().isZero()) continue;
        const SO3 q{Quatd(kf->GetAttitude())};
        const double dt = kf->GetTimestamp() - first->GetTimestamp();
        const SO3 target = alignment * SO3::exp((-rate * dt) * Vec3d::UnitZ()) * q;
        // Decompose the right perturbation into the driver vertical and
        // its orthogonal complement. The weaker tilt measurement keeps
        // the optimizer from explaining horizontal drift by rolling the
        // whole trajectory. Translation has zero information here.
        const Vec3d axis = q.inverse() * Vec3d::UnitZ().eval();
        const Mat3d twist = axis * axis.transpose();
        Mat6d info = Mat6d::Zero();
        info.bottomRightCorner<3, 3>() = twist / (sigma * sigma) +
                                          (Mat3d::Identity() - twist) / (tilt_sigma * tilt_sigma);
        auto& e = heading_[i];
        if (!e) {
            e = std::make_shared<miao::EdgeSE3Prior>();
            e->SetVertex(0, kf_vert_[i]);
            auto robust = std::make_shared<miao::RobustKernelHuber>();
            robust->SetDelta(2.);
            e->SetRobustKernel(robust);
            optimizer_->AddEdge(e);
        }
        e->SetMeasurement(SE3(target, Vec3d::Zero()));
        e->SetInformation(info);
        e->SetLevel(0);
        ++count;
    }
    LOG(INFO) << "Heading cues: " << count << " calibrated by " << rates.size()
              << " active loops, rate (rad/s) " << rate << " scatter (rad) " << sigma << " tilt " << tilt_sigma;
}
}  // namespace lightning
