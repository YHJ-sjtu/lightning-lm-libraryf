#include "core/loop_closing/submap_registration.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <pcl/registration/ndt.h>
#include <pcl/search/kdtree.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <glog/logging.h>
#include "utils/pointcloud_utils.h"
#include "core/loop_closing/structure_search.h"

namespace lightning {
namespace {

// Use the current map axes with a separate origin at each IMU. A large
// world coordinate should never determine the precision of an ICP solve.
CloudPtr Neighborhood(const std::vector<Keyframe::Ptr>& kfs, int first, int last, const Vec3d& center) {
    CloudPtr out(new PointCloudType);
    for (int id = std::max(0, first); id <= last; ++id) {
        const auto& k = kfs[id];
        const auto state = k->GetState();
        const SE3 pose = k->GetOptPose() * SE3(state.offset_R_lidar_, state.offset_t_lidar_);
        const Mat3f R = pose.so3().matrix().cast<float>();
        const Vec3f t = (pose.translation() - center).cast<float>();
        for (const auto& p : *k->GetCloud()) {
            const float r2 = p.getVector3fMap().squaredNorm();
            if (!(r2 > 1.25f * 1.25f && r2 < 40.f * 40.f)) continue;
            PointType q;
            q.getVector3fMap() = R * p.getVector3fMap() + t;
            q.data[3] = 1.f;
            q.intensity = p.intensity;
            q.timestamp = 0.;
            out->push_back(q);
        }
    }
    return out;
}

// Translation votes are a coarse initialization, not measurements. Try
// distinct maxima to avoid explaining a flat surface by a single alignment.
std::vector<Vec3d> Peaks(const CloudPtr& reference, const CloudPtr& scan, const Vec3d& predicted, double limit) {
    constexpr int radius = 20, n = 2 * radius + 1;
    constexpr double size = 1.1;
    const auto target = VoxelGrid(reference, size);
    const auto source = VoxelGrid(scan, size);
    std::vector<float> votes(n * n * n, 0.f);
    const size_t step = std::max<size_t>(1, (source->size() + 799) / 800);
    for (size_t j = 0; j < source->size(); j += step) {
        const Vec3f x = source->points[j].getVector3fMap();
        for (const auto& p : *target) {
            const Vec3f v = (p.getVector3fMap() - x) * float(1. / size);
            const int a = int(std::nearbyint(v[0])) + radius;
            const int b = int(std::nearbyint(v[1])) + radius;
            const int c = int(std::nearbyint(v[2])) + radius;
            if (a < 0 || a >= n || b < 0 || b >= n || c < 0 || c >= n) continue;
            votes[(c * n + b) * n + a] += 1;
        }
    }
    // Smooth the vote volume using a compact, separable kernel.
    std::vector<float> tmp(votes.size());
    for (const int d : {1, n, n * n}) {
        for (int i = 0; i < int(votes.size()); ++i) {
            const int x = i / d % n;
            tmp[i] = votes[i] + .3f * ((x > 0 ? votes[i - d] : 0.f) + (x + 1 < n ? votes[i + d] : 0.f));
        }
        votes.swap(tmp);
    }
    std::vector<Vec3d> result;
    for (int peak = 0; peak < 2; ++peak) {
        float best = 0.f;
        Vec3d center = Vec3d::Zero();
        for (int i = 0; i < int(votes.size()); ++i) {
            if (votes[i] <= best) continue;
            Vec3d t = size * Vec3d(i % n - radius, i / n % n - radius, i / (n * n) - radius);
            if ((t - predicted).norm() > limit + 1.5) continue;
            if (!result.empty() && (t - result.front()).squaredNorm() < 9) continue;
            center = t;
            best = votes[i];
        }
        if (best > 0) result.push_back(center);
    }
    if (result.empty() || (result.front() - predicted).norm() > .9) result.emplace_back(predicted);
    return result;
}

struct Match {
    SO3 rotation;
    Vec3d translation = Vec3d::Zero();
    double support = 0.;
    double tight = 0.;
    double strength = 0.;
    double detail = 0.;
    double nearby = 0.;
    double Quality() const { return support + tight + detail + .5 * nearby; }
};

class SurfaceMatcher {
   public:
    explicit SurfaceMatcher(CloudPtr cloud) : cloud_(std::move(cloud)), normals_(cloud_->size(), Vec3d::Zero()) {
        tree_.setInputCloud(cloud_);
    }

    bool Fit(const PointCloudType& source, Match& m, bool structured = false) {
        for (double scale : {1.5, .7, .35, .16}) {
            const size_t step = std::max<size_t>(1, (source.size() + 1199) / 1200);
            const double range2 = 2.56 * scale * scale;
            for (int iter = 0; iter < 10; ++iter) {
                Mat6d H = Mat6d::Zero();
                Vec6d b = Vec6d::Zero();
                int samples = 0;
                const Mat3d R = m.rotation.matrix();
                for (size_t i = 0; i < source.size(); i += step) {
                    const Vec3d a = R * ToVec3d(source.points[i]);
                    const Vec3d p = a + m.translation;
                    const int j = Nearest(p);
                    if (j < 0 || distances_[0] > range2) continue;
                    const Vec3d d = p - ToVec3d(cloud_->points[j]);
                    const Vec3d& normal = Normal(j);
                    const double err = normal.dot(d);
                    const double w = 1. / (1. + d.squaredNorm() / (.49 * scale * scale));
                    const double wn = w / (1. + err * err / (.11 * scale * scale));
                    Vec6d J;
                    J << normal, a.cross(normal);
                    H.noalias() += wn * J * J.transpose();
                    b.noalias() += wn * J * err;
                    // A small isotropic term keeps line/edge features useful
                    // and gives a basin of attraction along sloping surfaces.
                    const double wt = w * (scale > .3 ? .13 : .025);
                    const Mat3d A = SO3::hat(a);
                    H.topLeftCorner<3, 3>().diagonal().array() += wt;
                    H.topRightCorner<3, 3>() -= wt * A;
                    H.bottomLeftCorner<3, 3>() += wt * A;
                    H.bottomRightCorner<3, 3>().noalias() -= wt * A * A;
                    b.head<3>() += wt * d;
                    b.tail<3>() += wt * a.cross(d);
                    ++samples;
                }
                if (samples < 30) return false;
                const Vec6d delta = H.ldlt().solve(-b);
                if (!delta.allFinite() || delta.head<3>().norm() > 2.5 || delta.tail<3>().norm() > .25) return false;
                m.translation += delta.head<3>();
                m.rotation = SO3::exp(delta.tail<3>()) * m.rotation;
                if (delta.norm() < .001) break;
            }
        }
        const Mat3d R = m.rotation.matrix();
        int count = 0, tight = 0, detail = 0, nearby = 0, total = 0;
        Mat3d shape = Mat3d::Zero();
        for (const auto& point : source) {
            const Vec3d p = R * ToVec3d(point) + m.translation;
            const int j = Nearest(p);
            if (structured && point.z > .45 && point.z < 8.) {
                ++total;
                if (j >= 0 && distances_[0] < .7 * .7) ++nearby;
                if (j >= 0 && distances_[0] < .3 * .3) ++detail;
            }
            if (j < 0 || distances_[0] > .25 * .25) continue;
            ++count;
            if (distances_[0] < .12 * .12) ++tight;
            const Vec3d& n = Normal(j);
            shape.noalias() += n * n.transpose();
        }
        if (count < 50) return false;
        m.support = double(count) / source.size();
        m.tight = double(tight) / source.size();
        Eigen::SelfAdjointEigenSolver<Mat3d> solver;
        solver.computeDirect(shape / count, Eigen::EigenvaluesOnly);
        m.strength = solver.eigenvalues().minCoeff();
        if (structured) {
            if (total < 60 || detail < 15) return false;
            m.detail = double(detail) / total;
            m.nearby = double(nearby) / total;
        }
        return solver.info() == Eigen::Success && m.strength > (structured ? .003 : .012);
    }

   private:
    int Nearest(const Vec3d& p) {
        PointType q;
        q.getVector3fMap() = p.cast<float>();
        q.data[3] = 1;
        if (!tree_.nearestKSearch(q, 1, indices_, distances_)) return -1;
        return indices_[0];
    }
    const Vec3d& Normal(int j) {
        auto& n = normals_[j];
        if (!n.isZero()) return n;
        if (tree_.nearestKSearch(cloud_->points[j], 8, indices_, distances_) < 8) return n;
        Vec3d mean = Vec3d::Zero();
        for (int k : indices_) mean += ToVec3d(cloud_->points[k]);
        mean /= indices_.size();
        Mat3d cov = Mat3d::Zero();
        for (int k : indices_) {
            const Vec3d x = ToVec3d(cloud_->points[k]) - mean;
            cov.noalias() += x * x.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Mat3d> solver;
        solver.computeDirect(cov);
        if (solver.info() == Eigen::Success && solver.eigenvalues()[1] > 1e-5) n = solver.eigenvectors().col(0);
        return n;
    }
    CloudPtr cloud_;
    pcl::search::KdTree<PointType> tree_;
    std::vector<Vec3d> normals_;
    std::vector<int> indices_;
    std::vector<float> distances_;
};
double Validate(const CloudPtr& target, const CloudPtr& scan, const Match& best) {
    // Independently validate the geometric solution with the configured
    // NDT score contract. A divergent validation cannot create a loop.
    pcl::NormalDistributionsTransform<PointType, PointType> ndt;
    ndt.setTransformationEpsilon(.01);
    ndt.setStepSize(.15);
    ndt.setMaximumIterations(15);
    ndt.setResolution(1.);
    ndt.setInputTarget(target);
    ndt.setInputSource(VoxelGrid(scan, .18f));
    PointCloudType aligned;
    const SE3 registration(best.rotation, best.translation);
    ndt.align(aligned, registration.matrix().cast<float>());
    const auto pose = ndt.getFinalTransformation();
    const double score = ndt.getTransformationProbability();
    if (!ndt.hasConverged() || !pose.allFinite() || !std::isfinite(score)) return 0.;
    if ((pose.block<3, 1>(0, 3).cast<double>() - best.translation).norm() > .5) return 0.;
    return score;
}

void MatchNeighborhood(const std::vector<Keyframe::Ptr>& keyframes, double range, LoopCandidate& c) {
    const int i = int(c.idx1_), j = int(c.idx2_);
    if (i < 0 || j < i + 10 || j >= int(keyframes.size())) return;
    const SE3 a = keyframes[i]->GetOptPose(), b = keyframes[j]->GetOptPose();
    const Vec3d predicted = b.translation() - a.translation();
    auto ref = Neighborhood(keyframes, i - 5, i + 5, a.translation());
    auto scan = Neighborhood(keyframes, j - 2, j, b.translation());
    if (ref->size() < 150 || scan->size() < 150) return;
    auto target = VoxelGrid(ref, .18f);
    auto source = VoxelGrid(scan, .35f);
    if (target->size() < 100 || source->size() < 80) return;

    const double limit = std::min(range, 1. + .16 * (j - i));
    SurfaceMatcher matcher(target);
    std::vector<Match> fits;
    for (const auto& guess : Peaks(ref, scan, predicted, limit)) {
        Match m;
        m.translation = guess;
        if (!matcher.Fit(*source, m)) continue;
        if (m.rotation.log().norm() > .33 || (m.translation - predicted).norm() > limit) continue;
        fits.push_back(m);
    }
    if (fits.empty()) return;
    std::sort(fits.begin(), fits.end(), [](const auto& a, const auto& b) { return a.Quality() > b.Quality(); });
    const Match& best = fits.front();
    LOG(INFO) << "Submap " << i << " -> " << j << " inliers " << best.support << " tight " << best.tight
              << " spread " << best.strength << " shift " << (best.translation - predicted).transpose()
              << " angle " << best.rotation.log().norm();
    if (best.support < .39 || best.tight < .15 || best.strength < .045) return;
    for (const Match& other : fits) {
        if (other.Quality() >= .93 * best.Quality() && (best.translation - other.translation).norm() > 1.) {
            LOG(INFO) << "Ambiguous submap registration";
            return;
        }
    }
    const double score = Validate(target, scan, best);
    if (score <= 0.) return;
    c.Tij_ = SE3(a.so3().inverse() * best.rotation * b.so3(), a.so3().inverse() * best.translation);
    c.ndt_score_ = score;
}


// On a largely featureless surface, a close point can be found at many
// different poses. Check the other structures independently before using
// the solution as a six-dimensional loop measurement.
void MatchStructures(const std::vector<Keyframe::Ptr>& kfs, double range, LoopCandidate& c, const ModeCheck& separates) {
    const int i = int(c.idx1_), j = int(c.idx2_);
    if (i < 0 || j < i + 18 || j >= int(kfs.size())) return;
    SearchView ref, scan;
    if (!scan.Build(kfs, j, j - 7, j) || !ref.Build(kfs, i, std::max(0, i - 10), i + 10)) return;
    const SE3 a = kfs[i]->GetOptPose(), b = kfs[j]->GetOptPose();
    const Vec3d prediction = b.translation() - a.translation();
    const double radius = std::min(range, 1. + .16 * (j - i));
    const auto seeds = StructureSeeds(ref, scan, prediction, radius);
    if (seeds.empty()) return;
    const auto target = VoxelGrid(ref.points, .18f), source = VoxelGrid(scan.points, .35f);
    if (target->size() < 150 || source->size() < 100) return;
    SurfaceMatcher matcher(target);
    std::vector<Match> fits;
    for (const auto& seed : seeds) {
        Match m;
        m.rotation = seed.so3();
        m.translation = seed.translation();
        if (!matcher.Fit(*source, m, true)) continue;
        const SE3 transform = ref.frame.inverse() * SE3(m.rotation, m.translation) * scan.frame;
        if (transform.so3().log().norm() > .45 || (transform.translation() - prediction).norm() > radius) continue;
        fits.push_back(m);
    }
    if (fits.empty()) return;
    std::sort(fits.begin(), fits.end(), [](const auto& a, const auto& b) { return a.Quality() > b.Quality(); });
    const Match& best = fits.front();
    const SE3 transform = ref.frame.inverse() * SE3(best.rotation, best.translation) * scan.frame;
    LOG(INFO) << "Structure " << i << " -> " << j << " surface " << best.support << " tight " << best.tight
              << " detail " << best.detail << " nearby " << best.nearby << " displacement "
              << (transform.translation() - prediction).transpose() << " rotation " << transform.so3().log().transpose();
    if (best.support < .39 || best.tight < .15 || best.detail < .22 || best.nearby < .45) return;
    const auto measurement = [&](const SE3& fit) {
        return SE3(a.so3().inverse() * fit.so3() * b.so3(), a.so3().inverse() * fit.translation());
    };
    for (const auto& m : fits) {
        if (m.Quality() < best.Quality() * .91) continue;
        if ((m.translation - best.translation).norm() > 1. ||
            (m.rotation.inverse() * best.rotation).log().norm() > .07) {
            const SE3 alternate = ref.frame.inverse() * SE3(m.rotation, m.translation) * scan.frame;
            if (separates(measurement(transform), measurement(alternate))) continue;
            LOG(INFO) << "Ambiguous structure correlation";
            return;
        }
    }
    const double score = Validate(target, scan.points, best);
    if (score <= 0.) return;
    c.Tij_ = measurement(transform);
    c.ndt_score_ = score;
}
}  // namespace

void RegisterSubmaps(const std::vector<Keyframe::Ptr>& keyframes, double range, LoopCandidate& c,
                     const ModeCheck& separates) {
    MatchNeighborhood(keyframes, range, c);
    if (c.ndt_score_ <= 0.) MatchStructures(keyframes, range, c, separates);
}

bool AlignAfterGap(const std::deque<std::pair<SE3, CloudPtr>>& history, const CloudPtr& cloud,
                   double interval, SE3& sensor_pose) {
    if (history.empty()) return false;
    CloudPtr ref(new PointCloudType), scan(new PointCloudType);
    auto collect = [](const PointCloudType& src, const SE3& delta, PointCloudType& points) {
        const Mat3f R = delta.so3().matrix().cast<float>();
        const Vec3f t = delta.translation().cast<float>();
        for (const auto& p : src) {
            const float r2 = p.getVector3fMap().squaredNorm();
            if (!(r2 > 1.25f * 1.25f && r2 < 40.f * 40.f)) continue;
            PointType q = p;
            q.getVector3fMap() = R * p.getVector3fMap() + t;
            points.push_back(q);
        }
    };
    for (const auto& h : history) collect(*h.second, sensor_pose.inverse() * h.first, *ref);
    collect(*cloud, SE3(), *scan);
    if (ref->size() < 150 || scan->size() < 100) return false;
    const auto target = VoxelGrid(ref, .16f), source = VoxelGrid(scan, .28f);
    if (target->size() < 100 || source->size() < 80) return false;
    SurfaceMatcher matcher(target);
    const double radius = std::min(6., .45 + interval * 1.3);
    std::vector<Match> fits;
    for (const auto& guess : Peaks(ref, scan, Vec3d::Zero(), radius)) {
        Match m;
        m.translation = guess;
        if (!matcher.Fit(*source, m)) continue;
        if (m.rotation.log().norm() > .12 || m.translation.norm() > radius) continue;
        fits.push_back(m);
    }
    if (fits.empty()) return false;
    auto score = [&](const Match& m) { return m.Quality() - .08 * m.translation.norm() / radius; };
    std::sort(fits.begin(), fits.end(), [&](const auto& a, const auto& b) { return score(a) > score(b); });
    const Match& best = fits.front();
    LOG(INFO) << "Relock inliers " << best.support << " tight " << best.tight << " spread " << best.strength
              << " shift " << best.translation.transpose() << " angle " << best.rotation.log().norm();
    if (best.support < .38 || best.tight < .16) return false;
    for (const Match& m : fits) {
        if (score(m) > .94 * score(best) && (m.translation - best.translation).norm() > .65) return false;
    }
    sensor_pose = sensor_pose * SE3(best.rotation, best.translation);
    return true;
}

}  // namespace lightning
