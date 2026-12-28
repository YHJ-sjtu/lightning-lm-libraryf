#pragma once

#include <deque>
#include <vector>
#include "common/nav_state.h"
#include "common/point_def.h"

namespace lightning {

// A short history of independent foreground components. No object labels,
// map deletion or motion restrictions on the sensor.
class MotionConsistency {
   public:
    void Predict(const PointCloudType& scan, const NavState& prior, double timestamp);
    void Correct(const NavState& state);
    float Weight(size_t index) const { return weights_.empty() ? 1.f : weights_[index]; }

   private:
    struct Component {
        Vec3d center;
        double height;
        size_t count;
    };
    struct Frame {
        double time;
        std::vector<Component> objects;
    };
    std::deque<Frame> history_;
    std::vector<float> weights_;
};

}  // namespace lightning
