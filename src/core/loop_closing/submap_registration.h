#pragma once

#include <deque>
#include <functional>
#include "common/keyframe.h"
#include "common/loop_candidate.h"

namespace lightning {

// Compare disjoint neighborhoods. Both the input and output are IMU poses.
using ModeCheck = std::function<bool(const SE3&, const SE3&)>;
void RegisterSubmaps(const std::vector<Keyframe::Ptr>& keyframes, double range, LoopCandidate& candidate,
                     const ModeCheck& separates);

// Initial alignment after interrupted acquisition. The input states belong
// to the local inertial frame, independent of loop closure and export.
bool AlignAfterGap(const std::deque<std::pair<SE3, CloudPtr>>& history, const CloudPtr& cloud,
                   double interval, SE3& sensor_pose);

}  // namespace lightning
