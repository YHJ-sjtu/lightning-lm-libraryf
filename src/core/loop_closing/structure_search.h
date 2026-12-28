#pragma once
#include "common/keyframe.h"

namespace lightning {

// Rigid origin changes used only for the correlation search. A support
// plane is a measured local surface, never a height prior on the graph.
struct SearchView {
    SE3 frame;
    CloudPtr points;
    std::vector<Vec3d> columns;  // x, y, capped vertical occupancy weight

    bool Build(const std::vector<Keyframe::Ptr>& kfs, int anchor, int first, int last);
};

std::vector<SE3> StructureSeeds(const SearchView& target, const SearchView& source, const Vec3d& prediction,
                                double radius);

}  // namespace lightning
