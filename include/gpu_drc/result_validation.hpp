#pragma once

#include "gpu_drc/types.hpp"

#include <string>
#include <vector>

namespace gpu_drc {

// Throws with the first differing pair, or with the differing result sizes.
void requireEqualViolations(const std::vector<Violation>& expected,
                            const std::vector<Violation>& actual,
                            const std::string& implementation);

}  // namespace gpu_drc
