#include "gpu_drc/result_validation.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace gpu_drc {

void requireEqualViolations(const std::vector<Violation>& expected,
                            const std::vector<Violation>& actual,
                            const std::string& implementation) {
    if (expected == actual) {
        return;
    }

    const std::size_t common_size = std::min(expected.size(), actual.size());
    for (std::size_t index = 0; index < common_size; ++index) {
        if (!(expected[index] == actual[index])) {
            throw std::runtime_error(
                implementation + " differs at result " +
                std::to_string(index) + ": expected (" +
                std::to_string(expected[index].first) + ", " +
                std::to_string(expected[index].second) + "), got (" +
                std::to_string(actual[index].first) + ", " +
                std::to_string(actual[index].second) + ")");
        }
    }
    throw std::runtime_error(implementation + " returned " +
                             std::to_string(actual.size()) +
                             " results; expected " +
                             std::to_string(expected.size()));
}

}  // namespace gpu_drc
