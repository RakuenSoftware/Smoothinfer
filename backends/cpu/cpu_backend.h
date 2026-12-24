#pragma once

#include <memory>

#include "smoothinfer/hal.h"

namespace si {

std::unique_ptr<Backend> create_cpu_backend();

} // namespace si
