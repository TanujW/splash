#pragma once

#include "asm/SplashAsm.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace splash::model {

// CRC-32C (Castagnoli), which a persistent slot file keeps for each slot's
// payload and record. A running value continues across calls:
// crc32c(b, crc32c(a)) is the CRC of a followed by b.
[[nodiscard]] inline uint32_t crc32c(std::span<const std::byte> bytes,
                                     uint32_t crc = 0) noexcept {
  return splash_asm_crc32c(reinterpret_cast<const uint8_t *>(bytes.data()),
                           bytes.size(), crc);
}

} // namespace splash::model
