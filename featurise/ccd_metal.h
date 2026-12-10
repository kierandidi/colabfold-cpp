// Explicit CCD metal declarations cannot be represented by the native integer
// covalent-bond graph yet. Refuse them before charge defaults or graph building.
#pragma once
#include <stdexcept>
#include <string>

namespace lf {
inline void rejectDeclaredCcdMetalBond(const std::string& coordination, const std::string& pi) {
  for (const auto& flag : {coordination, pi})
    if (flag != "" && flag != "?" && flag != "." && flag != "N" && flag != "Y")
      throw std::runtime_error("Invalid CCD metal-bond flag");
  if (pi == "Y") throw std::runtime_error("Native CCD reader cannot represent declared metal-pi coordination");
  if (coordination == "Y") throw std::runtime_error("Native CCD reader cannot represent declared metal coordination");
}
}
