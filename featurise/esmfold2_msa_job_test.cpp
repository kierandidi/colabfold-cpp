// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/esmfold2_msa_job_test.cpp -ldl -o /tmp/opencode/esmfold2_msa_job_test
#include "esmfold2_export.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <unistd.h>
using namespace lf;

const Entries::E& field(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list) if (entry.name == name) return entry;
  throw std::runtime_error("missing " + name);
}
template<class T> std::vector<T> values(const Entries& entries, const std::string& name) {
  const auto& entry = field(entries, name);
  std::vector<T> out(entry.size());
  if (!out.empty()) std::memcpy(out.data(), entry.data(), out.size() * sizeof(T));
  return out;
}

int main() {
  char path[] = "/tmp/opencode/esmfold2-msa-XXXXXX";
  int fd = mkstemp(path); assert(fd >= 0); close(fd);

  // 1. Inline unpairedMsa with gap and insertion must be consumed without --a3m.
  {
    std::ofstream(path) << R"({"name":"ef2-msa","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                        << R"({"protein":{"id":"A","sequence":"AG","unpairedMsa":">query\nAG\n>hit\nAaa-\n","pairedMsa":"","templates":[]}}]})";
    auto out = exportEsmfold2(Args({"unused-output", "--job=" + std::string(path)}));
    assert(field(out.entries, "meta/msa_depth").value == "2");
    const auto rows = values<int>(out.entries, "msa/rows");
    // ESM protein codes: GAP=1, A=2, G=9.
    assert((rows == std::vector<int>{2, 9, 2, 1}));
    const auto profile = values<float>(out.entries, "profile");
    assert(std::fabs(profile[0 * 33 + 2] - 1.0f) < 1e-6f);
    assert(std::fabs(profile[1 * 33 + 9] - 0.5f) < 1e-6f);
    assert(std::fabs(profile[1 * 33 + 1] - 0.5f) < 1e-6f);
    const auto delMean = values<float>(out.entries, "deletion_mean");
    const float expectedDel = (float)((M_PI / 2.0) * std::atan(2.0 / 3.0) / 2.0);
    assert(std::fabs(delMean[0]) < 1e-6f);
    assert(std::fabs(delMean[1] - expectedDel) < 1e-5f);
  }

  // 2. Inline pairedMsa + unpairedMsa must deduplicate the shared query row.
  {
    std::ofstream(path) << R"({"name":"ef2-paired","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                        << R"({"protein":{"id":"A","sequence":"AG","pairedMsa":">query\nAG\n>p1\nSG\n","unpairedMsa":">query\nAG\n>u1\nA-\n","templates":[]}}]})";
    auto out = exportEsmfold2(Args({"unused-output", "--job=" + std::string(path)}));
    assert(field(out.entries, "meta/msa_depth").value == "3");
    const auto rows = values<int>(out.entries, "msa/rows");
    // S = 17, A = 2, G = 9, GAP = 1.
    assert((rows == std::vector<int>{2, 9, 17, 9, 2, 1}));
  }

  // 3. Non-protein inline RNA MSA must still be refused.
  {
    std::ofstream(path) << R"({"name":"ef2-rna-msa","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                        << R"({"rna":{"id":"R","sequence":"AC","unpairedMsa":">query\nAC\n>hit\nAU\n"}}]})";
    bool refused = false;
    try {
      exportEsmfold2(Args({"unused-output", "--job=" + std::string(path)}));
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("RNA") != std::string::npos
             || std::string(e.what()).find("rna") != std::string::npos;
    }
    assert(refused);
  }

  std::remove(path);
  std::cout << "ESMFold2 inline job MSA tests passed\n";
}
