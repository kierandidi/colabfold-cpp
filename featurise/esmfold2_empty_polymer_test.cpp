// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/esmfold2_empty_polymer_test.cpp -ldl -o /tmp/esmfold2_empty_polymer_test
#include "esmfold2_export.h"
#include <cassert>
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
  char path[] = "/tmp/esmfold2-empty-XXXXXX";
  int fd = mkstemp(path); assert(fd >= 0); close(fd);
  const std::string ligand = R"({"ligand":{"id":"L","smiles":"OCC(O)CO"}})";
  auto run = [&](const std::string& prefix, bool multiple) {
    const std::string other = multiple ? R"(,{"ligand":{"id":"M","smiles":"O"}})" : "";
    std::ofstream(path) << R"({"name":"empty-polymer","dialect":"alphafold3","version":3,"modelSeeds":[1],"sequences":[)"
                        << prefix << ligand << other << "]}";
    auto out = exportEsmfold2(Args({"unused-output", "--job=" + std::string(path)}));
    for (const auto& entry : out.entries.list) if (entry.kind == 't')
      for (float value : values<float>(out.entries, entry.name)) assert(std::isfinite(value));
    return out.entries;
  };
  for (bool multiple : {false, true}) {
    const auto alone = run("", multiple);
    const auto residue = values<int>(alone, "res_type");
    const auto rows = values<int>(alone, "msa/rows");
    const auto profile = values<float>(alone, "profile");
    assert(residue.size() == (multiple ? 7 : 6));
    assert(field(alone, "meta/msa_depth").value == "1");
    assert(rows == residue);
    for (int code : rows) assert(code == 22);  // ESM unknown, corresponding to AF3/JAX's code 20.
    for (const char* name : {"msa/deletion", "deletion_mean"})
      for (float value : values<float>(alone, name)) assert(value == 0);
    for (size_t t = 0; t < rows.size(); ++t)
      for (int code = 0; code < 33; ++code) assert(profile[t * 33 + code] == (code == 22 ? 1.f : 0.f));
    const auto unknown = run(R"({"protein":{"id":"A","sequence":"X"}},)", multiple);
    assert(values<int>(unknown, "msa/rows")[0] == rows[0]);
    const auto unknownProfile = values<float>(unknown, "profile");
    assert(std::vector<float>(unknownProfile.begin(), unknownProfile.begin() + 33) ==
           std::vector<float>(profile.begin(), profile.begin() + 33));
    // Adding a polymer must not change these nonpolymer MSA columns.
    for (const char* kind : {"protein", "rna", "dna"}) {
      const auto mixed = run("{\"" + std::string(kind) + "\":{\"id\":\"A\",\"sequence\":\"AG\"}},", multiple);
      const auto mixedRows = values<int>(mixed, "msa/rows");
      assert(std::vector<int>(mixedRows.begin() + 2, mixedRows.end()) == rows);
      for (const char* name : {"msa/deletion", "deletion_mean", "profile"}) {
        const auto a = values<float>(alone, name), b = values<float>(mixed, name);
        const size_t offset = std::string(name) == "profile" ? 66 : 2;
        assert(std::vector<float>(b.begin() + offset, b.end()) == a);
      }
    }
  }
  std::remove(path);
  std::cout << "ESMFold2 ligand-only query rows and polymer controls passed\n";
}
