// CPU-only stock-parity regressions for Boltz-2 cyclicPeriod, RF3 SMILES 3D stereocenters, and float32 ptm::frameMask.
// c++ -std=c++17 -O2 -ffp-contract=off -I featurise tests/stock_parity_test.cpp -ldl -pthread -o /tmp/stock_parity_test && /tmp/stock_parity_test
#include "af3_export.h"
#include "ptm.h"
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>
using namespace lf;

static std::string tempFile(const std::string& stem) {
  const char* dir = std::getenv("TMPDIR");
  std::string tmpl = std::string(dir && *dir ? dir : "/tmp") + "/" + stem + "-XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back(0);
  int fd = mkstemp(buf.data());
  assert(fd >= 0);
  close(fd);
  return std::string(buf.data());
}

static bool hasEntry(const Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) if (e.name == name) return true;
  return false;
}

static std::vector<int> readInts(const Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) {
    if (e.name == name) {
      std::vector<int> out(e.size());
      if (!out.empty()) std::memcpy(out.data(), e.data(), out.size() * sizeof(int));
      return out;
    }
  }
  assert(false && "missing int entry");
  return {};
}

int main() {
  // 1. Boltz-2 cyclicPeriod: terminal N-to-C bond emits batch.cyclicPeriod=[4,4,4,4] on boltz2 only.
  struct CyclicCase { const char* family; int endRes; bool expectField; };
  for (const CyclicCase& tc : {
           CyclicCase{"boltz2", 4, true},
           CyclicCase{"boltz2", 3, false},
           CyclicCase{"intellifold2", 4, false},
       }) {
    const std::string path = tempFile("cyclic-job");
    std::ofstream(path) << R"({"name":"cyc","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"AAAA"}}],)"
                        << R"("bondedAtomPairs":[[["A",1,"N"],["A",)" << tc.endRes << R"(,"C"]]]})";
    const auto out = exportAf3(Args({"--family=" + std::string(tc.family), "--no-weights", "--job=" + path}));
    std::remove(path.c_str());
    assert(hasEntry(out.entries, "batch.cyclicPeriod") == tc.expectField);
    if (tc.expectField) {
      assert((readInts(out.entries, "batch.cyclicPeriod") == std::vector<int>{4, 4, 4, 4}));
    }
  }

  // 2. Boltz-2 affinity cropping preserves batch.cyclicPeriod on retained tokens.
  {
    FeaturiseOptions o;
    o.cyclicFromTerminalBonds = true;
    o.symmetriseBonds = true;
    o.declaredPolymerBonds = 1;
    o.bonds = {{{0, 1, true, "N"}, {0, 4, true, "C"}}};
    o.ligands = {chem::smilesComponent("COC", "LIG")};
    Batch full = featuriseProtein("AAAA", o);
    assert((full.cyclicPeriod == std::vector<int>{4, 4, 4, 4, 0, 0, 0}));
    std::vector<int> keep = {0, 2, 4, 5, 6};
    cropBatch(full, keep, false, false);
    assert((full.cyclicPeriod == std::vector<int>{4, 4, 0, 0, 0}));
  }

  // 3. RF3 SMILES 3D tetrahedral stereocenter perception (with and without explicit @/@@).
  struct StereoCase { const char* smiles; size_t wantRows; };
  for (const StereoCase& tc : {
           StereoCase{"FC(Cl)(Br)I", 12},
           StereoCase{"F[C@](Cl)(Br)I", 12},
           StereoCase{"F[C@@](Cl)(Br)I", 12},
           StereoCase{"FC(Cl)=C(Br)I", 0},
       }) {
    FeaturiseOptions o;
    o.ligands = {chem::smilesComponent(tc.smiles, "LIG")};
    o.atomizeLigandBonded = true;
    Batch b = featuriseProtein("G", o);
    assert(b.chiralKeys.size() / 4 == tc.wantRows);
  }

  // 4. ptm::frameMask float32 colinearity check.
  {
    // Three ligand tokens in one residue: right-angle frame passes, colinear frame fails.
    const int n = 3;
    const int isLig[n] = {1, 1, 1}, asym[n] = {1, 1, 1}, res[n] = {0, 0, 0};
    const char live[n] = {1, 1, 1};
    const float validX[n * 3] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    const auto okValid = ptm::frameMask(n, isLig, asym, res, validX, live);
    assert((okValid == std::vector<char>{1, 1, 1}));

    const float colinearX[n * 3] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 2.f, 0.f, 0.f};
    const auto okColinear = ptm::frameMask(n, isLig, asym, res, colinearX, live);
    assert((okColinear == std::vector<char>{0, 0, 0}));
  }

  // 5. checkedFloat const char* overload avoids per-scalar std::string construction on valid hot paths.
  {
    float (*fn)(double, const char*) = &lf::checkedFloat;
    assert(fn(1.5, "finite float32") == 1.5f);
    assert(lf::isFiniteFloat32(3.25));
    assert(!lf::isFiniteFloat32(1e40));
    assert(!lf::isFiniteFloat32(std::numeric_limits<double>::quiet_NaN()));
    bool threw = false;
    try { (void)fn(1e40, "overflow"); } catch (const std::exception&) { threw = true; }
    assert(threw);
  }

  std::cout << "Stock parity tests passed (Boltz-2 cyclicPeriod + crop, RF3 SMILES 3D stereo, ptm::frameMask, checkedFloat)\n";
  return 0;
}
