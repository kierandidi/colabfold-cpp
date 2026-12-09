// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/chai_centering_test.cpp -ldl -o /tmp/chai_centering_test
#include "featurise.h"
#include "templates.h"
#include <cassert>
#include <iostream>

using namespace lf;

std::array<double, 3> centroid(const Batch& b, int token) {
  std::array<double, 3> sum{};
  int count = 0;
  const int uid = b.refSpaceUid[token * DENSE];
  for (int slot = 0; slot < b.tokens * DENSE; ++slot) {
    if (!b.refMask[slot] || b.refSpaceUid[slot] != uid) continue;
    for (int axis = 0; axis < 3; ++axis) sum[axis] += b.refPos[slot * 3 + axis];
    ++count;
  }
  assert(count > 0);
  for (auto& value : sum) value /= count;
  return sum;
}

void centered(const Batch& b, int token) {
  for (auto value : centroid(b, token)) assert(std::abs(value) < 1e-6);
}

int main() {
  // Alignment membership survives missing coordinates and cross-chain merging.
  TemplateSlot firstTemplate, secondTemplate;
  firstTemplate.aatype = {0, 0, GAP_AATYPE}; secondTemplate.aatype = {GAP_AATYPE, GAP_AATYPE, 0};
  for (auto* slot : {&firstTemplate, &secondTemplate}) {
    slot->atomMask.assign(3 * NUM_DENSE, 0);
    slot->atomPositions.assign(3 * NUM_DENSE * 3, 0);
  }
  firstTemplate.atomMask[0] = 1;  // firstTemplate token has N; secondTemplate is aligned but coordinate-free
  secondTemplate.atomMask[2 * NUM_DENSE] = 1;
  auto aligned = mergeTemplateSlots({firstTemplate, secondTemplate}, true);
  assert((aligned.aatype == std::vector<int>{0, 0, 0}));
  assert((coverageOf(aligned, 3, true) == std::vector<float>{1, 1, 1}));
  auto legacy = mergeTemplateSlots({firstTemplate, secondTemplate});
  assert(legacy.aatype[1] == GAP_AATYPE);  // other dialects retain their convention
  assert((coverageOf(aligned, 3) == std::vector<float>{1, 0, 1}));

  Component ligand; ligand.code = "CUSTOM";
  CompAtom first; first.name = "C1"; first.element = 6; first.x = 10; first.y = 20; first.z = 30;
  CompAtom second = first; second.name = "C2"; second.x = 12;
  ligand.atoms = {first, second};
  // A translated component bearing a cached code makes the override observable;
  // the bundled canonical conformers already have almost-zero centroids.
  Component cachedLigand = ligand; cachedLigand.code = "ALA";
  cachedLigand.atoms[0].name = "N"; cachedLigand.atoms[1].name = "CA";
  FeaturiseOptions options; options.terminalAtoms = 1; options.ligands = {ligand, cachedLigand};
  auto raw = featuriseProtein("A", options);
  assert(centroid(raw, raw.ligandSpans[0].from)[0] == 11);

  options.chaiConformers = true;
  auto chai = featuriseProtein("A", options);
  centered(chai, chai.ligandSpans[0].from);
  assert(centroid(chai, chai.ligandSpans[1].from)[0] == 11);

  // An explicit request to center all reference conformers keeps its meaning,
  // even when the caller also selects Chai's cached conformer coordinates.
  options.centreRefConformers = true;
  auto explicitCenter = featuriseProtein("A", options);
  centered(explicitCenter, 0);
  centered(explicitCenter, explicitCenter.ligandSpans[0].from);
  centered(explicitCenter, explicitCenter.ligandSpans[1].from);
  assert(chai.refMask == explicitCenter.refMask);
  assert(chai.refSpaceUid == explicitCenter.refSpaceUid);
  assert(chai.refElement == explicitCenter.refElement);
  assert(chai.refCharge == explicitCenter.refCharge);
  assert(chai.refAtomNameChars == explicitCenter.refAtomNameChars);
  std::cout << "Chai custom centering, cached canonical coordinates, and explicit centering override passed\n";
}
