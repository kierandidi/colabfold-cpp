// Offline bond-contract regression: no CCD, weights or GPU required.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/mol1_cap_bonds_test.cpp -ldl -o /tmp/mol1_cap_bonds_test
#include "featurise.h"
#include <cassert>
#include <iostream>

using namespace lf;

Component component(const std::string& code, const std::string& type, const std::string& atom) {
  return parseCcdComponent("data_" + code + "\n_chem_comp.id " + code + "\n_chem_comp.type '" + type + "'\n#\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n" + atom + " " + atom + "\n#\n");
}

FeaturiseOptions options(bool capRule) {
  FeaturiseOptions o;
  o.annotated = true;
  o.declaredPolymerBonds = 2;
  o.symmetriseBonds = true;
  o.ccdLigandBackboneBonds = capRule;
  return o;
}

float edge(const Batch& b, int a, int c) { return b.bondMatrix.empty() ? 0 : b.bondMatrix[a * b.tokens + c]; }
void symmetricEdge(const Batch& b, int a, int c, float expected) {
  assert(edge(b, a, c) == expected && edge(b, c, a) == expected);
}

int main() {
  auto ace = component("ACE", "non-polymer", "C");
  assert(ace.type == "NON-POLYMER");
  assert(polymerResidue(ace, false, "OXT").type == ace.type);
  for (bool capRule : {false, true}) {
    auto ordinary = options(capRule);
    ordinary.bonds.push_back({{0, 1, true, "C"}, {0, 2, true, "N"}});
    symmetricEdge(featuriseProtein("AA", ordinary), 0, 1, 0);

    auto cap = ordinary;
    cap.modifications.push_back({0, 1, ace});
    symmetricEdge(featuriseProtein("XY", cap), 0, 1, capRule ? 1 : 0);
    std::swap(cap.bonds[0].from, cap.bonds[0].to);
    symmetricEdge(featuriseProtein("XY", cap), 0, 1, capRule ? 1 : 0);

    // Protenix keeps only DISCONTINUOUS polymer-polymer bonds (protenix/data/core/featurizer.py:500-507):
    // an adjacent disulfide cannot be represented: refuse rather than silently drop it
    auto adjacent = options(capRule);
    adjacent.bonds.push_back({{0, 1, true, "SG"}, {0, 2, true, "SG"}});
    auto json = adjacent; json.annotated = false;
    symmetricEdge(featuriseProtein("CC", json), 0, 1, 0);
    try { featuriseProtein("CC", adjacent); assert(false); }
    catch (const std::runtime_error& e) { assert(std::string(e.what()).find("non-backbone bond") != std::string::npos); }
    adjacent.modelResidueNumbers = {{1, {1, 5}}};
    symmetricEdge(featuriseProtein("CC", adjacent), 0, 1, 1);
    auto distant = options(capRule);
    distant.bonds.push_back({{0, 1, true, "SG"}, {0, 3, true, "SG"}});
    symmetricEdge(featuriseProtein("CAC", distant), 0, 2, 1);

    auto ligand = options(capRule);
    ligand.ligands.push_back(component("PO4", "NON-POLYMER", "P"));
    ligand.bonds.push_back({{0, 1, true, "OH"}, {1, 1, true, "P"}});
    symmetricEdge(featuriseProtein("Y", ligand), 0, 1, 1);
  }
  auto peptideLike = options(true);
  peptideLike.modifications.push_back({0, 1, component("MOD", "PEPTIDE-LIKE", "C")});
  peptideLike.bonds.push_back({{0, 1, true, "C"}, {0, 2, true, "N"}});
  symmetricEdge(featuriseProtein("XY", peptideLike), 0, 1, 1);
  peptideLike.annotated = false;
  symmetricEdge(featuriseProtein("XY", peptideLike), 0, 1, 0);
  for (const auto& type : {"L-PEPTIDE LINKING", "DNA LINKING", "RNA LINKING", "?", ".", ""}) {
    auto modified = options(true);
    modified.modifications.push_back({0, 1, component("MOD", type, "C")});
    modified.bonds.push_back({{0, 1, true, "C"}, {0, 2, true, "N"}});
    if (std::string(type) == "DNA LINKING" || std::string(type) == "RNA LINKING") {
      try { featuriseProtein("XY", modified); assert(false); }
      catch (const std::runtime_error& e) { assert(std::string(e.what()).find("non-backbone bond") != std::string::npos); }
    } else symmetricEdge(featuriseProtein("XY", modified), 0, 1, 0);
  }
  std::cout << "Mol1 cap, ordinary backbone, adjacent/distant sidechain and ligand-link contracts passed\n";
}
