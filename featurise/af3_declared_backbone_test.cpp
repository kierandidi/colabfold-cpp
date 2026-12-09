// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/af3_declared_backbone_test.cpp -ldl -o /tmp/af3_declared_backbone_test
#include "templates.h"
#include <cassert>
#include <iostream>
using namespace lf;

Component modified(const std::string& code) {
  Component c; c.code = code;
  CompAtom n; n.name = "N"; n.element = 7;
  CompAtom carbon; carbon.name = "C"; carbon.element = 6; carbon.x = 1;
  c.atoms = {n, carbon};
  return c;
}
float edge(const Batch& b, int i, int j) { return b.bondMatrix.empty() ? 0 : b.bondMatrix[i * b.tokens + j]; }

void check_covalent_leaving_atoms() {
  // The same product rule applies to a ligand copy and a modified chain end.
  // Coordination keeps the parent inventory; absent typing means covalent.
  for (bool terminal : {false, true}) for (int kind : {0, 1, 2, 3}) {
    Component c = modified(terminal ? "MVA" : "QUI");
    CompAtom leaving; leaving.name = terminal ? "OXT" : "O2";
    leaving.element = 8; leaving.leaving = true; leaving.x = 2;
    c.atoms.push_back(leaving); c.bonds.push_back({1, 2, 1});
    FeaturiseOptions o;
    o.declaredBondLeavingAtoms = true; o.declaredAtomizedBackboneBonds = true;
    if (terminal) o.modifications = {{0, 1, c}, {1, 1, c}};
    else o.ligands = {c, c}; // the unbound copy must retain its own leaving atom
    if (kind != 0) {
      o.bonds = terminal ? std::vector<DeclaredBond>{{{0,1,true,"C"},{1,1,true,"N"}}}
                         : std::vector<DeclaredBond>{{{0,1,true,"N"},{1,1,true,"C"}}};
      if (kind > 1) o.covalentLeavingBonds = {kind == 2};
      o.topologySingleBonds = {false}; // non-SINGLE and public bonds still react
    }
    const auto batch = featuriseProtein(terminal ? "X:X" : "A", o);
    const bool drops = kind == 1 || kind == 2;
    if (terminal) {
      assert(batch.modifiedSpans[0].count == (drops ? 2 : 3));
      assert(batch.modifiedSpans[1].count == 3);
      if (kind != 0) {
        const int to = batch.modifiedSpans[1].from;
        assert(edge(batch, 1, to) == 1 && edge(batch, to, 1) == 1);
      }
    } else {
      assert(batch.ligandSpans[0].count == (drops ? 2 : 3));
      assert(batch.ligandSpans[1].count == 3);
    }
    assert(o.bonds.size() == (kind == 0 ? 0 : 1));
    assert(c.atoms.size() == 3 && c.bonds.size() == 1);
    // An explicitly used leaving endpoint must fail rather than disappear.
    if (kind == 2) {
      o.bonds.push_back(terminal ? DeclaredBond{{0,1,true,"OXT"},{1,1,true,"N"}}
                                 : DeclaredBond{{0,1,true,"N"},{1,1,true,"O2"}});
      o.covalentLeavingBonds.push_back(true);
      bool refused = false;
      try { featuriseProtein(terminal ? "X:X" : "A", o); }
      catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("has no atom " + leaving.name) != std::string::npos;
      }
      assert(refused);
    }
  }
}

void check_rf3_template_centers() {
  // RF3 uses each atomized token's center, including SE/P outside atom37;
  // missing template atoms stay unset and a standard residue is unchanged.
  BuildOptions templ;
  templ.text = R"(data_centers
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
ATOM CA ALA A 1 12 0 0 1
HETATM N MSE A 2 1 0 0 1
HETATM C MSE A 2 3 0 0 1
HETATM SE MSE A 2 7 0 0 1
HETATM N SEP A 3 4 0 0 1
HETATM P SEP A 3 9 0 0 1
#
)";
  templ.query = "AMS"; templ.tokens = 8;
  std::function<int(int)> tokenOf = [](int r) { return r == 0 ? 0 : r == 1 ? 1 : 5; };
  templ.tokenOf = &tokenOf;
  auto standard = buildTemplate(templ).slot;
  std::vector<ModifiedSpan> spans;
  for (auto spec : {std::pair<int, std::vector<std::string>>{1, {"N", "C", "SE", "CE"}}, {5, {"N", "P", "O1P"}}}) {
    ModifiedSpan span; span.from = spec.first; span.count = (int)spec.second.size();
    for (auto name : spec.second) { CompAtom a; a.name = name; span.atoms.push_back(a); }
    spans.push_back(span);
  }
  templ.atomizedCenters = &spans;
  auto centers = buildTemplate(templ).slot;
  for (int a = 0; a < NUM_DENSE; ++a) {
    assert(centers.atomMask[a] == standard.atomMask[a]);
    for (int x = 0; x < 3; ++x) assert(centers.atomPositions[a * 3 + x] == standard.atomPositions[a * 3 + x]);
  }
  for (auto [token, x] : {std::pair<int,int>{1,1}, {2,3}, {3,7}, {5,4}, {6,9}}) {
    assert(centers.atomMask[token * NUM_DENSE + 1] == 1);
    assert(centers.atomPositions[(token * NUM_DENSE + 1) * 3] == x);
  }
  for (int token : {4, 7}) for (int a = 0; a < NUM_DENSE; ++a) assert(centers.atomMask[token * NUM_DENSE + a] == 0);
}

int main() {
  check_covalent_leaving_atoms();
  check_rf3_template_centers();
  FeaturiseOptions o;
  o.declaredAtomizedBackboneBonds = true;
  o.modifications = {{0, 2, modified("SEP")}, {0, 3, modified("TPO")}};
  for (int r = 1; r < 4; ++r) o.bonds.push_back({{0, r, true, "C"}, {0, r + 1, true, "N"}});
  auto b = featuriseProtein("AXXA", o);
  assert(b.tokens == 6);
  for (auto pair : {std::pair<int,int>{0,1}, {2,3}, {4,5}}) {
    assert(edge(b, pair.first, pair.second) == 1);
    assert(edge(b, pair.second, pair.first) == 0);
  }
  o.declaredAtomizedBackboneBonds = false;
  auto other = featuriseProtein("AXXA", o);
  for (auto pair : {std::pair<int,int>{0,1}, {2,3}, {4,5}}) assert(edge(other, pair.first, pair.second) == 0);
  o.declaredAtomizedBackboneBonds = true; o.bonds.clear();
  assert(featuriseProtein("AXXA", o).bondMatrix.empty()); // no inferred neighbour links
  for (const auto& code : {"ALA", "UNK", "MSE"}) {
    FeaturiseOptions standard; standard.declaredAtomizedBackboneBonds = true;
    standard.modifications = {{0, 1, modified(code)}};
    standard.bonds = {{{0,1,true,"C"},{0,2,true,"N"}}};
    assert(edge(featuriseProtein("XA", standard), 1, 2) == 0);
  }
  // The official AF3 pipeline removes polymer-polymer bonds, including the
  // kitchen-sink CA--CA link and disulfides. Other model policies keep them.
  for (const auto& atom : {"CA", "SG"}) {
    for (bool acrossChains : {false, true}) {
      FeaturiseOptions link; link.declaredAtomizedBackboneBonds = true;
      link.bonds = {{{0, 1, true, atom}, {acrossChains ? 1 : 0, acrossChains ? 1 : 2, true, atom}}};
      const std::string sequence = acrossChains ? "C:C" : "CC";
      auto af3 = featuriseProtein(sequence, link);
      assert(edge(af3, 0, 1) == 0 && edge(af3, 1, 0) == 0);
      link.declaredAtomizedBackboneBonds = false;
      auto otherModel = featuriseProtein(sequence, link);
      assert(edge(otherModel, 0, 1) == 1 && edge(otherModel, 1, 0) == 1);
    }
  }
  // A reaction anchor between two atomized polymer residues remains an
  // explicit symmetric link. One atomized endpoint alone does not opt in.
  for (bool bothAtomized : {false, true}) {
    FeaturiseOptions link; link.declaredAtomizedBackboneBonds = true;
    link.modifications = {{0, 1, modified("L:1")}};
    if (bothAtomized) link.modifications.push_back({1, 1, modified("L:2")});
    link.bonds = {{{0, 1, true, "C"}, {1, 1, true, "N"}}};
    auto atoms = featuriseProtein("X:X", link);
    assert(edge(atoms, 1, 2) == (bothAtomized ? 1 : 0));
    assert(edge(atoms, 2, 1) == (bothAtomized ? 1 : 0));
    if (bothAtomized) {
      assert(atoms.bondOrderMatrix[1 * atoms.tokens + 2] == 5);
      assert(atoms.bondOrderMatrix[2 * atoms.tokens + 1] == 5);
    }
  }
  FeaturiseOptions single;
  single.duplicateQueryRow = false;
  auto one = featuriseProtein("AA", single);
  assert(one.sequences == 1);
  single.duplicateQueryRow = true;
  auto two = featuriseProtein("AA", single);
  assert(two.sequences == 2 && one.profile == two.profile);
  single.msa = {{1,2}};
  auto live = featuriseProtein("AA", single);
  single.duplicateQueryRow = false;
  auto unchanged = featuriseProtein("AA", single);
  assert(live.msa == unchanged.msa && live.msaMask == unchanged.msaMask && live.deletionMatrix == unchanged.deletionMatrix);
  for (bool chai : {true, false}) for (const auto& kind : {"peptide", "reversed", "cycle", "disulfide", "modified", "ligand"}) {
    FeaturiseOptions explicitInput;
    explicitInput.declaredBondFeature = chai;
    explicitInput.declaredPolymerBonds = chai ? 0 : 1;
    explicitInput.symmetriseBonds = !chai;
    explicitInput.bonds = {{{0,1,true,"C"},{0,2,true,"N"}}};
    std::string sequence = "CCC";
    if (std::string(kind) == "reversed") std::swap(explicitInput.bonds[0].from, explicitInput.bonds[0].to);
    if (std::string(kind) == "cycle") explicitInput.bonds = {{{0,3,true,"C"},{0,1,true,"N"}}};
    if (std::string(kind) == "disulfide") explicitInput.bonds = {{{0,1,true,"SG"},{0,3,true,"SG"}}};
    if (std::string(kind) == "modified") {
      explicitInput.modifications = {{0,1,modified("SEP")}};
      sequence = "XCC";
    }
    if (std::string(kind) == "ligand") {
      explicitInput.ligands = {modified("LIG")};
      explicitInput.bonds = {{{0,1,true,"C"},{1,1,true,"N"}}};
    }
    const auto baseline = featuriseProtein(sequence, explicitInput);
    const auto& baselineMatrix = chai ? baseline.declaredBondMatrix : baseline.bondMatrix;
    assert(std::count(baselineMatrix.begin(), baselineMatrix.end(), 1.f) == (chai ? 1 : 2));
    for (bool knownSingle : {false, true}) {
      auto topology = explicitInput;
      topology.topologySingleBonds = {knownSingle}; // false also represents unknown/non-SINGLE order
      const auto projected = featuriseProtein(sequence, topology);
      const auto& projectedMatrix = chai ? projected.declaredBondMatrix : projected.bondMatrix;
      const bool omitted = knownSingle && (std::string(kind) == "peptide" || std::string(kind) == "reversed");
      if (omitted)
        assert(std::count(projectedMatrix.begin(), projectedMatrix.end(), 1.f) == 0);
      else assert(projectedMatrix == baselineMatrix);
      assert(projected.refPos == baseline.refPos && projected.refMask == baseline.refMask);
      if (chai) assert(projected.bondMatrix == baseline.bondMatrix);
      assert(projected.residueIndex == baseline.residueIndex);
      assert(topology.bonds.size() == explicitInput.bonds.size());
    }
  }
  std::cout << "AF3 backbone, query-row and Chai/Boltz topology projection controls passed\n";
}
