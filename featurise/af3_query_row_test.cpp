// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/af3_query_row_test.cpp -ldl -o /tmp/af3_query_row_test && /tmp/af3_query_row_test
// AlphaFold 3's query-only alignment (alphafold3/model/features.py:510-572): a monomer or homomer carries the query
// twice (its unpaired MSA and its query-only "paired" one, never deduplicated); a heteromer pairs and then drops the
// unpaired copy, leaving one row. The export decides that (af3_export.h duplicateQueryRow); this holds the option's
// contract and the separate public-JSON/annotated-topology polymer bond policies.
#include "annotated_policy.h"
#include "featurise.h"
#include <cassert>
#include <iostream>
using namespace lf;

float edge(const Batch& b, int i, int j) { return b.bondMatrix.empty() ? 0 : b.bondMatrix[i * b.tokens + j]; }

int main() {
  FeaturiseOptions single;
  single.duplicateQueryRow = false;
  auto one = featuriseProtein("AA", single);
  assert(one.sequences == 1);
  single.duplicateQueryRow = true;
  auto two = featuriseProtein("AA", single);
  assert(two.sequences == 2 && one.profile == two.profile);
  single.msa = {{1, 2}};
  auto live = featuriseProtein("AA", single);
  single.duplicateQueryRow = false;
  auto unchanged = featuriseProtein("AA", single);
  assert(live.msa == unchanged.msa && live.msaMask == unchanged.msaMask && live.deletionMatrix == unchanged.deletionMatrix);
  for (const auto& atom : {"CA", "SG"})
    for (bool acrossChains : {false, true}) {
      FeaturiseOptions link;   // (AF3's dialect: declaredPolymerBonds null)
      link.bonds = {{{0, 1, true, atom}, {acrossChains ? 1 : 0, acrossChains ? 1 : 2, true, atom}}};
      auto af3 = featuriseProtein(acrossChains ? "C:C" : "CC", link);
      assert(edge(af3, 0, 1) == 0 && edge(af3, 1, 0) == 0);
    }
  // A standard -> modified -> modified -> standard backbone: preserve only
  // explicit topology links as directed features, never infer missing links.
  auto modified = [](const std::string& code) {
    return parseCcdComponent("data_" + code + "\n_chem_comp.id " + code +
        "\n_chem_comp.type 'L-PEPTIDE LINKING'\n#\nloop_\n_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "N N 0 0 0\nC C 1 0 0\n#\n");
  };
  FeaturiseOptions topology;
  topology.modifications = {{0, 2, modified("SEP")}, {0, 3, modified("TPO")}};
  topology.bonds = {{{0, 1, true, "C"}, {0, 2, true, "N"}},
                    {{0, 2, true, "C"}, {0, 3, true, "N"}},
                    {{0, 3, true, "C"}, {0, 4, true, "N"}}};
  topology.topologyCovalentBonds = {true, true, true};
  const auto ordinary = featuriseProtein("GSTD", topology);
  topology.annotatedPolymerBonds = true;
  const auto annotated = featuriseProtein("GSTD", topology);
  for (auto [a, b] : {std::pair{0, 1}, std::pair{2, 3}, std::pair{4, 5}}) {
    assert(edge(ordinary, a, b) == 0);
    assert(edge(annotated, a, b) == 1 && edge(annotated, b, a) == 0);
  }
  assert(ordinary.refPos == annotated.refPos && ordinary.msa == annotated.msa);
  topology.topologyCovalentBonds[1] = false;
  assert(edge(featuriseProtein("GSTD", topology), 2, 3) == 0);
  topology.bonds.erase(topology.bonds.begin() + 1);
  topology.topologyCovalentBonds.erase(topology.topologyCovalentBonds.begin() + 1);
  assert(edge(featuriseProtein("GSTD", topology), 2, 3) == 0);
  // Authored crosslinks keep their direction; canonical adjacent backbone and
  // intra-residue pairs stay implicit. Covalent typing and explicit opt-in are
  // independently required, without changing ordinary JSON's policy.
  auto crosslink = [&](const std::string& sequence, const std::vector<FeaturiseOptions::Mod>& mods,
                       const DeclaredBond& bond, int from, int to, bool retained) {
    for (bool annotated : {false, true})
      for (bool covalent : {false, true}) {
        FeaturiseOptions o;
        o.modifications = mods; o.bonds = {bond};
        o.annotatedPolymerBonds = annotated; o.topologyCovalentBonds = {covalent};
        const auto b = featuriseProtein(sequence, o);
        assert(edge(b, from, to) == (annotated && covalent && retained ? 1 : 0));
        if (from != to) assert(edge(b, to, from) == 0);
      }
  };
  crosslink("CGC", {}, {{0, 1, true, "SG"}, {0, 3, true, "SG"}}, 0, 2, true);
  crosslink("CGC", {}, {{0, 3, true, "SG"}, {0, 1, true, "SG"}}, 2, 0, true);
  crosslink("GC", {}, {{0, 1, true, "C"}, {0, 2, true, "N"}}, 0, 1, false);
  crosslink("GC", {}, {{0, 2, true, "SG"}, {0, 2, true, "CB"}}, 1, 1, false);
  crosslink("S:S", {{0, 1, modified("SEP")}, {1, 1, modified("SEP")}},
            {{0, 1, true, "N"}, {1, 1, true, "N"}}, 0, 2, true);
  crosslink("S", {{0, 1, modified("SEP")}}, {{0, 1, true, "N"}, {0, 1, true, "C"}}, 0, 1, false);
  // Metadata from the RET component in the annotated matrix. Observed
  // atom sites and declared endpoints both protect O1 from displacement.
  Component ret;
  ret.code = "RET";
  ret.atoms.resize(2);
  ret.atoms[0].name = "C15";
  ret.atoms[1].name = "O1";
  ret.atoms[1].leaving = true;
  ret.bonds = {{0, 1, 2}};
  assert(doubleLinkLeavingAtom(ret, 1, "C15", {"C15"}) == 1);
  try {
    doubleLinkLeavingAtom(ret, 1, "C15", {"C15", "O1"});
    assert(false);
  } catch (const std::runtime_error& e) {
    assert(std::string(e.what()).find("explicit leaving atom O1") != std::string::npos);
  }
  ret.atoms[1].leaving = false;
  assert(doubleLinkLeavingAtom(ret, 1, "C15", {}) == -1);
  ret.atoms[1].leaving = true;
  ret.bonds[0].order = 1;
  assert(doubleLinkLeavingAtom(ret, 1, "C15", {}) == -1);
  for (const char* family : {"alphafold3", "af3", "boltz2", "intellifold2", "if2", "intellifold"})
    assert(annotatedPolicy(family).doubleLinkLeaving);
  for (const char* family : {"openbind0", "openbind", "chai1", "chai", "rosettafold3", "rf3", "protenix2", "mol1", "mol-1", "opendde"})
    assert(!annotatedPolicy(family).doubleLinkLeaving);
  std::cout << "AF3 query-row and polymer-polymer bond controls passed\n";
}
