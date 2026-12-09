// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/af3_declared_backbone_test.cpp -ldl -o /tmp/af3_declared_backbone_test
#include "featurise.h"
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

int main() {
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
  std::cout << "AF3 directed declared backbone and query-row controls passed\n";
}
