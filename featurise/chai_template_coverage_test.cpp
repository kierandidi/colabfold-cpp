// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/chai_template_coverage_test.cpp -ldl -o /tmp/chai_template_coverage_test
#include "af3_export.h"
#include <cassert>
#include <iostream>
using namespace lf;
std::string cif(const std::string& atoms) {
  return "data_test\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n" + atoms + "#\n";
}
int main() {
  JobTemplate live, empty;
  live.text = cif("ATOM N ALA A 1 1 2 3 1\nATOM QQ ALA A 2 4 5 6 1\n");
  live.hasMapping = true; live.mapping = {{0,0},{1,1}};
  empty.text = cif("ATOM QQ ALA A 1 1 2 3 1\n");
  empty.hasMapping = true; empty.mapping = {{0,0}};
  const auto batch = featuriseProtein("AA", {});
  Af3Export out;
  addTemplates(out, Args(std::vector<std::string>{}), batch, familyFor("chai1"), {"AA"}, {{live}, {empty}}, nullptr, SearchState{});
  int masks = 0; bool divisor = false;
  for (const auto& entry : out.entries.list) {
    if (entry.name == "template.templates") { assert(entry.value == "1"); divisor = true; }
    if (entry.name == "template.0.coverageMask2d" || entry.name == "template.1.coverageMask2d") {
      assert(entry.size() == 4);
      const auto* mask = static_cast<const float*>(entry.data());
      for (int i = 0; i < 4; ++i) assert(mask[i] == (entry.name == "template.0.coverageMask2d" && i == 0 ? 1.f : 0.f));
      ++masks;
    }
  }
  assert(divisor && masks == 2);
  std::cout << "Chai real-loader no-recognized-atom coverage and live-slot divisor passed\n";
}
