// CPU reference-template regressions; no weights or external CCD required.
#include "bioemu2_features.h"
#include <iostream>

static void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}

static std::string ccd(const std::string& rows) {
  return "data_ION\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n" + rows;
}

int main() {
  try {
    int accepted = 0, refused = 0;
    auto check = [&](const std::string& text, bool leaving = false) {
      const auto t = lf::bioemu2::ccdTemplate(text, "ION", leaving);
      require(t.names == std::vector<std::string>{"CL"}, "authored atom identity changed");
      require(t.element == std::vector<int>{17}, "chlorine element changed");
      require(t.charge == std::vector<double>{-1}, "authored chloride charge changed");
      require(t.coords == std::vector<float>{0, 0, 0}, "single atom is not centered");
      require(t.bonds.empty(), "single-atom template gained bonds");
      ++accepted;
    };
    for (const auto& coordinates : {"nan nan nan", "? . ?", "3 -4 5"})
      check(ccd(std::string("CL CL -1 N ") + coordinates + "\n"));
    check("data_ION\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
          "_chem_comp_atom.charge\nCL CL -1\n");
    check(ccd("CL CL -1 N nan nan nan\nH H 0 N nan nan nan\nD D 0 N nan nan nan\n"));
    const auto leaving = ccd("CL CL -1 N nan nan nan\nC C 0 Y nan nan nan\n");
    check(leaving, true);
    auto reject = [&](const std::string& text, const std::string& error) {
      try { lf::bioemu2::ccdTemplate(text, "ION"); }
      catch (const std::runtime_error& e) {
        require(std::string(e.what()).find(error) != std::string::npos, e.what());
        ++refused; return;
      }
      throw std::runtime_error("invalid template was accepted");
    };
    reject(leaving, "no usable coordinates");
    reject(ccd("CL CL -1 N 0 0 0\nC C 0 N nan nan nan\n"), "no usable coordinates");
    reject(ccd("CL CL -1 N nan nan nan\nC C 0 N 1 0 0\n"), "no usable coordinates");
    reject(ccd("CL NO_SUCH_ELEMENT -1 N nan nan nan\n"), "no atomic number");
    const auto two = lf::bioemu2::ccdTemplate(ccd("CL CL -1 N 0 0 0\nC C 0 N 2 4 6\n"), "ION");
    require(two.coords == std::vector<float>{-1, -2, -3, 1, 2, 3}, "multi-atom centering changed");
    require(two.names == std::vector<std::string>{"CL", "C"}, "multi-atom identity changed");
    std::cout << accepted << " single-atom cases, " << refused << " strict refusals, one multi-atom control passed\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
