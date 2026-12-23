// Offline safety and parity regression tests: no CCD, weights or GPU required.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/r3_safety_parity_test.cpp -ldl -o /tmp/r3_safety_parity_test
#include "af2_export.h"
#include "af3_export.h"
#include "bioemu2_steering.h"
#include "esmfold2_export.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace lf;

static void expectThrows(const std::function<void()>& fn, const std::string& needle = "") {
  bool threw = false;
  std::string message;
  try {
    fn();
  } catch (const std::exception& e) {
    threw = true;
    message = e.what();
  }
  assert(threw);
  if (!needle.empty()) assert(message.find(needle) != std::string::npos);
}

static std::string writeTempFile(const std::string& prefix, const std::string& content) {
  std::string tmpl = "/tmp/opencode/" + prefix + "-XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  int fd = mkstemp(buf.data());
  assert(fd >= 0);
  close(fd);
  std::ofstream out(buf.data());
  assert(out.good());
  out << content;
  out.close();
  return std::string(buf.data());
}

template<class T> static std::vector<T> entryValues(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list) if (entry.name == name) {
    std::vector<T> out(entry.size());
    if (!out.empty()) std::memcpy(out.data(), entry.data(), out.size() * sizeof(T));
    return out;
  }
  throw std::runtime_error("missing " + name);
}

static void testHelicoWhitespaceContacts() {
  Batch b = featuriseProtein("ACDEFGHIKL", {});
  // Whitespace-only input must not read past the end of `text` via find_first_not_of == npos.
  const std::string msg = helicoContactState(b, "blank.tsv", "  \t\r\n  ", "");
  assert(msg.find("0 pairs") != std::string::npos);
  for (float v : b.contactState) assert(v == 0.f);

  // Valid JSON contact list still applies top-L truncation when --contacts-top is unset (min separation = 6).
  const std::string jsonContacts =
      R"({"pairs":[[1,7],[1,8],[1,9],[1,10],[2,8],[2,9],[2,10],[3,9],[3,10],[4,10],[1,10]]})";
  Batch b2 = featuriseProtein("ACDEFGHIKL", {});
  const std::string msg2 = helicoContactState(b2, "ranked.json", jsonContacts, "");
  // Sequence length L=10, 11 pairs with separation >= 6 -> top-L keeps 10 distinct pairs (20 symmetric entries).
  assert(msg2.find("10 pairs") != std::string::npos);
  int nonzero = 0;
  for (float v : b2.contactState) if (v != 0.f) ++nonzero;
  assert(nonzero == 20);
}

static void testBoltz2ContactTableBounds() {
  const int C = 4;
  std::vector<float> zeroC(C, 0.f);
  std::vector<float> encW((4 + C) * C, 0.f);
  // Valid classes (-1, 0, 1, 2, 3, 4) succeed.
  const std::vector<float> validClasses = {-1.f, (float)CC_UNSPECIFIED, (float)CC_UNSELECTED, 2.f, 3.f, 4.f};
  const std::vector<float> validThresholds(validClasses.size(), 8.f);
  const ContactTable ok = boltz2ContactTable(validClasses, validThresholds, zeroC.data(), zeroC.data(),
                                             encW.data(), zeroC.data(), zeroC.data(), zeroC.data(), C);
  assert(ok.entries == (int)validClasses.size());

  // Out-of-range class (>= 5) must throw rather than writing past x[0..2].
  expectThrows([&] {
    boltz2ContactTable({5.f}, {8.f}, zeroC.data(), zeroC.data(), encW.data(), zeroC.data(), zeroC.data(), zeroC.data(), C);
  }, "unexpected contact class");
  expectThrows([&] {
    boltz2ContactTable({99.f}, {8.f}, zeroC.data(), zeroC.data(), encW.data(), zeroC.data(), zeroC.data(), zeroC.data(), C);
  }, "unexpected contact class");
}

static void testMultilineMmCif() {
  // Semicolon-delimited multiline values in cifValue, loopOf, splitCifDataBlocks, and userCcdCodes,
  // including comments, loop headers with the same tag name, and a fake `data_` inside `;...;`.
  const std::string cif =
      "data_GLY1\n"
      "# _chem_comp.id FAKE_COMMENT\n"
      "_chem_comp.id\n"
      ";GLY1\n"
      ";\n"
      "_chem_comp.name\n"
      ";line one\n"
      "data_NOT_A_BLOCK\n"
      ";\n"
      "_chem_comp.type\n"
      ";D-saccharide,\n"
      "beta linking\n"
      ";\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      ";C1\n"
      ";\n"
      "C 0.0 0.0 0.0\n"
      "O1 O 1.4 0.0 0.0\n"
      "loop_\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "C1 O1 AROM\n";

  const auto blocks = splitCifDataBlocks(cif);
  assert(blocks.size() == 1);
  assert(cifValue(cif, "_chem_comp.id") == "GLY1");
  const auto codes = userCcdCodes(cif);
  assert(codes.size() == 1 && codes[0] == "GLY1");

  const Component c = parseCcdComponent(cif);
  assert(c.code == "GLY1");
  assert(c.glycan);
  assert(c.atoms.size() == 2);
  assert(c.atoms[0].name == "C1" && c.atoms[1].name == "O1");
  // Existing AF3 parity rule: AROM without pdbx_aromatic_flag=Y maps to 1.
  assert(c.bonds.size() == 1 && c.bonds[0].order == 1);

  // Single-row non-looped category with semicolon value.
  const std::string singleAtomCif =
      "data_ION1\n"
      "_chem_comp.id ION1\n"
      "_chem_comp.type NON-POLYMER\n"
      "_chem_comp_atom.atom_id\n"
      ";MG\n"
      ";\n"
      "_chem_comp_atom.type_symbol MG\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal 0.0\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal 0.0\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal 0.0\n";
  const Component ion = parseCcdComponent(singleAtomCif);
  assert(ion.atoms.size() == 1 && ion.atoms[0].name == "MG" && ion.atoms[0].element == 12);

  // Loop header containing `_chem_comp.id` must not fool cifValue.
  const std::string withLoopFirst =
      "data_X\n"
      "loop_\n"
      "_chem_comp.id\n"
      "LOOP_VAL\n"
      "_chem_comp.type 'L-PEPTIDE LINKING'\n";
  assert(cifValue(withLoopFirst, "_chem_comp.id").empty());
  assert(cifValue(withLoopFirst, "_chem_comp.type") == "L-PEPTIDE LINKING");

  // Unterminated semicolon block must throw.
  expectThrows([&] {
    (void)cifValue("data_BAD\n_chem_comp.id\n;BAD\n", "_chem_comp.id");
  }, "unterminated");
  expectThrows([&] {
    (void)loopOf("data_BAD\nloop_\n_chem_comp_atom.atom_id\n;C1\n", "_chem_comp_atom");
  }, "unterminated");
}

static void testBioemu2ValidationAndUserCcd() {
  // 1. cyclic: true must be refused on polymer chains.
  expectThrows([&] {
    bioemu2::jobFromAf3Json(parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","cyclic":true,"templates":[]}}]})"));
  }, "cyclic");

  // 2. Non-empty templates must be refused, while templates: [] is accepted.
  expectThrows([&] {
    bioemu2::jobFromAf3Json(parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","templates":[{"mmcif":"data_T\n","queryIndices":[0],"templateIndices":[0]}]}}]})"));
  }, "templates");

  const bioemu2::Job emptyTemplates = bioemu2::jobFromAf3Json(parseJson(
      R"({"sequences":[{"protein":{"id":"A","sequence":"AC","templates":[]}}]})"));
  assert(emptyTemplates.chains.size() == 1);

  // 3. userCCD overrides standard components in componentText / featurise.
  const std::string customGly =
      "data_GLY\n"
      "_chem_comp.id GLY\n"
      "_chem_comp.type 'PEPTIDE LINKING'\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N N 0 N 0.0 0.0 0.0\n"
      "CA C 0 N 7.0 0.0 0.0\n"
      "C C 0 N 14.0 0.0 0.0\n"
      "O O 0 N 14.0 1.2 0.0\n"
      "loop_\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "N CA SING\n"
      "CA C SING\n"
      "C O DOUB\n";

  const std::string jobJson = std::string(
      R"({"sequences":[{"protein":{"id":"A","sequence":"G","unpairedMsa":">q\nG\n","pairedMsa":"","templates":[]}}],"userCCD":)")
      + bioemu2::jsonQuote(customGly) + "}";
  const bioemu2::Job job = bioemu2::jobFromAf3Json(parseJson(jobJson));
  assert(job.userCcd.count("GLY") == 1);

  bioemu2::CcdReader noCcd = [](const std::string& code) -> std::string {
    throw std::runtime_error("unexpected CCD lookup: " + code);
  };
  // Verify userCCD takes precedence over standardComponentTexts() in componentText and featurise.
  assert(bioemu2::componentText(noCcd, "GLY", &job.userCcd).find("14.0") != std::string::npos);
  const bioemu2::Features F = bioemu2::featurise(job, noCcd, "structure", nullptr, {});
  assert(F.atoms == 4);
  // Centred x-coordinates of {0, 7, 14, 14} have mean 8.75, so N is at -8.75 (standard GLY is within +-2 A).
  assert(std::fabs(F.floats.at("template_coords")[0] - (-8.75f)) < 1e-3f);

  // 3b. userCCD ligand also resolves in bioemu2::steeringTables without calling the CCD reader.
  const std::string customLig =
      "data_ULG\n"
      "_chem_comp.id ULG\n"
      "_chem_comp.type NON-POLYMER\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 N 0.0 0.0 0.0\n"
      "O1 O 0 N 1.4 0.0 0.0\n"
      "loop_\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "C1 O1 SING\n";
  const std::string ligJobJson = std::string(
      R"({"sequences":[{"protein":{"id":"A","sequence":"G","unpairedMsa":">q\nG\n","pairedMsa":"","templates":[]}},{"ligand":{"id":"B","ccdCodes":["ULG"]}}],"userCCD":)")
      + bioemu2::jsonQuote(customLig) + "}";
  const bioemu2::Job ligJob = bioemu2::jobFromAf3Json(parseJson(ligJobJson));
  const bioemu2::Features Flig = bioemu2::featurise(ligJob, noCcd, "structure", nullptr, {});
  const bioemu2::SteeringTables steer = bioemu2::steeringTables(Flig, bioemu2::Stereo{}, &noCcd, 10.0, &ligJob.userCcd);
  assert(!steer.ints.at("rdkit_bounds_index").empty());

  // 4. Existing metalc coordination handling in 623e895 remains intact.
  const bioemu2::Job coordJob = bioemu2::jobFromAf3Json(parseJson(
      R"({"sequences":[{"protein":{"id":"A","sequence":"C","templates":[]}},{"ligand":{"id":"B","ccdCodes":["ZN"]}}],"bondedAtomPairs":[[["A",1,"SG"],["B",1,"ZN"]]],"bondedAtomOrders":["sing"],"bondedAtomTypes":["metalc"]})"));
  assert(coordJob.bonds.empty());
  assert(coordJob.coordination.size() == 1);
}

static void testSmilesDeclaredBondRemapping() {
  // Ethanol (CCO): AF3 names heavy atoms C1, C2, O1; canonical-rank naming renames them (e.g. C7, C6, O8 or similar).
  std::map<std::string, std::string> rename;
  const Component c = chem::canonicallyNamed(chem::smilesComponent("CCO", "LIG"), &rename);
  assert(rename.size() == 3);
  assert(rename.count("C1") == 1 && rename.count("O1") == 1);
  assert(c.atoms[0].name == rename["C1"]);

  // Direct remapSmilesBondAtoms check: SMILES ligand end is remapped, polymer end is unchanged.
  std::vector<DeclaredBond> bonds = {{{0, 1, true, "SG"}, {1, 1, true, "C1"}, 1}};
  std::map<int, std::map<std::string, std::string>> allRenames = {{0, rename}};
  remapSmilesBondAtoms(bonds, /*polymerChains=*/1, allRenames);
  assert(bonds[0].from.atom == "SG");
  assert(bonds[0].to.atom == rename["C1"]);

  // End-to-end ESMFold2 and Boltz-2 export with both a covalent bond and a metalc coordination bond
  // to a SMILES ligand using AF3 atom names ("C1" and "O1").
  const std::string jobText = R"({
    "name": "smiles_bond",
    "dialect": "alphafold3",
    "version": 1,
    "sequences": [
      {"protein": {"id": "A", "sequence": "AC", "unpairedMsa": ">q\nAC\n", "pairedMsa": "", "templates": []}},
      {"ligand": {"id": "B", "smiles": "CCO"}}
    ],
    "bondedAtomPairs": [[["A", 2, "SG"], ["B", 1, "C1"]], [["A", 1, "O"], ["B", 1, "O1"]]],
    "bondedAtomOrders": ["sing", "sing"],
    "bondedAtomTypes": ["covale", "metalc"]
  })";
  const std::string path = writeTempFile("r3-smiles-bond", jobText);

  {
    const Esmfold2Export ef2 = exportEsmfold2(Args({"unused-out", "--job=" + path}));
    const int n = (int)entryValues<int>(ef2.entries, "token_index").size();
    assert(n == 5);
    const auto tb = entryValues<float>(ef2.entries, "token_bonds");
    // Token 1 is CYS (residue 2 of A), token 2 is C1 (first heavy atom of CCO).
    assert(tb[1 * n + 2] == 1.f && tb[2 * n + 1] == 1.f);
    assert(ef2.pdb.find("LINK") != std::string::npos);
  }
  {
    const Af3Export b2 = exportAf3(Args({"unused-out", "--no-weights", "--family=boltz2", "--job=" + path}));
    assert(b2.tokens == 5);
    const auto tb = entryValues<float>(b2.entries, "batch.bondMatrix");
    assert(tb[1 * 5 + 2] == 1.f && tb[2 * 5 + 1] == 1.f);
    assert(b2.pdb.find("LINK") != std::string::npos);
  }
  unlink(path.c_str());
}

static void testAf2RecyclesValidation() {
  const std::string a3mPath = writeTempFile("r3-af2-recycles", ">q\nACDEFGHIK\n");
  char dirTmpl[] = "/tmp/opencode/r3-af2-w-XXXXXX";
  char* wdir = mkdtemp(dirTmpl);
  assert(wdir != nullptr);
  const std::string idxPath = std::string(wdir) + "/model.idx";
  {
    std::ofstream out(idxPath);
    assert(out.good());
    out << "m meta/multimer 0\n";
  }
  for (const std::string bad : {"-1", "abc", "1.5"}) {
    expectThrows([&] {
      (void)exportAf2(Args({"unused-out", "--weights=" + std::string(wdir), "--a3m=" + a3mPath, "--recycles=" + bad}));
    }, "invalid --recycles=" + bad);
  }
  const Af2Export ok = exportAf2(Args({"unused-out", "--weights=" + std::string(wdir), "--a3m=" + a3mPath, "--recycles=0"}));
  assert(!ok.said.empty() && ok.said.back().find("1 passes") != std::string::npos);
  unlink(idxPath.c_str());
  rmdir(wdir);
  unlink(a3mPath.c_str());
}

int main() {
  testHelicoWhitespaceContacts();
  testBoltz2ContactTableBounds();
  testMultilineMmCif();
  testBioemu2ValidationAndUserCcd();
  testSmilesDeclaredBondRemapping();
  testAf2RecyclesValidation();
  std::cout << "r3_safety_parity_test: all checks passed\n";
  return 0;
}
