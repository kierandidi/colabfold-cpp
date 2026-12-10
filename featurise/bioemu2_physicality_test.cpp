// Batch driver for the independent LocalFold JS oracle in the adjacent .mjs test.
#include "bioemu2_physicality.h"
#include <iostream>
int main(int argc,char** argv) {
  if (argc != 2) { std::cerr << "Usage: bioemu2_physicality_test cases.json\n"; return 2; }
  try {
    using namespace lf::input;
    using lf::Json;
    auto requests=json(read(argv[1]));Json results=array();
    for(const auto& request:requests.a) {
      std::vector<lf::bioemu2::physicality::Point> coordinates;
      for(const auto& row:request.get("coordinates")->a) {
        lf::bioemu2::physicality::Point xyz;
        for(int k=0;k<3;++k) xyz[k]=row.a[k].isNull()?NAN:row.a[k].n;
        coordinates.push_back(xyz);
      }
      Json row=object();field(row,"name")=*request.get("name");
      field(row,"report")=lf::bioemu2::physicality::check(*request.get("topology"),coordinates,request.get("mode")->s);
      results.a.push_back(row);
    }
    std::cout<<dump(results);return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
