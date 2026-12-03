#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <iostream>
#include <set>
#include <stdexcept>
#include <cmath>
namespace {
double number(const std::string& value) { size_t n=0; double d=std::stod(value,&n); if (n!=value.size() || !std::isfinite(d)) throw std::runtime_error("expected finite number: "+value); return d; }
}
int main(int argc,char** argv) {
    try {
        std::string input,output; meshcut::Plane plane; meshcut::CutOptions options; std::set<std::string> seen;
        for (int i=1;i<argc;++i) {
            std::string arg=argv[i];
            if (arg=="--help" || arg=="-h") {
                std::cout<<"Usage: mesh_plane_cut --input input.msh --point x y z --normal nx ny nz\n"
                    "                      --output-dir NEW_DIRECTORY [--epsilon distance] [--no-repair]\n"
                    "MSH 2.2 ASCII or binary, oriented manifold triangle surface only. No caps are added.\n"
                    "Positive follows normal; negative opposes normal. Distances use mesh units.\n"
                    "epsilon > 0 is absolute; default 1e-9 * referenced bounding box diagonal.\n"
                    "ON vertices (|distance| <= epsilon) retain their original coordinates.\n"
                    "The shared cut boundary and nearby triangles are repaired by default.\n"
                    "--repair-method short-edge (default) or qem-flip.\n"
                    "--repair-boundary-tolerance distance and --repair-flip-tolerance distance\n"
                    "  apply only to qem-flip; each defaults to 0.01 * median input edge length.\n"
                    "Empty sides have no MSH file; metadata records empty=true, file=null.\n"
                    "Output directory must not exist. Coplanar faces and nonmanifold outputs fail.\n"; return 0;
            }
            if (!seen.insert(arg).second) throw std::runtime_error("duplicate option: "+arg);
            auto next=[&]() { if (++i>=argc) throw std::runtime_error("missing value for "+arg); return std::string(argv[i]); };
            if (arg=="--input") input=next();
            else if (arg=="--output-dir") output=next();
            else if (arg=="--epsilon") options.epsilon=number(next());
            else if (arg=="--no-repair") options.repair_boundary=false;
            else if (arg=="--repair-method") {
                const auto method=next();
                if (method=="short-edge") options.repair_method=meshcut::BoundaryRepairMethod::ShortEdge;
                else if (method=="qem-flip") options.repair_method=meshcut::BoundaryRepairMethod::QemFlip;
                else throw std::runtime_error("unknown repair method: "+method);
            }
            else if (arg=="--repair-boundary-tolerance") options.repair_boundary_tolerance=number(next());
            else if (arg=="--repair-flip-tolerance") options.repair_flip_tolerance=number(next());
            else if (arg=="--point" || arg=="--normal") {
                Eigen::Vector3d v; for (int k=0;k<3;++k) v[k]=number(next());
                if (arg=="--point") plane.point=v; else plane.normal=v;
            } else throw std::runtime_error("unknown option: "+arg);
        }
        if (input.empty() || output.empty() || !seen.count("--point") || !seen.count("--normal")) throw std::runtime_error("required: --input --point --normal --output-dir (see --help)");
        if (!options.repair_boundary && seen.count("--repair-method"))
            throw std::runtime_error("--no-repair and --repair-method are mutually exclusive");
        auto mesh=meshcut::readMSH22(input); auto result=meshcut::splitByPlane(mesh,plane,options);
        meshcut::saveResult(result,input,output);
        std::cout<<"positive: "<<result.parts[0].mesh.F.rows()<<" faces; negative: "<<result.parts[1].mesh.F.rows()<<" faces; cut boundary: "<<result.cut_boundary.size()<<" edges\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<"mesh_plane_cut: "<<e.what()<<'\n'; return 1; }
}
