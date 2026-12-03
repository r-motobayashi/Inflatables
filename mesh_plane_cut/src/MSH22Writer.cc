#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
namespace meshcut {
void writeMSH22(std::ostream& out, const TriangleMesh& m) {
    validateMesh(m);
    out.imbue(std::locale::classic()); out<<std::setprecision(std::numeric_limits<double>::max_digits10);
    out<<"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n"<<m.V.rows()<<'\n';
    for (int i=0;i<m.V.rows();++i) out<<i+1<<' '<<m.V(i,0)<<' '<<m.V(i,1)<<' '<<m.V(i,2)<<'\n';
    out<<"$EndNodes\n$Elements\n"<<m.F.rows()<<'\n';
    for (int i=0;i<m.F.rows();++i) out<<i+1<<" 2 0 "<<m.F(i,0)+1<<' '<<m.F(i,1)+1<<' '<<m.F(i,2)+1<<'\n';
    out<<"$EndElements\n";
    if (!out) throw std::runtime_error("MSH write failed");
}
}
