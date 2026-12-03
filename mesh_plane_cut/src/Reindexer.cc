#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <set>
#include <stdexcept>
namespace meshcut {
Part reindex(const std::string& side, const std::vector<VertexOrigin>& pool,
             const std::vector<Face>& faces, const std::vector<int>& sources) {
    if (faces.size()!=sources.size()) throw std::runtime_error("face provenance size mismatch");
    Part p; p.side=side; p.source_face_index=sources;
    std::set<int> used;
    for (const auto& f:faces) for (int g:f) used.insert(g);
    p.local_to_global.assign(used.begin(),used.end());
    p.mesh.V.resize(used.size(),3); p.mesh.F.resize(faces.size(),3);
    for (int i=0;i<int(p.local_to_global.size());++i) {
        int g=p.local_to_global[i]; p.global_to_local[g]=i; p.mesh.V.row(i)=pool.at(g).position;
    }
    for (int i=0;i<int(faces.size());++i) for (int k=0;k<3;++k) p.mesh.F(i,k)=p.global_to_local.at(faces[i][k]);
    p.validation=validateMesh(p.mesh,true); return p;
}
}
