#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace meshcut {
void repairCutBoundary(SplitResult&, const std::set<Edge>&, const CutOptions&);

SplitResult splitByPlane(const TriangleMesh& m, const Plane& plane, const CutOptions& options) {
    SplitResult r; r.input_validation=validateMesh(m);
    for (const auto& tolerance : {options.repair_boundary_tolerance, options.repair_flip_tolerance}) {
        if (tolerance && (!std::isfinite(*tolerance) || *tolerance < 0))
            throw std::runtime_error("repair tolerances must be finite and >= 0");
        if (tolerance && (!options.repair_boundary || options.repair_method != BoundaryRepairMethod::QemFlip))
            throw std::runtime_error("repair tolerances require QEM and flip repair");
    }
    r.input_vertices=int(m.V.rows()); r.input_faces=int(m.F.rows()); r.plane=plane;
    if (!plane.point.allFinite() || !plane.normal.allFinite()) throw std::runtime_error("plane point/normal must be finite");
    double ns=plane.normal.cwiseAbs().maxCoeff();
    if (!(ns>0)) throw std::runtime_error("plane normal must be nonzero");
    r.normalized_normal=plane.normal/ns; r.normalized_normal.normalize();
    std::set<int> used;
    std::set<Edge> inputEdges;
    for (int f=0;f<m.F.rows();++f) for (int k=0;k<3;++k) {
        used.insert(m.F(f,k)); inputEdges.insert(edgeKey(m.F(f,k),m.F(f,(k+1)%3)));
    }
    Eigen::Vector3d low=m.V.row(*used.begin()), high=low;
    for (int i:used) { low=low.cwiseMin(m.V.row(i).transpose()); high=high.cwiseMax(m.V.row(i).transpose()); }
    r.L=(high-low).stableNorm();
    if (!(r.L>0) || !std::isfinite(r.L)) throw std::runtime_error("referenced bounding box diagonal L is zero or nonfinite");
    r.epsilon=options.epsilon.value_or(1e-9*r.L);
    if (!(r.epsilon>0) || !std::isfinite(r.epsilon)) throw std::runtime_error("epsilon must be finite and > 0");
    std::vector<double> distance(m.V.rows()); std::vector<int> sign(m.V.rows());
    for (int i=0;i<m.V.rows();++i) {
        Eigen::Vector3d v=m.V.row(i);
        distance[i]=r.normalized_normal.dot(v-plane.point);
        if (!std::isfinite(distance[i])) throw std::runtime_error("signed distance overflow at vertex index "+std::to_string(i));
        sign[i]=distance[i]>r.epsilon ? 1 : (distance[i]<-r.epsilon ? -1 : 0);
        r.vertices.push_back({i,i,{{-1,-1}},0,v});
    }
    auto context=[&](int f) {
        std::ostringstream s; s<<std::setprecision(17)<<"source face index "<<f<<" (MSH element ID "<<f+1<<"), epsilon="<<r.epsilon<<", distances=[";
        for (int k=0;k<3;++k) s<<(k?",":"")<<distance[m.F(f,k)];
        return s.str()+"]";
    };
    for (int f=0;f<m.F.rows();++f) if (!sign[m.F(f,0)] && !sign[m.F(f,1)] && !sign[m.F(f,2)])
        throw std::runtime_error("coplanar face: "+context(f));
    std::map<Edge,int> intersection;
    auto crossing=[&](int i,int j) {
        if (!sign[i]) return i;
        if (!sign[j]) return j;
        Edge e=edgeKey(i,j);
        auto found=intersection.find(e); if (found!=intersection.end()) return found->second;
        if (sign[i]==sign[j]) throw std::runtime_error("internal clipping error: same-sign crossing");
        // Scale both distances before subtraction to avoid overflow in di-dj.
        double scale=std::max(std::abs(distance[e[0]]),std::abs(distance[e[1]]));
        double a=distance[e[0]]/scale, b=distance[e[1]]/scale, denominator=a-b;
        double t=a/denominator;
        if (!std::isfinite(denominator) || !std::isfinite(t) || !(t>0 && t<1)) throw std::runtime_error("unrepresentable edge-plane intersection parameter");
        Eigen::Vector3d q=(1-t)*m.V.row(e[0]).transpose()+t*m.V.row(e[1]).transpose();
        if (!q.allFinite()) throw std::runtime_error("nonfinite edge-plane intersection");
        if (r.vertices.size()>=size_t(std::numeric_limits<int>::max())) throw std::runtime_error("global vertex index overflow");
        int g=int(r.vertices.size()); r.vertices.push_back({g,-1,e,t,q}); intersection[e]=g; return g;
    };
    std::array<std::vector<Face>,2> faces;
    std::array<std::vector<int>,2> sources;
    for (int f=0;f<m.F.rows();++f) {
        double areaSum=0;
        try {
            Eigen::Vector3d a=m.V.row(m.F(f,0)), b=m.V.row(m.F(f,1)), c=m.V.row(m.F(f,2));
            Eigen::Vector3d ab=b-a, ac=c-a;
            double scale=std::max(ab.cwiseAbs().maxCoeff(),ac.cwiseAbs().maxCoeff());
            Eigen::Vector3d sourceNormal=(ab/scale).cross(ac/scale);
            for (int side=0;side<2;++side) {
                const int s=side==0 ? 1 : -1;
                std::vector<int> polygon;
                auto append=[&](int g) { if (polygon.empty() || polygon.back()!=g) polygon.push_back(g); };
                for (int k=0;k<3;++k) {
                    int i=m.F(f,k), j=m.F(f,(k+1)%3);
                    bool inI=sign[i]*s>=0, inJ=sign[j]*s>=0;
                    if (inI) append(i);
                    if (inI!=inJ) append(crossing(i,j));
                }
                if (polygon.size()>1 && polygon.front()==polygon.back()) polygon.pop_back();
                if (polygon.size()>4) throw std::runtime_error("internal clipping polygon exceeds four vertices");
                for (size_t k=1;k+1<polygon.size();++k) {
                    Face tri{{polygon[0],polygon[k],polygon[k+1]}};
                    const auto& p=r.vertices[tri[0]].position;
                    const auto& q=r.vertices[tri[1]].position;
                    const auto& z=r.vertices[tri[2]].position;
                    double area=triangleArea(p,q,z);
                    Eigen::Vector3d pq=q-p,pz=z-p;
                    double sc=std::max(pq.cwiseAbs().maxCoeff(),pz.cwiseAbs().maxCoeff());
                    if ((pq/sc).cross(pz/sc).dot(sourceNormal)<=0) throw std::runtime_error("generated triangle orientation mismatch");
                    areaSum+=area; faces[side].push_back(tri); sources[side].push_back(f);
                }
            }
            double sourceArea=triangleArea(a,b,c);
            if (!std::isfinite(areaSum) || std::abs(areaSum/sourceArea-1)>1e-10)
                throw std::runtime_error("per-source-face area conservation failed (relative tolerance 1e-10)");
        } catch (const std::exception& e) { throw std::runtime_error(context(f)+": "+e.what()); }
    }
    r.intersection_count=int(intersection.size());
    for (int side=0;side<2;++side) {
        std::string name=side==0?"positive":"negative";
        try { r.parts[side]=reindex(name,r.vertices,faces[side],sources[side]); }
        catch (const std::exception& e) { throw std::runtime_error(name+" output validation failed: "+e.what()); }
        for (int g:r.parts[side].local_to_global) {
            double d=r.normalized_normal.dot(r.vertices[g].position-plane.point);
            if (!std::isfinite(d) || (side==0 ? d < -r.epsilon : d > r.epsilon))
                throw std::runtime_error(name+" half-space validation failed at global vertex "+std::to_string(g)+"; intersection roundoff exceeds epsilon");
        }
    }
    std::array<std::set<Edge>,2> outputEdges;
    for (int s=0;s<2;++s) for (const auto& face:faces[s])
        for (int k=0;k<3;++k) outputEdges[s].insert(edgeKey(face[k],face[(k+1)%3]));
    std::array<std::map<Edge,Edge>,2> globalBoundary;
    for (int s=0;s<2;++s) for (const auto& entry:r.parts[s].validation.boundary) {
        Edge local=entry.second;
        globalBoundary[s][edgeKey(r.parts[s].local_to_global[local[0]],r.parts[s].local_to_global[local[1]])]=local;
    }
    std::set<int> cutVertices; std::set<Edge> cutEdges;
    for (const auto& item:globalBoundary[0]) {
        auto other=globalBoundary[1].find(item.first);
        if (other==globalBoundary[1].end()) continue;
        auto a=item.second,b=other->second;
        if (r.parts[0].local_to_global[a[0]]!=r.parts[1].local_to_global[b[1]] || r.parts[0].local_to_global[a[1]]!=r.parts[1].local_to_global[b[0]])
            throw std::runtime_error("cut boundary orientation mismatch");
        r.cut_boundary.push_back({item.first,a,b}); cutEdges.insert(item.first);
        cutVertices.insert(item.first[0]); cutVertices.insert(item.first[1]);
    }
    auto support=[&](int g) {
        const auto& v=r.vertices[g];
        if (v.original_vertex_index>=0) return std::set<int>{v.original_vertex_index};
        return std::set<int>{v.original_edge[0],v.original_edge[1]};
    };
    for (int s=0;s<2;++s) for (const auto& item:globalBoundary[s]) {
        auto indices=support(item.first[0]), b=support(item.first[1]); indices.insert(b.begin(),b.end());
        bool original=false;
        if (indices.size()==2) {
            Edge e{{*indices.begin(),*indices.rbegin()}};
            if (r.input_validation.boundary.count(e)) { r.original_boundary.push_back({s,item.second,e}); original=true; }
        }
        if (!original && !cutEdges.count(item.first)) throw std::runtime_error("unclassified output boundary edge");
    }
    for (int i=0;i<m.V.rows();++i) if (!sign[i] && !cutVertices.count(i)) {
        Contact c; c.kind="vertex"; c.original_vertices={i};
        for (int s=0;s<2;++s) {
            auto it=r.parts[s].global_to_local.find(i);
            if (it!=r.parts[s].global_to_local.end()) c.local_references[s].push_back({it->second});
        }
        r.plane_contact.push_back(c);
    }
    for (const Edge& e:inputEdges) if (!sign[e[0]] && !sign[e[1]] && !cutEdges.count(e)) {
        Contact c; c.kind="edge"; c.original_vertices={e[0],e[1]};
        for (int s=0;s<2;++s) {
            auto a=r.parts[s].global_to_local.find(e[0]), b=r.parts[s].global_to_local.find(e[1]);
            if (outputEdges[s].count(e)) c.local_references[s].push_back({a->second,b->second});
        }
        r.plane_contact.push_back(c);
    }
    if (options.repair_boundary) repairCutBoundary(r, inputEdges, options);
    return r;
}
}
