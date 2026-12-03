#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace meshcut {
Edge edgeKey(int a, int b) { return {{std::min(a,b), std::max(a,b)}}; }

double triangleArea(const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c) {
    Eigen::Vector3d ab = b-a, ac = c-a, bc = c-b;
    if (!ab.allFinite() || !ac.allFinite() || !bc.allFinite())
        throw std::runtime_error("triangle edge difference overflow");
    const double scale = std::max({ab.cwiseAbs().maxCoeff(), ac.cwiseAbs().maxCoeff(), bc.cwiseAbs().maxCoeff()});
    if (!(scale > 0)) throw std::runtime_error("zero-area triangle");
    ab /= scale; ac /= scale; bc /= scale;
    const double cross = ab.cross(ac).stableNorm();
    const double ell2 = std::max({ab.squaredNorm(), ac.squaredNorm(), bc.squaredNorm()});
    if (!std::isfinite(cross) || cross <= 64*std::numeric_limits<double>::epsilon()*ell2)
        throw std::runtime_error("numerically degenerate triangle (2*area <= 64*u*ell^2)");
    // Multiply in this order to avoid squaring scale prematurely.
    const double area = (0.5*cross*scale)*scale;
    if (!std::isfinite(area) || !(area > 0))
        throw std::runtime_error("triangle area cannot be represented as a finite positive double; rescale coordinates");
    return area;
}

Validation validateMesh(const TriangleMesh& m, bool allowEmpty) {
    if (m.V.cols()!=3 || m.F.cols()!=3 || !m.V.allFinite()) throw std::runtime_error("invalid mesh dimensions or nonfinite coordinates");
    Validation result;
    if (m.F.rows()==0 || m.V.rows()==0) {
        if (allowEmpty && m.F.rows()==0 && m.V.rows()==0) return result;
        throw std::runtime_error("empty input mesh");
    }
    struct Incidence { int face; Edge directed; };
    std::map<Edge, std::vector<Incidence>> edges;
    std::set<Face> faces;
    std::vector<std::map<int,std::set<int>>> links(m.V.rows());
    std::vector<std::vector<int>> adjacent(m.F.rows());
    double correction = 0;
    for (int f=0; f<m.F.rows(); ++f) {
        Face v{{m.F(f,0),m.F(f,1),m.F(f,2)}};
        for (int i:v) if (i<0 || i>=m.V.rows()) throw std::runtime_error("invalid vertex reference at face index " + std::to_string(f));
        Face sorted=v; std::sort(sorted.begin(),sorted.end());
        if (sorted[0]==sorted[1] || sorted[1]==sorted[2]) throw std::runtime_error("repeated vertex at face index " + std::to_string(f));
        if (!faces.insert(sorted).second) throw std::runtime_error("duplicate face index " + std::to_string(f));
        double area;
        try { area=triangleArea(m.V.row(v[0]),m.V.row(v[1]),m.V.row(v[2])); }
        catch (const std::exception& e) { throw std::runtime_error("face index " + std::to_string(f)+": "+e.what()); }
        const double y=area-correction, sum=result.area+y;
        correction=(sum-result.area)-y; result.area=sum;
        for (int k=0;k<3;++k) {
            const int a=v[k], b=v[(k+1)%3], c=v[(k+2)%3];
            edges[edgeKey(a,b)].push_back({f,{{a,b}}});
            links[a][b].insert(c); links[a][c].insert(b);
        }
    }
    if (!std::isfinite(result.area)) throw std::runtime_error("total area overflow; rescale coordinates");
    for (const auto& item:edges) {
        const auto& e=item.second;
        if (e.size()>2) throw std::runtime_error("nonmanifold edge " + std::to_string(item.first[0])+","+std::to_string(item.first[1]));
        if (e.size()==1) result.boundary[item.first]=e[0].directed;
        else {
            if (e[0].directed==e[1].directed) throw std::runtime_error("inconsistent orientation across edge");
            adjacent[e[0].face].push_back(e[1].face); adjacent[e[1].face].push_back(e[0].face);
        }
    }
    for (int v=0;v<m.V.rows();++v) {
        const auto& link=links[v]; if (link.empty()) continue;
        int ends=0;
        for (const auto& item:link) {
            if (item.second.size()==1) ++ends;
            else if (item.second.size()!=2) throw std::runtime_error("nonmanifold vertex link at vertex index " + std::to_string(v));
        }
        std::set<int> visited;
        std::vector<int> stack{link.begin()->first};
        while (!stack.empty()) {
            int a=stack.back(); stack.pop_back();
            if (!visited.insert(a).second) continue;
            for (int b:link.at(a)) stack.push_back(b);
        }
        if ((ends!=0 && ends!=2) || visited.size()!=link.size())
            throw std::runtime_error("nonmanifold vertex link (not one cycle/path) at vertex index " + std::to_string(v));
    }
    std::vector<bool> seen(m.F.rows(),false);
    for (int f=0;f<m.F.rows();++f) if (!seen[f]) {
        ++result.components; std::vector<int> stack{f};
        while (!stack.empty()) {
            int g=stack.back(); stack.pop_back(); if (seen[g]) continue; seen[g]=true;
            for (int h:adjacent[g]) stack.push_back(h);
        }
    }
    return result;
}
}
