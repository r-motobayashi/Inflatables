#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <random>
#include <sstream>
#include <stdexcept>
using namespace meshcut;
int checks=0;
void require(bool b,const std::string& message) { ++checks; if (!b) throw std::runtime_error(message); }
void rejects(const std::function<void()>& f,const std::string& text) {
    bool failed=false; try { f(); } catch (const std::exception& e) { failed=true; require(std::string(e.what()).find(text)!=std::string::npos,"unexpected error: "+std::string(e.what())); }
    require(failed,"expected rejection: "+text);
}
TriangleMesh make(const std::vector<Eigen::Vector3d>& v,const std::vector<Face>& f) {
    TriangleMesh m; m.V.resize(v.size(),3); m.F.resize(f.size(),3);
    for (int i=0;i<int(v.size());++i) m.V.row(i)=v[i];
    for (int i=0;i<int(f.size());++i) for (int k=0;k<3;++k) m.F(i,k)=f[i][k]; return m;
}
Plane zplane{{0,0,0},{0,0,1}};
// These invariants describe the exact partition before optional boundary repair.
SplitResult splitExact(const TriangleMesh& mesh, const Plane& plane, CutOptions options = {}) {
    options.repair_boundary = false;
    return splitByPlane(mesh, plane, options);
}

void invariants(const TriangleMesh& m,const SplitResult& r) {
    std::vector<double> areas(m.F.rows(),0);
    for (const auto& p:r.parts) {
        auto valid=validateMesh(p.mesh,true); (void)valid;
        std::set<int> used;
        require(p.mesh.V.cols()==3 && p.mesh.F.cols()==3,"empty matrix shape");
        for (int f=0;f<p.mesh.F.rows();++f) {
            int source=p.source_face_index[f];
            Eigen::Vector3d a=m.V.row(m.F(source,0)),b=m.V.row(m.F(source,1)),c=m.V.row(m.F(source,2));
            Eigen::Vector3d ab=b-a,ac=c-a; double scale=std::max(ab.norm(),ac.norm());
            Eigen::Vector3d normal=(ab/scale).cross(ac/scale);
            Eigen::Vector3d q0=p.mesh.V.row(p.mesh.F(f,0)),q1=p.mesh.V.row(p.mesh.F(f,1)),q2=p.mesh.V.row(p.mesh.F(f,2));
            require(normal.dot(((q1-q0)/scale).cross((q2-q0)/scale))>0,"source orientation");
            areas[source]+=triangleArea(q0,q1,q2);
            for (int k=0;k<3;++k) {
                int local=p.mesh.F(f,k); used.insert(local);
                Eigen::Vector3d q=p.mesh.V.row(local);
                require(std::abs(normal.dot((q-a)/scale))<1e-12,"source plane membership");
                double d=r.normalized_normal.dot(q-r.plane.point);
                require(p.side=="positive" ? d>=-r.epsilon : d<=r.epsilon,"half-space membership");
            }
        }
        require(used.size()==size_t(p.mesh.V.rows()),"unused output vertex");
        if (p.mesh.F.rows()) {
            std::stringstream ss; writeMSH22(ss,p.mesh); auto back=readMSH22(ss);
            require(back.V==p.mesh.V && back.F==p.mesh.F,"round trip exact double/index equality");
        }
        for (int l=0;l<p.mesh.V.rows();++l) require(p.mesh.V.row(l).transpose()==r.vertices[p.local_to_global[l]].position,"local/global equality");
    }
    for (int f=0;f<m.F.rows();++f) require(std::abs(areas[f]/triangleArea(m.V.row(m.F(f,0)),m.V.row(m.F(f,1)),m.V.row(m.F(f,2)))-1)<1e-10,"per-source area");
    for (const auto& v:r.vertices) if (v.original_vertex_index<0) {
        Eigen::Vector3d q=(1-v.t)*m.V.row(v.original_edge[0]).transpose()+v.t*m.V.row(v.original_edge[1]).transpose();
        require(q==v.position,"intersection reconstruction");
    }
    for (const auto& b:r.cut_boundary) {
        require(r.parts[0].local_to_global[b.positive_edge[0]]==r.parts[1].local_to_global[b.negative_edge[1]],"boundary reverse direction");
        require(r.parts[0].local_to_global[b.positive_edge[1]]==r.parts[1].local_to_global[b.negative_edge[0]],"boundary reverse direction");
    }
}
int main() {
 try {
    // All 27 sign triples, every cyclic permutation and orientation reversal.
    for (int a=-1;a<=1;++a) for (int b=-1;b<=1;++b) for (int c=-1;c<=1;++c) {
        std::vector<int> order{0,1,2};
        do {
            auto m=make({{0,0,double(a)},{2,0,double(b)},{0,2,double(c)}},{{{order[0],order[1],order[2]}}});
            if (!a && !b && !c) { rejects([&]{splitExact(m,zplane);},"coplanar"); continue; }
            auto r=splitExact(m,zplane); invariants(m,r);
            int pos=(a>0)+(b>0)+(c>0),neg=(a<0)+(b<0)+(c<0),on=3-pos-neg;
            int total=(pos && neg)?(on?2:3):1;
            require(r.parts[0].mesh.F.rows()+r.parts[1].mesh.F.rows()==total,"sign-case face count");
            require(r.intersection_count==pos*neg,"strict crossing count");
            require(r.cut_boundary.size()==size_t(pos && neg),"single face cut count");
            auto inv=splitExact(m,{{0,0,0},{0,0,-1}});
            require(r.parts[0].mesh.V==inv.parts[1].mesh.V && r.parts[0].mesh.F==inv.parts[1].mesh.F,"normal reversal");
            auto scaled=splitExact(m,{{0,0,0},{0,0,1e308}});
            require(r.parts[0].mesh.V==scaled.parts[0].mesh.V && r.parts[0].mesh.F==scaled.parts[0].mesh.F,"normal positive scale");
        } while (std::next_permutation(order.begin(),order.end()));
    }
    auto quad=make({{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0}},{{{0,1,2}},{{0,2,3}}});
    Plane xp{{0,0,0},{1,0,0}};
    auto qr=splitExact(quad,xp); invariants(quad,qr);
    require(qr.intersection_count==3 && qr.cut_boundary.size()==2,"shared edge cache");
    require(qr.original_boundary.size()==6,"original boundary fragments");
    int shared=-1; for (const auto& v:qr.vertices) if (v.original_edge==Edge{{0,2}}) shared=v.global_vertex_id;
    require(shared>=0,"shared intersection exists");
    for (const auto& part:qr.parts) require(std::count(part.local_to_global.begin(),part.local_to_global.end(),shared)==1,"one local vertex per shared intersection");
    std::ostringstream meta1,meta2; writeMetadata(meta1,qr,"x"); writeMetadata(meta2,splitExact(quad,xp),"x"); require(meta1.str()==meta2.str(),"deterministic metadata");
    auto edge=make({{0,0,0},{1,0,0},{0,1,1},{0,-1,-1}},{{{0,1,2}},{{1,0,3}}});
    auto er=splitExact(edge,zplane); invariants(edge,er); require(er.intersection_count==0 && er.cut_boundary.size()==1,"ON original edge cut");
    edge.V(3,2)=1; er=splitExact(edge,zplane); invariants(edge,er);
    require(er.cut_boundary.empty() && er.plane_contact.size()==3,"internal ON edge contact");
    auto oct=make({{1,0,0},{0,1,0},{-1,0,0},{0,-1,0},{0,0,1},{0,0,-1}},
        {{{0,1,4}},{{1,2,4}},{{2,3,4}},{{3,0,4}},{{1,0,5}},{{2,1,5}},{{3,2,5}},{{0,3,5}}});
    auto sphere=splitExact(oct,{{0,0,0.2},{0,0,1}}); invariants(oct,sphere);
    require(sphere.original_boundary.empty() && sphere.cut_boundary.size()==4,"closed surface no caps");
    require(sphere.parts[0].validation.boundary.size()==4 && sphere.parts[1].validation.boundary.size()==4,"open cut results");
    std::mt19937 random(20261003); std::uniform_real_distribution<double> dist(-1,1);
    for (int i=0;i<150;++i) {
        Plane p{{0.3*dist(random),0.3*dist(random),0.3*dist(random)},{dist(random),dist(random),dist(random)}};
        auto r=splitExact(oct,p); invariants(oct,r);
        auto repaired=splitByPlane(oct,p);
        require(repaired.cut_boundary.size() + repaired.repair.shared_collapses == r.cut_boundary.size(),
                "repair preserves the shared seam after paired contractions");
        for (int s=0; s<2; ++s)
            require(repaired.repair.min_angle_after[s] >= repaired.repair.min_angle_before[s],
                    "repair does not decrease the minimum angle");
    }
    auto tangent=splitExact(oct,{{0,0,1},{0,0,1}}); invariants(oct,tangent); require(tangent.parts[0].mesh.F.rows()==0 && tangent.plane_contact.size()==1,"tangent vertex");
    auto far=splitExact(oct,{{0,0,5},{0,0,1}}); invariants(oct,far); require(far.parts[0].mesh.V.rows()==0,"empty side");
    auto disjoint=make({{0,0,1},{1,0,1},{0,1,1},{3,0,1},{4,0,1},{3,1,1}},{{{0,1,2}},{{3,4,5}}});
    require(splitExact(disjoint,zplane).parts[0].validation.components==2,"multiple components");
    auto saddle=make({{0,0,0},{1,0,1},{0,1,-1},{-1,0,1},{0,-1,-1}},{{{0,1,2}},{{0,2,3}},{{0,3,4}},{{0,4,1}}});
    validateMesh(saddle); rejects([&]{splitExact(saddle,zplane);},"nonmanifold vertex link");
    for (double eps:{1e-6,1e-9}) for (double d:{-eps,eps,std::nextafter(eps,0.),std::nextafter(-eps,0.),std::nextafter(eps,1.),std::nextafter(-eps,-1.)}) {
        auto m=make({{0,0,d},{1,0,1},{0,1,1}},{{{0,1,2}}});
        auto r=splitExact(m,zplane,{eps}); invariants(m,r);
        require(r.intersection_count==(d < -eps ? 2:0),"epsilon strict threshold");
        require(r.plane_contact.size()==size_t(std::abs(d)<=eps),"ON threshold inclusion");
    }
    auto tiny=make({{0,0,1e-12},{1,0,-1},{0,1,-1}},{{{0,1,2}}});
    auto tr=splitExact(tiny,zplane,{1e-13}); invariants(tiny,tr);
    // Near an existing endpoint, the generated fan has a numerically degenerate sliver.
    tiny.V(0,2)=1e-16; rejects([&]{splitExact(tiny,zplane,{1e-18});},"source face index");
    for (double scale:{1e-100,1e-5,1e5,1e100}) {
        auto m=quad; m.V*=scale; auto r=splitExact(m,xp,{1e-9*scale}); invariants(m,r);
        require(r.parts[0].mesh.F==qr.parts[0].mesh.F && r.parts[1].mesh.F==qr.parts[1].mesh.F,"uniform scaling topology");
    }
    auto unused=quad; unused.V.conservativeResize(5,3); unused.V.row(4)<<1e100,1e100,1e100;
    auto ur=splitExact(unused,xp); require(ur.L==qr.L && ur.parts[0].mesh.V==qr.parts[0].mesh.V,"unused vertices excluded from L/output");
    rejects([&]{splitExact(quad,{{0,0,0},{0,0,0}});},"nonzero");
    rejects([&]{splitExact(quad,{{0,0,0},{0,0,std::numeric_limits<double>::infinity()}});},"finite");
    rejects([&]{splitExact(quad,{{0,0,std::numeric_limits<double>::quiet_NaN()},{0,0,1}});},"finite");
    auto nonfinite=quad; nonfinite.V(0,0)=std::numeric_limits<double>::infinity();
    rejects([&]{validateMesh(nonfinite);},"nonfinite");
    auto invalidRef=quad; invalidRef.F(0,0)=99; rejects([&]{validateMesh(invalidRef);},"reference");
    rejects([&]{validateMesh(TriangleMesh{});},"empty");
    for (double e:{0.,-1.,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) rejects([&]{splitExact(quad,xp,{e});},"epsilon");
    auto on=make({{0,0,0.5e-9},{1,0,-0.5e-9},{0,1,0}},{{{0,1,2}}}); rejects([&]{splitExact(on,zplane,{1e-9});},"coplanar");
    auto duplicate=quad; duplicate.F.row(1)=duplicate.F.row(0); rejects([&]{validateMesh(duplicate);},"duplicate");
    auto orientation=quad; std::swap(orientation.F(1,0),orientation.F(1,1)); rejects([&]{validateMesh(orientation);},"orientation");
    auto repeated=quad; repeated.F(0,1)=repeated.F(0,0); rejects([&]{validateMesh(repeated);},"repeated");
    auto deg=make({{0,0,0},{1,0,0},{2,0,0}},{{{0,1,2}}}); rejects([&]{validateMesh(deg);},"degenerate");
    auto bow=make({{0,0,0},{1,0,0},{0,1,0},{-1,0,0},{0,-1,0}},{{{0,1,2}},{{0,3,4}}}); rejects([&]{validateMesh(bow);},"vertex link");
    auto nonedge=make({{0,0,0},{1,0,0},{0,1,0},{0,-1,0},{0,0,1}},{{{0,1,2}},{{1,0,3}},{{0,1,4}}}); rejects([&]{validateMesh(nonedge);},"nonmanifold edge");
    std::cout<<checks<<" geometric, topology, provenance and round-trip checks passed\n";
 } catch (const std::exception& e) { std::cerr<<"FAIL after "<<checks<<" checks: "<<e.what()<<'\n'; return 1; }
}
