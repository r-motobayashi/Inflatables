#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#if defined(__linux__)
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <system_error>
#endif
namespace meshcut {
namespace {
void quote(std::ostream& o,const std::string& s) {
    o<<'"';
    constexpr char hex[]="0123456789abcdef";
    for (unsigned char c:s) {
        if (c=='"' || c=='\\') o<<'\\'<<char(c);
        else if (c<32) o<<"\\u00"<<hex[c>>4]<<hex[c&15];
        else o<<char(c);
    }
    o<<'"';
}
template<class Range> void ints(std::ostream& o,const Range& r) { o<<'['; bool first=true; for (int i:r) { if (!first) o<<','; first=false; o<<i; } o<<']'; }
void xyz(std::ostream& o,const Eigen::Vector3d& v) { o<<'['<<v[0]<<','<<v[1]<<','<<v[2]<<']'; }
void validation(std::ostream& o,const Validation& v,int nf) {
    o<<"{\"face_count\":"<<nf<<",\"components\":"<<v.components<<",\"area\":"<<v.area<<",\"boundary_edge_count\":"<<v.boundary.size()<<",\"manifold\":true,\"orientation_consistent\":true}";
}
void optionalNumber(std::ostream& o,const std::optional<double>& value) {
    if (value) o<<*value; else o<<"null";
}
void repairDecisions(std::ostream& o,const std::vector<RepairDecision>& decisions) {
    o<<"[";
    bool first=true;
    for (const auto& d:decisions) {
        if (!first) o<<',';
        first=false;
        o<<"{\"operation\":"; quote(o,d.operation);
        o<<",\"side\":"; quote(o,d.side);
        o<<",\"outcome\":"; quote(o,d.outcome);
        o<<",\"edge\":"; ints(o,d.edge);
        o<<",\"kept_vertex\":";
        if (d.kept_vertex) o<<*d.kept_vertex; else o<<"null";
        o<<",\"qem_cost\":["; optionalNumber(o,d.qem_cost[0]); o<<','; optionalNumber(o,d.qem_cost[1]);
        o<<"],\"min_angle_before_deg\":["; optionalNumber(o,d.min_angle_before[0]); o<<','; optionalNumber(o,d.min_angle_before[1]);
        o<<"],\"min_angle_after_deg\":["; optionalNumber(o,d.min_angle_after[0]); o<<','; optionalNumber(o,d.min_angle_after[1]);
        o<<"],\"deviation\":"; optionalNumber(o,d.deviation);
        o<<'}';
    }
    o<<']';
}
#if defined(__linux__)
void publishLinux(const std::filesystem::path& stage, const std::filesystem::path& dest) {
    if (::syscall(SYS_renameat2, AT_FDCWD, stage.c_str(), AT_FDCWD, dest.c_str(), RENAME_NOREPLACE) == 0)
        return;
    const int exclusiveError = errno;
    if (exclusiveError != EINVAL && exclusiveError != EOPNOTSUPP && exclusiveError != ENOSYS)
        throw std::system_error(exclusiveError, std::generic_category(), "cannot publish output directory: " + dest.string());

    // Lustre can reject RENAME_NOREPLACE. Reserve the name with mkdir so a
    // competing creator cannot have its output replaced by a plain rename.
    if (::mkdir(dest.c_str(), 0700) != 0) {
        const int error = errno;
        throw std::system_error(error, std::generic_category(), "cannot reserve output directory: " + dest.string());
    }
    if (::rename(stage.c_str(), dest.c_str()) != 0) {
        const int error = errno;
        ::rmdir(dest.c_str());
        throw std::system_error(error, std::generic_category(), "cannot publish reserved output directory: " + dest.string());
    }
}
#endif
}
void writeMetadata(std::ostream& o,const SplitResult& r,const std::string& input) {
    o.imbue(std::locale::classic()); o<<std::setprecision(std::numeric_limits<double>::max_digits10);
    const bool repaired = r.repair.changed();
    o<<"{\n\"schema_version\":"<<(repaired ? 2 : 1)<<",\"index_base\":0,\n\"input\":{\"file\":"; quote(o,input);
    o<<",\"vertex_count\":"<<r.input_vertices<<",\"face_count\":"<<r.input_faces<<"},\n\"plane\":{\"point\":";
    xyz(o,r.plane.point); o<<",\"normal\":"; xyz(o,r.plane.normal); o<<",\"normalized_normal\":"; xyz(o,r.normalized_normal);
    o<<",\"epsilon\":"<<r.epsilon<<",\"L\":"<<r.L<<"},\n\"vertices\":[\n";
    for (size_t i=0;i<r.vertices.size();++i) {
        const auto& v=r.vertices[i]; if (i) o<<",\n";
        o<<"{\"global_vertex_id\":"<<v.global_vertex_id<<",\"position\":"; xyz(o,v.position);
        if (v.original_vertex_index>=0) o<<",\"kind\":\"OriginalVertex\",\"original_vertex_index\":"<<v.original_vertex_index;
        else { o<<",\"kind\":\"EdgeIntersection\",\"original_edge\":"; ints(o,v.original_edge); o<<",\"t\":"<<v.t; }
        o<<'}';
    }
    o<<"\n],\n\"parts\":[";
    for (int s=0;s<2;++s) {
        const auto& p=r.parts[s]; if (s) o<<',';
        o<<"{\"side\":"; quote(o,p.side); o<<",\"empty\":"<<(p.mesh.F.rows()?"false":"true")<<",\"file\":";
        if (p.mesh.F.rows()) quote(o,p.side+".msh"); else o<<"null";
        o<<",\"local_to_global\":"; ints(o,p.local_to_global); o<<",\"source_face_index\":"; ints(o,p.source_face_index);
        if (repaired) {
            o<<",\"face_vertices\":[";
            for (int i=0; i<p.mesh.F.rows(); ++i) {
                if (i) o<<',';
                ints(o, Face{{p.mesh.F(i,0), p.mesh.F(i,1), p.mesh.F(i,2)}});
            }
            o<<']';
        }
        o<<'}';
    }
    o<<"],\n\"cut_boundary\":[";
    for (size_t i=0;i<r.cut_boundary.size();++i) {
        const auto& b=r.cut_boundary[i]; if (i) o<<',';
        o<<"{\"global_vertices\":"; ints(o,b.global_vertices); o<<",\"positive_edge\":"; ints(o,b.positive_edge); o<<",\"negative_edge\":"; ints(o,b.negative_edge); o<<'}';
    }
    o<<"],\n\"original_boundary\":[";
    for (size_t i=0;i<r.original_boundary.size();++i) {
        const auto& b=r.original_boundary[i]; if (i) o<<',';
        o<<"{\"side\":"; quote(o,r.parts[b.part].side); o<<",\"local_edge\":"; ints(o,b.local_edge); o<<",\"original_edge\":"; ints(o,b.original_edge); o<<'}';
    }
    o<<"],\n\"plane_contact\":[";
    for (size_t i=0;i<r.plane_contact.size();++i) {
        const auto& c=r.plane_contact[i]; if (i) o<<',';
        o<<"{\"kind\":"; quote(o,c.kind); o<<",\"original_vertices\":"; ints(o,c.original_vertices); o<<",\"output_references\":[";
        bool first=true;
        for (int s=0;s<2;++s) for (const auto& ref:c.local_references[s]) {
            if (!first) o<<','; first=false;
            o<<"{\"side\":"; quote(o,r.parts[s].side); o<<",\"local_vertices\":"; ints(o,ref); o<<'}';
        }
        o<<"]}";
    }
    o<<"],\n\"diagnostics\":{\"intersection_count\":"<<r.intersection_count<<",\"input\":";
    validation(o,r.input_validation,r.input_faces);
    for (const auto& p:r.parts) { o<<','; quote(o,p.side); o<<':'; validation(o,p.validation,int(p.mesh.F.rows())); }
    o<<",\"validation\":{\"half_space\":true,\"per_source_area\":"<<(repaired ? "false" : "true")
     <<",\"source_orientation\":"<<(repaired ? "false" : "true")
     <<",\"boundary_correspondence\":true,\"compact_indices\":true},\"area_relative_tolerance\":1e-10,\"degeneracy_factor\":64,\"self_intersection_checked\":false";
    const auto& repair = r.repair;
    const bool qem = repair.method == BoundaryRepairMethod::QemFlip;
    o<<",\"boundary_repair\":{\"enabled\":"<<(repair.enabled ? "true" : "false")
     <<",\"changed\":"<<(repaired ? "true" : "false")
     <<",\"shared_edge_collapses\":"<<repair.shared_collapses
     <<",\"reference_edge_length\":"<<repair.target_length
     <<",\"max_collapse_length\":"<<repair.max_collapse_length;
    if (qem) {
        o<<",\"method\":\"qem-flip\",\"boundary_tolerance\":"<<repair.boundary_tolerance
         <<",\"flip_tolerance\":"<<repair.flip_tolerance
         <<",\"max_boundary_deviation\":"<<repair.max_boundary_deviation
         <<",\"max_flip_deviation\":"<<repair.max_flip_deviation
         <<",\"decisions\":";
        repairDecisions(o,repair.decisions);
    }
    for (int s=0; s<2; ++s) {
        o<<','; quote(o,r.parts[s].side);
        o<<":{\"interior_edge_collapses\":"<<repair.interior_collapses[s]
         <<",\"min_angle_before_deg\":"<<repair.min_angle_before[s]
         <<",\"min_angle_after_deg\":"<<repair.min_angle_after[s];
        if (qem)
            o<<",\"edge_flips\":"<<repair.flips[s]
             <<",\"min_angle_after_collapses_deg\":"<<repair.min_angle_after_collapses[s];
        o<<'}';
    }
    o<<"}}\n}\n";
    if (!o) throw std::runtime_error("metadata write failed");
}
void saveResult(const SplitResult& r,const std::string& input,const std::string& directory) {
    namespace fs=std::filesystem;
    fs::path dest=fs::absolute(directory).lexically_normal();
    if (fs::exists(dest) || fs::is_symlink(fs::symlink_status(dest))) throw std::runtime_error("output directory already exists; choose a new directory: "+dest.string());
    fs::create_directories(dest.parent_path());
    std::string pattern=(dest.parent_path()/".mesh-plane-cut-XXXXXX").string();
    std::vector<char> buffer(pattern.begin(),pattern.end()); buffer.push_back('\0');
    char* tmp=mkdtemp(buffer.data()); if (!tmp) throw std::runtime_error("cannot create staging directory");
    fs::path stage(tmp);
    try {
        for (const auto& p:r.parts) if (p.mesh.F.rows()) {
            std::ofstream out(stage/(p.side+".msh")); out.exceptions(std::ios::badbit|std::ios::failbit);
            writeMSH22(out,p.mesh); out.close();
        }
        std::ofstream out(stage/"cut_metadata.json"); out.exceptions(std::ios::badbit|std::ios::failbit);
        writeMetadata(out,r,input); out.close();
        // Exclusive rename protects an existing directory even if it appears during writing.
#if defined(__APPLE__)
        if (renamex_np(stage.c_str(),dest.c_str(),RENAME_EXCL)!=0) throw std::runtime_error("cannot publish output directory (exists or rename failed)");
#elif defined(__linux__)
        publishLinux(stage, dest);
#else
#error "Transactional publication currently supports macOS and Linux"
#endif
    } catch (...) { std::error_code ignored; fs::remove_all(stage,ignored); throw; }
}
}
