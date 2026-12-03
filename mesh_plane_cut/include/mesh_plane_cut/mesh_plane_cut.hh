#pragma once
#include <Eigen/Core>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include <iosfwd>

namespace meshcut {
using Edge = std::array<int, 2>;
using Face = std::array<int, 3>;
struct TriangleMesh { Eigen::MatrixXd V{0, 3}; Eigen::MatrixXi F{0, 3}; };
struct Plane { Eigen::Vector3d point, normal; };
enum class BoundaryRepairMethod { ShortEdge, QemFlip };
struct CutOptions {
    std::optional<double> epsilon;
    bool repair_boundary = true;
    BoundaryRepairMethod repair_method = BoundaryRepairMethod::ShortEdge;
    std::optional<double> repair_boundary_tolerance, repair_flip_tolerance;
};
struct VertexOrigin {
    int global_vertex_id, original_vertex_index = -1;
    Edge original_edge{{-1, -1}};
    double t = 0;
    Eigen::Vector3d position;
};
struct Validation {
    int components = 0;
    double area = 0;
    std::map<Edge, Edge> boundary; // unordered key -> directed edge
};
struct Part {
    std::string side;
    TriangleMesh mesh;
    std::vector<int> local_to_global, source_face_index;
    std::map<int, int> global_to_local;
    Validation validation;
};
struct CutBoundary { Edge global_vertices, positive_edge, negative_edge; };
struct OriginalBoundary { int part; Edge local_edge, original_edge; };
struct Contact {
    std::string kind;
    std::vector<int> original_vertices;
    // Each part may contain several references in a future fan-splitting implementation.
    std::array<std::vector<std::vector<int>>, 2> local_references;
};
struct RepairDecision {
    std::string operation, side, outcome;
    Edge edge;
    std::optional<int> kept_vertex;
    std::array<std::optional<double>, 2> qem_cost{}, min_angle_before{}, min_angle_after{};
    std::optional<double> deviation{};
};
struct BoundaryRepair {
    bool enabled = false;
    BoundaryRepairMethod method = BoundaryRepairMethod::ShortEdge;
    int shared_collapses = 0;
    std::array<int, 2> interior_collapses{}, flips{};
    std::array<double, 2> min_angle_before{}, min_angle_after_collapses{}, min_angle_after{};
    double target_length = 0, max_collapse_length = 0;
    double boundary_tolerance = 0, flip_tolerance = 0;
    double max_boundary_deviation = 0, max_flip_deviation = 0;
    std::vector<RepairDecision> decisions;
    bool changed() const {
        return shared_collapses || interior_collapses[0] || interior_collapses[1] || flips[0] || flips[1];
    }
};
struct SplitResult {
    Plane plane;
    Eigen::Vector3d normalized_normal;
    double epsilon = 0, L = 0;
    int input_vertices = 0, input_faces = 0, intersection_count = 0;
    Validation input_validation;
    std::vector<VertexOrigin> vertices;
    std::array<Part, 2> parts;
    std::vector<CutBoundary> cut_boundary;
    std::vector<OriginalBoundary> original_boundary;
    std::vector<Contact> plane_contact;
    BoundaryRepair repair;
};
Edge edgeKey(int a, int b);
double triangleArea(const Eigen::Vector3d&, const Eigen::Vector3d&, const Eigen::Vector3d&);
Validation validateMesh(const TriangleMesh&, bool allowEmpty = false);
TriangleMesh readMSH22(std::istream&);
TriangleMesh readMSH22(const std::string&);
void writeMSH22(std::ostream&, const TriangleMesh&);
Part reindex(const std::string&, const std::vector<VertexOrigin>&,
             const std::vector<Face>&, const std::vector<int>&);
SplitResult splitByPlane(const TriangleMesh&, const Plane&, const CutOptions& = {});
void writeMetadata(std::ostream&, const SplitResult&, const std::string& inputPath);
// Transaction: a previously absent output directory is published only after all files close.
void saveResult(const SplitResult&, const std::string& inputPath, const std::string& outputDirectory);
}
