#include "QemFlipRepair.hh"

#include <Eigen/Geometry>
#include <igl/flip_edge.h>
#include <igl/per_vertex_point_to_plane_quadrics.h>
#include <igl/unique_edge_map.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace meshcut::repair_detail {

Quadrics vertexQuadrics(const Part& part, size_t vertexCount, const Eigen::Vector3d& origin, double scale) {
    Eigen::MatrixXd positions = (part.mesh.V.rowwise() - origin.transpose()) / scale;
    Eigen::MatrixXi regular(part.mesh.F.rows(), 3);
    int regularCount = 0;
    Quadrics result(vertexCount, Eigen::Matrix4d::Zero());
    for (int i = 0; i < part.mesh.F.rows(); ++i) {
        Eigen::Vector3d a = positions.row(part.mesh.F(i, 0));
        Eigen::Vector3d ab = positions.row(part.mesh.F(i, 1)).transpose() - a;
        Eigen::Vector3d ac = positions.row(part.mesh.F(i, 2)).transpose() - a;
        const Eigen::RowVector3d tangent = ab.transpose().normalized(), edge = ac.transpose();
        const Eigen::RowVector3d other = (edge - tangent.dot(edge) * tangent).normalized();
        const double dot = ab.dot(ac);
        const double gram = ab.squaredNorm() * ac.squaredNorm() - std::pow(dot, 2);
        if (gram > 0 && std::abs(tangent.dot(other)) < 1e-10) {
            regular.row(regularCount++) = part.mesh.F.row(i);
            continue;
        }
        // libigl's Gram determinant and orthogonality test can lose precision
        // on slivers. Use the equivalent area-weighted plane quadric there.
        const Eigen::Vector3d cross = ab.cross(ac);
        const double area = cross.stableNorm();
        if (!(area > 0) || !std::isfinite(area))
            throw std::runtime_error("cannot initialize QEM for a numerically degenerate cut face");
        Eigen::Vector4d plane;
        plane.head<3>() = cross / area;
        plane[3] = -plane.head<3>().dot(a);
        for (int k = 0; k < 3; ++k)
            result[part.local_to_global[part.mesh.F(i, k)]] += area * plane * plane.transpose();
    }
    regular.conservativeResize(regularCount, 3);
    // Finite faces use no adjacency arrays in this libigl routine. The cut
    // outline has its own error bound, so we use face quadrics without ghost faces.
    Eigen::VectorXi edgeMap;
    Eigen::MatrixXi edgeFaces, edgeCorners;
    std::vector<std::tuple<Eigen::MatrixXd, Eigen::RowVectorXd, double>> quadrics;
    igl::per_vertex_point_to_plane_quadrics(positions, regular, edgeMap, edgeFaces, edgeCorners, quadrics);
    for (size_t i = 0; i < quadrics.size(); ++i) {
        const auto& [matrix, linear, constant] = quadrics[i];
        auto& quadric = result[part.local_to_global[i]];
        quadric.topLeftCorner<3, 3>() += matrix;
        quadric.topRightCorner<3, 1>() += linear.transpose();
        quadric.bottomLeftCorner<1, 3>() += linear;
        quadric(3, 3) += constant;
    }
    return result;
}

namespace {
// With crossing diagonals in a common projection, both triangulations are
// graphs over the same quadrilateral. Their difference is affine on each
// cell of the overlay and is zero at the four original vertices.
std::optional<double> flipDeviation(const std::vector<VertexOrigin>& vertices,
                                    int a, int b, int c, int d, const Eigen::Vector3d& axis) {
    const auto& origin = vertices[a].position;
    Eigen::Vector3d u = vertices[b].position - origin, w = vertices[c].position - origin;
    Eigen::Vector3d v = vertices[d].position - vertices[c].position;
    const double scale = std::max({u.stableNorm(), w.stableNorm(), v.stableNorm()});
    u /= scale; v /= scale; w /= scale;
    const double area = axis.dot(u.cross(v));
    if (area == 0) return {};
    const double t = axis.dot(w.cross(v)) / area;
    const double s = axis.dot(w.cross(u)) / area;
    if (!(t > 0 && t < 1 && s > 0 && s < 1)) return {};
    return std::abs(axis.dot(t * u - w - s * v)) * scale;
}
}

void flipNearBoundary(Part& part, int side, const std::vector<VertexOrigin>& vertices,
                      const std::set<int>& seamVertices, const std::set<Edge>& protectedEdges,
                      BoundaryRepair& report) {
    auto& faces = part.mesh.F;
    Eigen::MatrixXi directed, unique;
    Eigen::VectorXi map;
    std::vector<std::vector<int>> incidence;
    igl::unique_edge_map(faces, directed, unique, map, incidence);
    const int faceCount = int(faces.rows());
    std::set<Edge> edges;
    for (int i = 0; i < unique.rows(); ++i)
        edges.insert(edgeKey(unique(i, 0), unique(i, 1)));
    std::vector<double> deviation(faceCount);
    for (int pass = 0; pass < 8; ++pass) {
        const int previous = report.flips[side];
        for (int i = 0; i < unique.rows(); ++i) {
            if (incidence[i].size() != 2) continue;
            const int first = incidence[i][0], second = incidence[i][1];
            const int f = first % faceCount, g = second % faceCount;
            const int c = faces(f, first / faceCount), d = faces(g, second / faceCount);
            const int a = directed(first, 0), b = directed(first, 1);
            const auto& id = part.local_to_global;
            const Edge oldEdge = edgeKey(id[a], id[b]);
            const std::array<int, 4> corners{{id[a], id[b], id[c], id[d]}};
            if (protectedEdges.count(oldEdge) ||
                std::none_of(corners.begin(), corners.end(), [&](int v) { return seamVertices.count(v); }))
                continue;
            RepairDecision decision{"flip", part.side, "", oldEdge, {}};
            const auto record = [&](const char* outcome) {
                decision.outcome = outcome;
                report.decisions.push_back(decision);
            };
            if (c == d || edges.count(edgeKey(c, d))) {
                record("duplicate_diagonal");
                continue;
            }
            const Face oldFirst{{id[a], id[b], id[c]}}, oldSecond{{id[b], id[a], id[d]}};
            const Face newFirst{{id[a], id[d], id[c]}}, newSecond{{id[b], id[c], id[d]}};
            const auto pos = [&](int vertex) -> const Eigen::Vector3d& { return vertices[vertex].position; };
            const Eigen::Vector3d n1 = normal(vertices, oldFirst), n2 = normal(vertices, oldSecond);
            const Eigen::Vector3d sum = n1 + n2;
            if (n1.dot(n2) <= 0.5) {
                record("sharp_fold");
                continue;
            }
            try {
                for (const auto& face : {newFirst, newSecond})
                    triangleArea(pos(face[0]), pos(face[1]), pos(face[2]));
            } catch (const std::runtime_error&) {
                record("degenerate_flip");
                continue;
            }
            const Eigen::Vector3d m1 = normal(vertices, newFirst), m2 = normal(vertices, newSecond);
            if (std::min({n1.dot(m1), n1.dot(m2), n2.dot(m1), n2.dot(m2)}) <= 0.5) {
                record("normal_change");
                continue;
            }
            const double before = std::min(faceMinimumAngle(vertices, oldFirst), faceMinimumAngle(vertices, oldSecond));
            const double after = std::min(faceMinimumAngle(vertices, newFirst), faceMinimumAngle(vertices, newSecond));
            decision.min_angle_before[side] = before;
            decision.min_angle_after[side] = after;
            if (after <= before * (1. + 1e-8)) {
                record("minimum_angle");
                continue;
            }
            const auto distance = flipDeviation(vertices, id[a], id[b], id[c], id[d], sum.normalized());
            if (!distance) {
                record("nonconvex_projection");
                continue;
            }
            // Carry the bound through any later flip that touches these faces.
            decision.deviation = std::max(deviation[f], deviation[g]) + *distance;
            if (*decision.deviation > report.flip_tolerance) {
                record("surface_tolerance");
                continue;
            }
            igl::flip_edge(faces, directed, unique, map, incidence, i);
            edges.erase(edgeKey(a, b));
            edges.insert(edgeKey(c, d));
            part.source_face_index[f] = part.source_face_index[g] = -1;
            deviation[f] = deviation[g] = *decision.deviation;
            report.max_flip_deviation = std::max(report.max_flip_deviation, *decision.deviation);
            ++report.flips[side];
            record("accepted");
        }
        if (previous == report.flips[side]) break;
    }
    if (report.flips[side]) part.validation = validateMesh(part.mesh, true);
}

}
