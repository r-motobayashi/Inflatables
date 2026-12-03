#include "QemFlipRepair.hh"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace meshcut {
namespace {
using Pool = std::vector<VertexOrigin>;

double length(const Pool& vertices, const Edge& edge) {
    return (vertices[edge[0]].position - vertices[edge[1]].position).stableNorm();
}
}

namespace repair_detail {
double faceMinimumAngle(const Pool& vertices, const Face& face) {
    double result = 180.;
    for (int i = 0; i < 3; ++i) {
        const auto& center = vertices[face[i]].position;
        Eigen::Vector3d a = vertices[face[(i + 1) % 3]].position - center;
        Eigen::Vector3d b = vertices[face[(i + 2) % 3]].position - center;
        a /= a.stableNorm();
        b /= b.stableNorm();
        result = std::min(result, std::atan2(a.cross(b).stableNorm(), a.dot(b)) * (180. / std::acos(-1.)));
    }
    return result;
}

Eigen::Vector3d normal(const Pool& vertices, const Face& face) {
    Eigen::Vector3d a = vertices[face[1]].position - vertices[face[0]].position;
    Eigen::Vector3d b = vertices[face[2]].position - vertices[face[0]].position;
    Eigen::Vector3d n = (a / a.stableNorm()).cross(b / b.stableNorm());
    return n / n.stableNorm();
}
}

namespace {
using repair_detail::faceMinimumAngle;
using repair_detail::normal;

using FaceEdits = std::vector<std::pair<int, Face>>;
constexpr Face removed{{-1, -1, -1}};

struct Patch {
    const Pool& vertices;
    std::vector<Face> faces;
    std::vector<int> sources;
    std::vector<std::set<int>> incident;
    std::vector<double> radius;

    Patch(const Pool& pool, const Part& part)
        : vertices(pool), sources(part.source_face_index), incident(pool.size()), radius(pool.size()) {
        for (int i = 0; i < part.mesh.F.rows(); ++i) {
            Face face;
            for (int k = 0; k < 3; ++k) {
                face[k] = part.local_to_global[part.mesh.F(i, k)];
                incident[face[k]].insert(i);
            }
            faces.push_back(face);
        }
    }

    std::set<int> neighbors(int vertex) const {
        std::set<int> result;
        for (int fi : incident[vertex])
            for (int v : faces[fi]) if (v != vertex) result.insert(v);
        return result;
    }

    double minimumAngle() const {
        double result = 180.;
        for (const auto& face : faces)
            if (face != removed) result = std::min(result, faceMinimumAngle(vertices, face));
        return result == 180. ? 0. : result;
    }

    bool preservesNormal(const Face& oldFace, const Face& newFace) const {
        try {
            triangleArea(vertices[newFace[0]].position, vertices[newFace[1]].position,
                         vertices[newFace[2]].position);
        } catch (const std::runtime_error&) {
            return false;
        }
        // Reject inverted faces and large changes in the direction of the surface.
        return normal(vertices, oldFace).dot(normal(vertices, newFace)) > 0.5;
    }

    FaceEdits collapse(int keep, int drop, int expectedEdgeFaces, double maxLength,
                       RepairDecision* decision = nullptr, int side = 0) const {
        const auto reject = [&](const char* reason) {
            if (decision) decision->outcome = reason;
            return FaceEdits{};
        };
        if (length(vertices, edgeKey(keep, drop)) + radius[drop] > maxLength)
            return reject("collapse_radius");
        std::vector<int> edgeFaces;
        std::set_intersection(incident[keep].begin(), incident[keep].end(),
                              incident[drop].begin(), incident[drop].end(), std::back_inserter(edgeFaces));
        if (int(edgeFaces.size()) != expectedEdgeFaces) return reject("edge_incidence");

        // The only shared neighbors may be the opposite vertices of the edge faces.
        // For the boundary collapse this also rules out shortening a 3-edge loop.
        auto a = neighbors(keep), b = neighbors(drop);
        std::set<int> common;
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::inserter(common, common.end()));
        std::set<int> opposite;
        for (int i : edgeFaces)
            for (int v : faces[i]) if (v != keep && v != drop) opposite.insert(v);
        if (common != opposite) return reject("link_condition");
        if (expectedEdgeFaces == 2) {
            // In the simplicial link, the two opposite vertices cannot also
            // share an edge in both endpoint links (e.g. a tetrahedron).
            int x = *opposite.begin(), y = *opposite.rbegin();
            auto linkEdge = [&](int v) {
                for (int i : incident[v]) {
                    const Face& f = faces[i];
                    if (std::find(f.begin(), f.end(), x) != f.end() &&
                        std::find(f.begin(), f.end(), y) != f.end()) return true;
                }
                return false;
            };
            if (linkEdge(keep) && linkEdge(drop)) return reject("link_condition");
        }

        double before = 180., after = 180.;
        FaceEdits edits;
        // Compare only the faces this contraction removes or changes.
        for (int i : incident[drop]) {
            before = std::min(before, faceMinimumAngle(vertices, faces[i]));
            if (std::binary_search(edgeFaces.begin(), edgeFaces.end(), i)) {
                edits.emplace_back(i, removed);
                continue;
            }
            Face face = faces[i];
            std::replace(face.begin(), face.end(), drop, keep);
            if (!preservesNormal(faces[i], face)) return reject("degenerate_or_normal_change");
            after = std::min(after, faceMinimumAngle(vertices, face));
            edits.emplace_back(i, face);
        }
        if (decision) {
            decision->min_angle_before[side] = before;
            decision->min_angle_after[side] = after;
        }
        if (incident[keep].size() + incident[drop].size() <= 2 * edgeFaces.size())
            return reject("empty_patch");
        if (after <= before * (1. + 1e-8)) return reject("minimum_angle");
        return edits;
    }

    void apply(const FaceEdits& edits) {
        for (const auto& [index, face] : edits) {
            for (int v : faces[index]) incident[v].erase(index);
            if (face != removed) for (int v : face) incident[v].insert(index);
            faces[index] = face;
            sources[index] = -1; // No exact single source triangle after repair.
        }
    }

    void applyCollapse(int keep, int drop, const FaceEdits& edits) {
        radius[keep] = std::max(radius[keep], length(vertices, edgeKey(keep, drop)) + radius[drop]);
        apply(edits);
    }

    Part reindexed(const std::string& side) const {
        std::vector<Face> keptFaces;
        std::vector<int> keptSources;
        for (size_t i = 0; i < faces.size(); ++i) {
            if (faces[i] == removed) continue;
            keptFaces.push_back(faces[i]);
            keptSources.push_back(sources[i]);
        }
        return reindex(side, vertices, keptFaces, keptSources);
    }
};

std::vector<Edge> sortedShortEdges(const Pool& vertices, const std::set<Edge>& edges, double limit) {
    std::vector<std::pair<double, Edge>> lengths;
    for (const auto& edge : edges) {
        double l = length(vertices, edge);
        if (l < limit) lengths.emplace_back(l, edge);
    }
    std::sort(lengths.begin(), lengths.end());
    std::vector<Edge> result;
    for (const auto& entry : lengths) result.push_back(entry.second);
    return result;
}

Edge globalEdge(const Part& part, const Edge& local) {
    return edgeKey(part.local_to_global[local[0]], part.local_to_global[local[1]]);
}

std::map<Edge, Edge> boundaryByGlobalEdge(const Part& part) {
    std::map<Edge, Edge> result;
    for (const auto& [key, local] : part.validation.boundary)
        result.emplace(globalEdge(part, local), local);
    return result;
}

double pathDeviation(const Pool& vertices, const std::vector<int>& path, int a, int b) {
    const Eigen::Vector3d chord = vertices[b].position - vertices[a].position;
    const double span = chord.stableNorm();
    if (!(span > 0)) return std::numeric_limits<double>::infinity();
    const Eigen::Vector3d axis = chord / span;
    double maximum = 0;
    // Distance to a segment is convex: testing all original polyline
    // vertices bounds the full path. Projection onto the chord covers it
    // continuously from one common endpoint to the other.
    for (int vertex : path) {
        const Eigen::Vector3d offset = vertices[vertex].position - vertices[a].position;
        const double t = std::clamp(axis.dot(offset), 0., span);
        maximum = std::max(maximum, (offset - t * axis).stableNorm());
    }
    return maximum;
}

bool crossesSeam(const std::vector<Eigen::Vector2d>& points, const std::set<Edge>& seam,
                 int keep, int drop, int next) {
    const auto cross = [](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
        return a.x() * b.y() - a.y() * b.x();
    };
    const auto& a = points[keep];
    const auto& b = points[next];
    const Eigen::Vector2d ab = b - a;
    if (ab.isZero(0)) return true;
    for (const Edge& edge : seam) {
        if (edge[0] == drop || edge[1] == drop) continue;
        const auto& c = points[edge[0]];
        const auto& d = points[edge[1]];
        const Eigen::Vector2d cd = d - c;
        const int common = edge[0] == keep || edge[1] == keep ? keep :
                           edge[0] == next || edge[1] == next ? next : -1;
        if (common >= 0) {
            const Eigen::Vector2d u = points[common == keep ? next : keep] - points[common];
            const Eigen::Vector2d v = points[edge[0] == common ? edge[1] : edge[0]] - points[common];
            if (cross(u, v) == 0 && u.dot(v) > 0) return true;
            continue;
        }
        if ((a.cwiseMax(b).array() < c.cwiseMin(d).array()).any() ||
            (c.cwiseMax(d).array() < a.cwiseMin(b).array()).any()) continue;
        const double x = cross(ab, c - a), y = cross(ab, d - a);
        const double z = cross(cd, a - c), w = cross(cd, b - c);
        const auto straddles = [](double x, double y) {
            return (x <= 0 && y >= 0) || (y <= 0 && x >= 0);
        };
        if (straddles(x, y) && straddles(z, w)) return true;
    }
    return false;
}

struct CollapseChoice {
    int keep, drop;
    double cost = 0;
    std::array<std::optional<double>, 2> sideCosts{};
};

void sortByQem(std::vector<CollapseChoice>& choices,
               const std::array<repair_detail::Quadrics, 2>& quadrics,
               const Pool& vertices, const Eigen::Vector3d& origin, double scale, int onlySide = -1) {
    for (auto& choice : choices) {
        Eigen::Vector4d p;
        p << (vertices[choice.keep].position - origin) / scale, 1.;
        for (int side = 0; side < 2; ++side) {
            if (onlySide >= 0 && side != onlySide) continue;
            const double cost = p.dot((quadrics[side][choice.keep] + quadrics[side][choice.drop]) * p);
            if (!std::isfinite(cost)) {
                choice.cost = std::numeric_limits<double>::infinity();
                break;
            }
            choice.sideCosts[side] = std::max(0., cost);
            choice.cost += *choice.sideCosts[side];
        }
    }
    std::sort(choices.begin(), choices.end(), [](const auto& a, const auto& b) {
        return std::tie(a.cost, a.keep, a.drop) < std::tie(b.cost, b.keep, b.drop);
    });
}
} // namespace

void repairCutBoundary(SplitResult& result, const std::set<Edge>& originalEdges, const CutOptions& options) {
    BoundaryRepair& report = result.repair;
    report.enabled = true;
    report.method = options.repair_method;
    const bool qem = report.method == BoundaryRepairMethod::QemFlip;
    if (result.cut_boundary.empty() && !qem) return;

    // Scale the repair by the original mesh, before clipping introduces short edges.
    std::vector<double> lengths;
    lengths.reserve(originalEdges.size());
    for (const auto& edge : originalEdges) lengths.push_back(length(result.vertices, edge));
    auto mid = lengths.begin() + lengths.size() / 2;
    std::nth_element(lengths.begin(), mid, lengths.end());
    report.target_length = *mid;
    report.max_collapse_length = .25 * report.target_length;
    if (qem) {
        report.boundary_tolerance = options.repair_boundary_tolerance.value_or(.01 * report.target_length);
        report.flip_tolerance = options.repair_flip_tolerance.value_or(.01 * report.target_length);
    }
    if (result.cut_boundary.empty()) return;

    std::array<Patch, 2> patches{{{result.vertices, result.parts[0]}, {result.vertices, result.parts[1]}}};
    std::array<std::set<int>, 2> protectedVertices;
    for (const auto& record : result.original_boundary)
        for (int i : globalEdge(result.parts[record.part], record.local_edge))
            protectedVertices[record.part].insert(i);
    std::set<Edge> contactEdges;
    for (const auto& contact : result.plane_contact) {
        for (int s = 0; s < 2; ++s)
            for (const auto& ref : contact.local_references[s])
                for (int local : ref)
                    protectedVertices[s].insert(result.parts[s].local_to_global[local]);
        if (contact.kind == "edge")
            contactEdges.insert(edgeKey(contact.original_vertices[0], contact.original_vertices[1]));
    }
    for (int s = 0; s < 2; ++s)
        report.min_angle_before[s] = patches[s].minimumAngle();

    std::set<Edge> seam;
    std::vector<std::set<int>> seamNeighbors(result.vertices.size());
    auto addSeam = [&](const Edge& e) {
        seam.insert(e);
        seamNeighbors[e[0]].insert(e[1]);
        seamNeighbors[e[1]].insert(e[0]);
    };
    auto removeSeam = [&](const Edge& e) {
        seam.erase(e);
        seamNeighbors[e[0]].erase(e[1]);
        seamNeighbors[e[1]].erase(e[0]);
    };
    for (const auto& edge : result.cut_boundary) addSeam(edge.global_vertices);

    std::array<repair_detail::Quadrics, 2> quadrics;
    const Eigen::Vector3d origin = result.vertices[seam.begin()->front()].position;
    std::map<Edge, std::vector<int>> seamPaths;
    std::vector<Eigen::Vector2d> projected;
    if (qem) {
        for (int s = 0; s < 2; ++s)
            quadrics[s] = repair_detail::vertexQuadrics(result.parts[s], result.vertices.size(), origin, result.L);
        const Eigen::Vector3d x = result.normalized_normal.unitOrthogonal();
        const Eigen::Vector3d y = result.normalized_normal.cross(x);
        projected.resize(result.vertices.size());
        for (const auto& edge : seam) {
            seamPaths.emplace(edge, std::vector<int>{edge[0], edge[1]});
            for (int vertex : edge) {
                const Eigen::Vector3d offset = (result.vertices[vertex].position - origin) / result.L;
                projected[vertex] = {x.dot(offset), y.dot(offset)};
            }
        }
    }

    // Both patches must accept exactly the same contraction, at the same
    // retained position. Branches and endpoints of an open seam are protected.
    const auto collapseSeam = [&](const CollapseChoice& choice) {
        const int keep = choice.keep, drop = choice.drop;
        const Edge edge = edgeKey(keep, drop);
        RepairDecision decision{"shared_collapse", "both", "", edge, keep};
        decision.qem_cost = choice.sideCosts;
        const auto reject = [&](const std::string& reason) {
            if (qem) {
                decision.outcome = reason;
                report.decisions.push_back(decision);
            }
            return false;
        };
        if (protectedVertices[0].count(drop) || protectedVertices[1].count(drop) ||
            seamNeighbors[drop].size() != 2 || seamNeighbors[keep].size() != 2)
            return reject("protected_vertex_or_seam_endpoint");
        int next = *seamNeighbors[drop].begin();
        if (next == keep) next = *seamNeighbors[drop].rbegin();
        if (seamNeighbors[keep].count(next)) return reject("duplicate_boundary_edge");
        std::vector<int> path;
        if (qem) {
            if (!std::isfinite(choice.cost)) return reject("nonfinite_qem");
            path = seamPaths.at(edge);
            const auto& tail = seamPaths.at(edgeKey(drop, next));
            path.insert(path.end(), tail.begin(), tail.end());
            std::sort(path.begin(), path.end());
            path.erase(std::unique(path.begin(), path.end()), path.end());
            const double deviation = pathDeviation(result.vertices, path, keep, next);
            if (std::isfinite(deviation)) decision.deviation = deviation;
            if (!(deviation <= report.boundary_tolerance)) return reject("boundary_tolerance");
            if (crossesSeam(projected, seam, keep, drop, next)) return reject("boundary_intersection");
        }
        std::array<FaceEdits, 2> edits;
        for (int s = 0; s < 2; ++s) {
            edits[s] = patches[s].collapse(keep, drop, 1, report.max_collapse_length, qem ? &decision : nullptr, s);
            if (edits[s].empty()) return reject(qem ? result.parts[s].side + "_" + decision.outcome : "");
        }
        for (int s = 0; s < 2; ++s) {
            patches[s].applyCollapse(keep, drop, edits[s]);
            if (qem) quadrics[s][keep] += quadrics[s][drop];
        }
        removeSeam(edge);
        removeSeam(edgeKey(drop, next));
        addSeam(edgeKey(keep, next));
        if (qem) {
            seamPaths.erase(edge);
            seamPaths.erase(edgeKey(drop, next));
            seamPaths.emplace(edgeKey(keep, next), std::move(path));
            report.max_boundary_deviation = std::max(report.max_boundary_deviation, *decision.deviation);
            decision.outcome = "accepted";
            report.decisions.push_back(decision);
        }
        ++report.shared_collapses;
        return true;
    };
    for (int pass = 0; qem || pass < 8; ++pass) {
        int previous = report.shared_collapses;
        const auto shortEdges = sortedShortEdges(result.vertices, seam, report.max_collapse_length);
        if (qem) {
            std::vector<CollapseChoice> choices;
            for (const auto& edge : shortEdges) {
                choices.push_back({edge[0], edge[1]});
                choices.push_back({edge[1], edge[0]});
            }
            sortByQem(choices, quadrics, result.vertices, origin, result.L);
            for (const auto& choice : choices)
                if (collapseSeam(choice)) break; // Refresh costs after every contraction.
        } else {
            for (const auto& edge : shortEdges)
                if (seam.count(edge) && !collapseSeam({edge[0], edge[1]}))
                    collapseSeam({edge[1], edge[0]});
        }
        if (previous == report.shared_collapses) break;
    }

    // Absorb very short spokes into a seam vertex without moving the seam.
    std::set<int> seamVertices;
    for (const auto& e : seam) seamVertices.insert(e.begin(), e.end());
    for (int s = 0; s < 2; ++s) {
        auto& patch = patches[s];
        for (int pass = 0; qem || pass < 8; ++pass) {
            int previous = report.interior_collapses[s];
            std::set<Edge> spokes;
            for (int v : seamVertices)
                for (int w : patch.neighbors(v))
                    if (!seamVertices.count(w) && !protectedVertices[s].count(w))
                        spokes.insert(edgeKey(v, w));
            std::vector<CollapseChoice> choices;
            for (const auto& edge : sortedShortEdges(result.vertices, spokes, report.max_collapse_length)) {
                int keep = seamVertices.count(edge[0]) ? edge[0] : edge[1];
                int drop = edge[0] == keep ? edge[1] : edge[0];
                choices.push_back({keep, drop});
            }
            if (qem) sortByQem(choices, quadrics, result.vertices, origin, result.L, s);
            for (const auto& choice : choices) {
                const int keep = choice.keep, drop = choice.drop;
                RepairDecision decision{"interior_collapse", result.parts[s].side, "", edgeKey(keep, drop), keep};
                decision.qem_cost = choice.sideCosts;
                FaceEdits edits;
                if (!std::isfinite(choice.cost)) decision.outcome = "nonfinite_qem";
                else edits = patch.collapse(keep, drop, 2, report.max_collapse_length, qem ? &decision : nullptr, s);
                if (qem) {
                    if (!edits.empty()) decision.outcome = "accepted";
                    report.decisions.push_back(decision);
                }
                if (edits.empty()) continue;
                patch.applyCollapse(keep, drop, edits);
                ++report.interior_collapses[s];
                if (qem) {
                    quadrics[s][keep] += quadrics[s][drop];
                    break;
                }
            }
            if (previous == report.interior_collapses[s]) break;
        }
        report.min_angle_after[s] = report.min_angle_after_collapses[s] = patch.minimumAngle();
    }
    if (!qem && !report.changed()) return;

    std::array<Part, 2> repaired{{patches[0].reindexed("positive"), patches[1].reindexed("negative")}};
    if (qem) {
        for (int s = 0; s < 2; ++s) {
            repair_detail::flipNearBoundary(repaired[s], s, result.vertices, seamVertices, contactEdges, report);
            if (!report.flips[s]) continue;
            report.min_angle_after[s] = Patch(result.vertices, repaired[s]).minimumAngle();
        }
    }
    if (!report.changed()) return;
    std::array<std::map<Edge, Edge>, 2> boundaries{{boundaryByGlobalEdge(repaired[0]),
                                                   boundaryByGlobalEdge(repaired[1])}};
    std::array<std::set<Edge>, 2> expected{{seam, seam}};
    for (auto& record : result.original_boundary) {
        int s = record.part;
        Edge global = globalEdge(result.parts[s], record.local_edge);
        expected[s].insert(global);
        record.local_edge = boundaries[s].at(global);
    }
    for (int s = 0; s < 2; ++s) {
        if (boundaries[s].size() != expected[s].size() ||
            !std::equal(expected[s].begin(), expected[s].end(), boundaries[s].begin(),
                        [](const Edge& e, const auto& entry) { return e == entry.first; }) ||
            repaired[s].validation.components != result.parts[s].validation.components)
            throw std::runtime_error("boundary repair changed the expected boundary or component count");
    }
    result.cut_boundary.clear();
    for (const auto& e : seam) {
        Edge a = boundaries[0].at(e), b = boundaries[1].at(e);
        const auto& p = repaired[0].local_to_global;
        const auto& n = repaired[1].local_to_global;
        if (p[a[0]] != n[b[1]] || p[a[1]] != n[b[0]])
            throw std::runtime_error("repaired cut boundary orientation mismatch");
        result.cut_boundary.push_back({e, a, b});
    }
    for (auto& contact : result.plane_contact)
        for (int s = 0; s < 2; ++s)
            for (auto& ref : contact.local_references[s])
                for (int& local : ref)
                    local = repaired[s].global_to_local.at(result.parts[s].local_to_global[local]);
    result.parts = std::move(repaired);
}
} // namespace meshcut
