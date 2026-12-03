#pragma once

#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <set>

namespace meshcut::repair_detail {

double faceMinimumAngle(const std::vector<VertexOrigin>& vertices, const Face& face);
Eigen::Vector3d normal(const std::vector<VertexOrigin>& vertices, const Face& face);

using Quadrics = std::vector<Eigen::Matrix4d>;
Quadrics vertexQuadrics(const Part& part, size_t vertexCount, const Eigen::Vector3d& origin, double scale);

void flipNearBoundary(Part& part, int side, const std::vector<VertexOrigin>& vertices,
                      const std::set<int>& seamVertices, const std::set<Edge>& protectedEdges,
                      BoundaryRepair& report);

}
