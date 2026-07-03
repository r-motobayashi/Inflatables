#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/iostream.h>

#include <evaluate_stripe_field.hh>
#include <extract_contours.hh>
#include <MeshFEM/FEMMesh.hh>
#include <MeshFEM/Triangulate.h>

#include "../InflatableSheet.hh"

#include <tuple>

namespace py = pybind11;

using Mesh = InflatableSheet::Mesh; // Piecewise linear triangle mesh embedded in R^3

static Eigen::MatrixX3d matrixX3dFromArray(py::array_t<double, py::array::c_style | py::array::forcecast> a) {
    auto buf = a.request();
    if ((buf.ndim != 2) || (buf.shape[1] != 3))
        throw std::runtime_error("Expected an N x 3 floating-point array");
    Eigen::MatrixX3d result(buf.shape[0], 3);
    const double *data = static_cast<const double *>(buf.ptr);
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
        for (Eigen::Index j = 0; j < 3; ++j)
            result(i, j) = data[i * 3 + j];
    }
    return result;
}

static Eigen::MatrixX3i matrixX3iFromArray(py::array_t<int, py::array::c_style | py::array::forcecast> a) {
    auto buf = a.request();
    if ((buf.ndim != 2) || (buf.shape[1] != 3))
        throw std::runtime_error("Expected an N x 3 integer array");
    Eigen::MatrixX3i result(buf.shape[0], 3);
    const int *data = static_cast<const int *>(buf.ptr);
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
        for (Eigen::Index j = 0; j < 3; ++j)
            result(i, j) = data[i * 3 + j];
    }
    return result;
}

static std::vector<double> vectorDoubleFromArray(py::array_t<double, py::array::c_style | py::array::forcecast> a) {
    auto buf = a.request();
    if (buf.ndim != 1)
        throw std::runtime_error("Expected a 1D floating-point array");
    const double *data = static_cast<const double *>(buf.ptr);
    return std::vector<double>(data, data + buf.shape[0]);
}

static std::vector<Eigen::Vector2d> points2dFromArray(py::array_t<double, py::array::c_style | py::array::forcecast> a) {
    auto buf = a.request();
    if ((buf.ndim != 2) || (buf.shape[1] != 2))
        throw std::runtime_error("Expected an N x 2 floating-point array");

    const double *data = static_cast<const double *>(buf.ptr);
    std::vector<Eigen::Vector2d> result;
    result.reserve(buf.shape[0]);
    for (py::ssize_t i = 0; i < buf.shape[0]; ++i)
        result.emplace_back(data[2 * i], data[2 * i + 1]);

    return result;
}

static std::vector<std::pair<size_t, size_t>> edgesFromArray(py::array_t<int, py::array::c_style | py::array::forcecast> a, size_t numPts) {
    auto buf = a.request();
    if ((buf.ndim != 2) || (buf.shape[1] != 2))
        throw std::runtime_error("Expected an N x 2 integer array");

    const int *data = static_cast<const int *>(buf.ptr);
    std::vector<std::pair<size_t, size_t>> result;
    result.reserve(buf.shape[0]);
    for (py::ssize_t i = 0; i < buf.shape[0]; ++i) {
        const int a = data[2 * i];
        const int b = data[2 * i + 1];
        if ((a < 0) || (b < 0) || (static_cast<size_t>(a) >= numPts) || (static_cast<size_t>(b) >= numPts))
            throw std::runtime_error("Edge endpoint index out of bounds");
        result.emplace_back(static_cast<size_t>(a), static_cast<size_t>(b));
    }

    return result;
}

static std::vector<Point2D> holePointsFromObject(py::object pyHolePoints) {
    std::vector<Point2D> result;
    if (pyHolePoints.is_none()) return result;

    auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(pyHolePoints);
    if (!arr) throw std::runtime_error("holePoints must be an N x 2 floating-point array");

    auto buf = arr.request();
    if ((buf.ndim == 1) && (buf.shape[0] == 0)) return result;
    if ((buf.ndim != 2) || (buf.shape[1] != 2))
        throw std::runtime_error("Expected an N x 2 hole point array");

    const double *data = static_cast<const double *>(buf.ptr);
    result.reserve(buf.shape[0]);
    for (py::ssize_t i = 0; i < buf.shape[0]; ++i)
        result.emplace_back(data[2 * i], data[2 * i + 1]);

    return result;
}

PYBIND11_MODULE(wall_generation, m) {
    m.doc() = "Air channel wall generation";

    py::module::import("MeshFEM");
    py::module::import("mesh");

    ////////////////////////////////////////////////////////////////////////////////
    // Free-standing functions
    ////////////////////////////////////////////////////////////////////////////////
    m.def("evaluate_stripe_field",
            [](py::array_t<double, py::array::c_style | py::array::forcecast> pyVertices,
               py::array_t<int, py::array::c_style | py::array::forcecast> pyTriangles,
               py::array_t<double, py::array::c_style | py::array::forcecast> pyStretchAngles,
               py::array_t<double, py::array::c_style | py::array::forcecast> pyWallWidths,
               const double frequency,
               const size_t nsubdiv, bool glue) {
                Eigen::MatrixX3d vertices = matrixX3dFromArray(pyVertices);
                Eigen::MatrixX3i triangles = matrixX3iFromArray(pyTriangles);
                std::vector<double> stretchAngles = vectorDoubleFromArray(pyStretchAngles);
                std::vector<double> wallWidths = vectorDoubleFromArray(pyWallWidths);

                std::tuple<Eigen::MatrixX3d,
                           Eigen::MatrixX3i,
                           Eigen::VectorXd> result;
                std::vector<double> stripeField;
                evaluate_stripe_field(vertices, triangles, stretchAngles, wallWidths, frequency,
                                      std::get<0>(result), std::get<1>(result), stripeField,
                                      nsubdiv, glue);
                std::get<2>(result) = Eigen::Map<Eigen::VectorXd>(stripeField.data(), stripeField.size());
                return result;
            },
            py::arg("vertices"), py::arg("triangles"),
            py::arg("stretchAngles"), py::arg("wallWidths"), py::arg("frequency") = 130.0 /* default frequency from Keenan's code */,
            py::arg("nsubdiv") = 3, py::arg("glue") = true);

    m.def("extract_contours", [](py::array_t<double, py::array::c_style | py::array::forcecast> pyVertices,
                                 py::array_t<int, py::array::c_style | py::array::forcecast> pyTriangles,
                                 py::array_t<double, py::array::c_style | py::array::forcecast> pySdf,
                                 const double targetEdgeSpacing,
                                 const double minContourLen) {
                Eigen::MatrixX3d vertices = matrixX3dFromArray(pyVertices);
                Eigen::MatrixX3i triangles = matrixX3iFromArray(pyTriangles);
                std::vector<double> sdf = vectorDoubleFromArray(pySdf);

                std::tuple<Eigen::MatrixX3d, std::vector<std::pair<size_t, size_t>>> result;
                std::vector<MeshIO::IOVertex > ioVertices(vertices.rows());
                std::vector<MeshIO::IOElement> ioElements(triangles.rows());
                for (size_t i = 0; i < ioVertices.size(); ++i) ioVertices[i].point = vertices.row(i);
                for (size_t i = 0; i < ioElements.size(); ++i) ioElements[i]       = MeshIO::IOElement(triangles(i, 0), triangles(i, 1), triangles(i, 2));
                extract_contours(ioVertices, ioElements, sdf, targetEdgeSpacing, minContourLen,
                                 std::get<0>(result), std::get<1>(result));
                return result;
            }, 
            py::arg("vertices"),
            py::arg("triangles"),
            py::arg("sdf"),
            py::arg("targetEdgeSpacing") = std::numeric_limits<double>::max(),
            py::arg("minContourLen") = 0);

    m.def("triangulate_channel_walls", [](py::array_t<double, py::array::c_style | py::array::forcecast> pyPts,
                                          py::array_t<int, py::array::c_style | py::array::forcecast> pyEdges,
                                          double triArea,
                                          const std::string &flags,
                                          bool omitQualityFlag,
                                          py::object pyHolePoints) {
            std::vector<Eigen::Vector2d> pts = points2dFromArray(pyPts);
            std::vector<std::pair<size_t, size_t>> edges = edgesFromArray(pyEdges, pts.size());
            std::vector<Point2D> holePoints = holePointsFromObject(pyHolePoints);

            std::vector<MeshIO::IOVertex > vertices;
            std::vector<MeshIO::IOElement> elements;
            std::vector<int> pointMarkers;
            std::vector<std::array<int, 2>> markedEdges;
            triangulatePSLG(pts, edges, holePoints,
                            vertices, elements, triArea, flags, &pointMarkers, &markedEdges, omitQualityFlag);
            return py::make_tuple(std::make_shared<Mesh>(elements, vertices), pointMarkers, markedEdges);
        }, py::arg("pts"), py::arg("edges"), py::arg("triArea") = 0.01, py::arg("flags") = "", py::arg("omitQualityFlag") = false, py::arg("holePoints") = py::none());

    ////////////////////////////////////////////////////////////////////////////////
    // Enable output redirection from Python side
    ////////////////////////////////////////////////////////////////////////////////
    py::add_ostream_redirect(m, "ostream_redirect");
}
