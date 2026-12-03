#include <mesh_plane_cut/mesh_plane_cut.hh>
#include <fstream>
#include <sstream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace meshcut {
namespace {
struct Reader {
    std::istream& stream;
    int lineNumber=0;
    bool swapBytes=false;
    template<class T> T binaryValue() {
        char bytes[sizeof(T)];
        if (!stream.read(bytes, sizeof(T))) fail("truncated binary MSH record");
        if (swapBytes) std::reverse(bytes, bytes + sizeof(T));
        T value;
        std::memcpy(&value, bytes, sizeof(T));
        return value;
    }
    void binaryNewline() {
        int c = stream.get();
        if (c == '\r') c = stream.get();
        if (c != '\n') fail("expected newline after binary MSH data");
        ++lineNumber;
    }
    void byteOrder() {
        auto one = binaryValue<std::int32_t>();
        if (one != 1) {
            char bytes[sizeof(one)];
            std::memcpy(bytes, &one, sizeof(one));
            std::reverse(bytes, bytes + sizeof(one));
            std::memcpy(&one, bytes, sizeof(one));
            if (one != 1) fail("invalid binary MSH byte-order marker");
            swapBytes = true;
        }
        binaryNewline();
    }
    [[noreturn]] void fail(const std::string& msg) const { throw std::runtime_error("MSH line " + std::to_string(lineNumber)+": "+msg); }
    std::string line() {
        std::string s;
        while (std::getline(stream,s)) {
            ++lineNumber;
            auto begin=s.find_first_not_of(" \t\r");
            if (begin!=std::string::npos) return s.substr(begin,s.find_last_not_of(" \t\r")-begin+1);
        }
        fail("unexpected EOF / missing section or count mismatch");
    }
    void expect(const std::string& token) { if (line()!=token) fail("expected "+token+" (extra sections are unsupported)"); }
    std::istringstream row() { std::istringstream s(line()); s.imbue(std::locale::classic()); return s; }
    void end(std::istringstream& s) { std::string extra; if (!s || (s>>extra)) fail("malformed row / wrong number of fields"); }
    int count() { auto s=row(); long long n=-1; s>>n; end(s); if (n<=0 || n>std::numeric_limits<int>::max()) fail("count must be in [1, INT_MAX]"); return int(n); }
};
}
TriangleMesh readMSH22(std::istream& in) {
    Reader r{in}; r.expect("$MeshFormat");
    auto header=r.row(); std::string version; int binary=-1, size=-1; header>>version>>binary>>size; r.end(header);
    if (version!="2.2" || (binary!=0 && binary!=1) || size!=8)
        r.fail("only MSH 2.2 ASCII/binary with 8-byte coordinates is supported");
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "MSH binary requires IEEE 754 64-bit doubles");
    if (binary) r.byteOrder();
    r.expect("$EndMeshFormat"); r.expect("$Nodes"); int nv=r.count();
    TriangleMesh m; m.V.resize(nv,3);
    for (int i=0;i<nv;++i) {
        long long id=0;
        if (binary) {
            id = r.binaryValue<std::int32_t>();
            for (int k=0; k<3; ++k) m.V(i,k) = r.binaryValue<double>();
        } else {
            auto s=r.row();
            s>>id>>m.V(i,0)>>m.V(i,1)>>m.V(i,2);
            r.end(s);
        }
        if (id!=i+1) r.fail("node IDs must be sequential starting at 1");
        if (!m.V.row(i).allFinite()) r.fail("nonfinite vertex");
    }
    if (binary) r.binaryNewline();
    r.expect("$EndNodes"); r.expect("$Elements"); int nf=r.count(); m.F.resize(nf,3);
    int blockRemaining=0;
    std::int32_t binaryTags=0;
    for (int i=0;i<nf;++i) {
        if (binary) {
            if (blockRemaining == 0) {
                auto type = r.binaryValue<std::int32_t>();
                blockRemaining = r.binaryValue<std::int32_t>();
                binaryTags = r.binaryValue<std::int32_t>();
                if (type != 2 || blockRemaining <= 0 || blockRemaining > nf-i || binaryTags < 0)
                    r.fail("invalid binary element block: require triangles, positive bounded count, nonnegative tags");
            }
            if (r.binaryValue<std::int32_t>() != i+1)
                r.fail("element IDs must be sequential starting at 1");
            for (std::int32_t k=0; k<binaryTags; ++k) r.binaryValue<std::int32_t>();
            for (int k=0; k<3; ++k) {
                auto vertex = r.binaryValue<std::int32_t>();
                if (vertex < 1 || vertex > nv) r.fail("invalid node reference");
                m.F(i,k) = vertex-1;
            }
            --blockRemaining;
            continue;
        }
        auto s=r.row(); long long id=0,type=0,tags=-1; s>>id>>type>>tags;
        if (!s || id!=i+1 || type!=2 || tags<0) r.fail("expected sequential element ID, type 2, nonnegative tag count");
        for (long long k=0;k<tags;++k) { long long tag; if (!(s>>tag)) r.fail("invalid integer tags or tag count"); }
        for (int k=0;k<3;++k) { long long v=0; s>>v; if (!s || v<1 || v>nv) r.fail("invalid node reference"); m.F(i,k)=int(v-1); }
        r.end(s);
    }
    if (binary) r.binaryNewline();
    r.expect("$EndElements"); std::string tail;
    while (std::getline(in,tail)) if (tail.find_first_not_of(" \t\r")!=std::string::npos) r.fail("unsupported section or trailing data");
    if (in.bad()) r.fail("I/O error");
    validateMesh(m); return m;
}
TriangleMesh readMSH22(const std::string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) throw std::runtime_error("cannot open input: "+path); return readMSH22(f);
}
}
