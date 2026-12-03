
import math
from collections import Counter
from pathlib import Path

# ===== 形状パラメータ =====
ASYMMETRY = 0.27    # 上下の膨らみの非対称性
NECK_DEPTH = 0.53   # くびれの深さ
NECK_WIDTH = 0.24   # くびれの幅
BEND = 0.22         # 横方向の曲がり

# ===== メッシュ解像度 =====
N_Z = 24
N_THETA = 48

OUTPUT = Path("asymmetric_gourd.msh")

vertices = []
faces = []

def radius(z):
    return math.sqrt(max(0.0, 1.0 - z*z)) * (
        1.0
        + ASYMMETRY * z
        - NECK_DEPTH * math.exp(-(z / NECK_WIDTH)**2)
    )

def center_x(z):
    return BEND * (1.0 - z*z)

# 下端の極点
vertices.append((center_x(-1.0), 0.0, -1.0))

# 緯度方向のリングを生成
for i in range(1, N_Z):
    z = -1.0 + 2.0 * i / N_Z
    r = radius(z)

    for j in range(N_THETA):
        theta = 2.0 * math.pi * j / N_THETA

        # 断面も少し非対称にする
        rx = r * (1.0 + 0.12*z)
        ry = r * (1.0 - 0.10*z)

        x = center_x(z) + rx * math.cos(theta)
        y = ry * math.sin(theta)

        vertices.append((x, y, z))

# 上端の極点
vertices.append((center_x(1.0), 0.0, 1.0))

# 0-based indexing
def ring_id(i, j):
    return 1 + (i - 1)*N_THETA + j % N_THETA

top_id = len(vertices) - 1

# 下端キャップ
for j in range(N_THETA):
    faces.append((
        0,
        ring_id(1, j+1),
        ring_id(1, j)
    ))

# リング間の三角形
for i in range(1, N_Z-1):
    for j in range(N_THETA):
        a = ring_id(i, j)
        b = ring_id(i, j+1)
        c = ring_id(i+1, j)
        d = ring_id(i+1, j+1)

        faces.append((a, b, d))
        faces.append((a, d, c))

# 上端キャップ
for j in range(N_THETA):
    faces.append((
        ring_id(N_Z-1, j),
        ring_id(N_Z-1, j+1),
        top_id
    ))

# ===== トポロジー検査 =====
edge_counts = Counter()

for a, b, c in faces:
    for u, v in ((a,b), (b,c), (c,a)):
        edge_counts[tuple(sorted((u,v)))] += 1

assert all(n == 2 for n in edge_counts.values())
assert (
    len(vertices) - len(edge_counts) + len(faces) == 2
)

# ===== Gmsh MSH 2.2 ASCII出力 =====
with OUTPUT.open("w", encoding="ascii") as f:
    f.write("$MeshFormat\n")
    f.write("2.2 0 8\n")
    f.write("$EndMeshFormat\n")

    f.write("$Nodes\n")
    f.write(f"{len(vertices)}\n")

    for i, (x, y, z) in enumerate(vertices, 1):
        f.write(f"{i} {x:.16g} {y:.16g} {z:.16g}\n")

    f.write("$EndNodes\n")

    f.write("$Elements\n")
    f.write(f"{len(faces)}\n")

    for i, (a, b, c) in enumerate(faces, 1):
        # Element type 2: 3-node triangle
        # Number of tags: 0
        f.write(f"{i} 2 0 {a+1} {b+1} {c+1}\n")

    f.write("$EndElements\n")

print(f"Saved: {OUTPUT.resolve()}")
print(f"Vertices: {len(vertices)}")
print(f"Triangles: {len(faces)}")
print("Closed manifold / Euler characteristic: OK")
