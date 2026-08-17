import gmsh
import meshio
import numpy as np

lc = 2e-2


gmsh.initialize()

gmsh.model.add("data\\mesh\\mesh_test2.msh")  # 创建模型

vertices = [
    [0, 0], [2, 0], [2, 1], [1.2, 1.3], [0.7, 1.3], [0, 1]
]
width = 10

P1 = gmsh.model.geo.addPoint(0, 0, 0)
P2 = gmsh.model.geo.addPoint(100,0,0)
P3 = gmsh.model.geo.addPoint(100,100,0)
P4 = gmsh.model.geo.addPoint(0, 100, 0)

P5 = gmsh.model.geo.addPoint(width, width, 0)
P6 = gmsh.model.geo.addPoint(100-width, width, 0)
P7 = gmsh.model.geo.addPoint(100-width, 100-width, 0)
P8 = gmsh.model.geo.addPoint(width, 100-width, 0)

line1 = gmsh.model.geo.addLine(P1, P2)
line2 = gmsh.model.geo.addLine(P2, P3)
line3 = gmsh.model.geo.addLine(P3, P4)
line4 = gmsh.model.geo.addLine(P4, P1)
line5 = gmsh.model.geo.addLine(P5, P6)
line6 = gmsh.model.geo.addLine(P6, P7)
line7 = gmsh.model.geo.addLine(P7, P8)
line8 = gmsh.model.geo.addLine(P8, P5)

gmsh.model.geo.addCurveLoop([line1, line2, line3, line4], 1)
#gmsh.model.geo.addCurveLoop([line5, line6, line7, line8], 2)


gmsh.model.geo.addPlaneSurface([1], 1)
#gmsh.model.geo.addPlaneSurface([2], 2)
#model_made_point(vertices)
# 均匀插点
#gmsh.model.geo.mesh.setTransfiniteCurve(line1, 41)
#gmsh.model.geo.mesh.setTransfiniteCurve(line2, 41)
#gmsh.model.geo.mesh.setTransfiniteCurve(line3, 41)
#gmsh.model.geo.mesh.setTransfiniteCurve(line4, 41)

# 生成超限网格
gmsh.model.geo.mesh.setTransfiniteSurface(1, "Right", [line1, line2, line3, line4])
gmsh.option.setNumber("Mesh.Algorithm", 5)
# 将三角形网格合并成四边形网格
gmsh.model.geo.mesh.setRecombine(2, 1)

gmsh.model.geo.synchronize()

# 设置平滑选项的参数
# gmsh.option.setNumber("Mesh.Smoothing", 1000)
# # 设置是否显示标签值
# gmsh.option.setNumber("Geometry.PointNumbers", 1)
gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 10)
gmsh.model.mesh.generate(2)
gmsh.write("data\\mesh\\mesh_test2.msh")  # 生成.msh网格文件

gmsh.fltk.run()
gmsh.finalize()
