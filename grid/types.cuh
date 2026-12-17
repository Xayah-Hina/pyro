#ifndef PYRO_GRID_TYPES_CUH
#define PYRO_GRID_TYPES_CUH

namespace pyro {
    enum struct Location : unsigned char { Cell = 0b000, FaceX = 0b001, FaceY = 0b010, FaceZ = 0b100, EdgeX = 0b110, EdgeY = 0b101, EdgeZ = 0b011, Vertex = 0b111 };
    enum struct PeriodicAxes : unsigned char { None = 0b000, X = 0b001, Y = 0b010, Z = 0b100, XY = 0b011, XZ = 0b101, YZ = 0b110, XYZ = 0b111 };
    enum struct VectorLayout { MAC, Cell, Vertex, Edge };
    enum struct Condition : unsigned char { Dirichlet, Neumann, Robin };
}
#endif
