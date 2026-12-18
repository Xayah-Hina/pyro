#ifndef PYRO_SOLVER_GRID_TYPES_CUH
#define PYRO_SOLVER_GRID_TYPES_CUH

namespace pyro {
    enum struct Storage { Linear, Aligned32, Aligned128, Array };
    enum struct Location : unsigned char { Cell = 0b000, FaceX = 0b001, FaceY = 0b010, FaceZ = 0b100, EdgeX = 0b110, EdgeY = 0b101, EdgeZ = 0b011, Vertex = 0b111 };
    enum struct VectorLayout { MAC, Cell, Vertex, Edge };
    enum struct Condition : unsigned char { Dirichlet, Neumann, Robin };
}
#endif
