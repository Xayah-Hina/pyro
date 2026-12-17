import std;
import app.scene;
import app.editor;

int wmain(int argc, wchar_t** argv) try {
    if (argc != 2) throw std::runtime_error("Usage: editor scene.usda");
    const auto scene = pyro::app::Scene::read(argv[1]);
    pyro::app::Simulation::run(scene.simulation, true, [&](auto& simulation) { pyro::app::Editor{simulation, scene}.run(); });
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
