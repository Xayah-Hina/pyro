import std;
import pyro.scene;
import app.volume;
import app.headless;

int wmain(int argc, wchar_t** argv) try {
    if (argc < 2 || argc > 3) throw std::runtime_error("Usage: headless scene.usda [output.png]");
    const auto scene = pyro::usd::Scene::read(argv[1]);
    pyro::Simulation::run(scene.simulation, false, [&](auto& simulation) { pyro::app::Headless::run(simulation, scene.view, argc == 3 ? argv[2] : nullptr); });
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
