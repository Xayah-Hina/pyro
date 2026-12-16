import std;
import app.headless;

int wmain(int argc, wchar_t** argv) try {
    pyro::app::Headless::run({argv + 1, static_cast<std::size_t>(argc - 1)});
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
