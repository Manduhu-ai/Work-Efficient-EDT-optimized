#include "fused_workspace.cuh"
#include "Init.cuh"
#include "validation.hpp"
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {
struct Options {
    int n = 512, gpu = 0, warmup = 10, repeats = 100;
    std::uint32_t seed = 16;
    double percent = 1.;
    int threads = 256;
    bool check = false, verify = false, breakdown = false, squared = false;
    bool sweep = false, given_size = false, random_options = false;
    std::string input, output;
};

void help() {
    std::cout <<
        "Usage: edt [--check] [--gpu N]\n"
        "       edt [--size N | --sweep | --input image.pgm] [options]\n"
        "  --check          Test the GPU transform in both output modes\n"
        "  --threads N      Block size 128, 256 (default) or 512\n"
        "  --verify         Compare the benchmark result with the CPU reference\n"
        "  --size N         Square image side in 1..16384 (default 512)\n"
        "  --sweep          Benchmark 512, 1024, 2048, 4096 and 8192\n"
        "  --percent P      Feature probability in percent, 0..100 (default 1)\n"
        "  --seed N         Unsigned random seed (default 16)\n"
        "  --warmup N       Untimed iterations (default 10)\n"
        "  --repeats N      Timed iterations (default 100)\n"
        "  --breakdown      Additional, separately timed kernel measurements\n"
        "  --squared        Exact int32 squared distances (default float EDT)\n"
        "  --input FILE     Square P2/P5 PGM, features below 127 on 0..255 scale\n"
        "  --output FILE    Save raw row-major float32 or int32 samples\n"
        "  --gpu N          CUDA device index (default 0)\n";
}

Options parse(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("Missing value for " + arg);
            return argv[i];
        };
        auto number = [&](long long lo, long long hi) {
            const auto s = value();
            std::size_t k = 0;
            const long long v = std::stoll(s, &k);
            if (k != s.size() || v < lo || v > hi)
                throw std::invalid_argument("Out of range for " + arg + " (" + s + ")");
            return v;
        };
        if (arg == "--help" || arg == "-h") { help(); std::exit(0); }
        else if (arg == "--check") o.check = true;
        else if (arg == "--threads") {
            o.threads = int(number(128,512));
            if (o.threads != 128 && o.threads != 256 && o.threads != 512)
                throw std::invalid_argument("Choose --threads 128, 256 or 512");
        }
        else if (arg == "--verify") o.verify = true;
        else if (arg == "--sweep") o.sweep = true;
        else if (arg == "--breakdown") o.breakdown = true;
        else if (arg == "--squared") o.squared = true;
        else if (arg == "--gpu") o.gpu = int(number(0, INT_MAX));
        else if (arg == "--size") { o.n = int(number(1, MAX_SIDE)); o.given_size = true; }
        else if (arg == "--seed") { o.seed = std::uint32_t(number(0, UINT32_MAX)); o.random_options = true; }
        else if (arg == "--warmup") o.warmup = int(number(0, 100000));
        else if (arg == "--repeats") o.repeats = int(number(1, 100000));
        else if (arg == "--input") o.input = value();
        else if (arg == "--output") o.output = value();
        else if (arg == "--percent") {
            const auto s = value();
            std::size_t k = 0;
            o.percent = std::stod(s, &k);
            if (k != s.size() || !std::isfinite(o.percent) || o.percent < 0 || o.percent > 100)
                throw std::invalid_argument("Expected --percent between 0 and 100");
            o.random_options = true;
        } else throw std::invalid_argument("Unknown option " + arg + " (see --help)");
    }
    if (o.sweep && (o.given_size || !o.input.empty() || !o.output.empty()))
        throw std::invalid_argument("Use --sweep without --size, --input or --output");
    if (!o.input.empty() && (o.given_size || o.random_options))
        throw std::invalid_argument("The input image determines its size and features");
    if (!o.input.empty() && o.input == o.output)
        throw std::invalid_argument("Use a separate output file");
    if (o.check && (o.sweep || o.given_size || o.random_options || o.verify || o.breakdown ||
                    o.squared || !o.input.empty() || !o.output.empty()))
        throw std::invalid_argument("Run --check separately, or use --verify for a benchmark");
    return o;
}

struct Events {
    std::vector<cudaEvent_t> v;
    explicit Events(int count) : v(count, nullptr) {
        try {
            for (auto &e : v) EDT_CUDA(cudaEventCreate(&e));
        } catch (...) {
            for (auto e : v) if (e) cudaEventDestroy(e);
            throw;
        }
    }
    ~Events() { for (auto e : v) cudaEventDestroy(e); }
    Events(const Events &) = delete;
    Events &operator=(const Events &) = delete;
    float ms(int i) const {
        float elapsed = 0;
        EDT_CUDA(cudaEventElapsedTime(&elapsed, v[i], v[i+1]));
        return elapsed;
    }
};

double median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return 0.5 * (double(v[(v.size()-1)/2]) + double(v[v.size()/2]));
}

void run_checks(int threads) {
    int count = 0;
    long long pixels = 0;
    reference::cases([&](int n, const char *name, const Image &a) {
        std::cout << std::setw(5) << n << "  " << name << " ... " << std::flush;
        const auto expected = reference::squared(a, n);
        std::vector<int> d2(a.size());
        std::vector<float> dist(a.size());
        compute_fused_GPU(a.data(), d2.data(), n, threads);
        reference::compare(d2, expected, n);
        compute_fused_GPU(a.data(), dist.data(), n, threads);
        reference::compare(dist, expected, n);
        std::cout << "OK\n";
        ++count;
        pixels += static_cast<long long>(a.size());
    });
    std::cout << "PASS  " << count << " images, " << pixels << " pixels in each mode, "
              << 2*pixels << " values total.\n";
}

template<int K, class Workspace>
void breakdown(Workspace &work, const char *name, const char *const (&labels)[K], int repeats) {
    const int count = std::min(repeats, 25);
    Events stages(K+1);
    std::array<std::vector<float>, K> times;
    for (int i = 0; i < count; ++i) {
        work.launch(stages.v.data(), false);
        EDT_CUDA(cudaEventSynchronize(stages.v.back()));
        for (int k = 0; k < K; ++k) times[k].push_back(stages.ms(k));
    }
    std::cout << "  " << name << " per-kernel medians (ms), " << count << " additional runs\n";
    for (int k = 0; k < K; ++k)
        std::cout << "    " << std::left << std::setw(33) << labels[k] << std::right
                  << std::setprecision(6) << median(times[k]) << '\n';
}

double summarize(const char *label, const std::vector<float> &samples, std::size_t npix) {
    const double med = median(samples);
    std::cout << std::setprecision(6) << "  " << label << " (ms)  median " << med
              << "  mean " << std::accumulate(samples.begin(), samples.end(), 0.)/samples.size()
              << "  min " << *std::min_element(samples.begin(),samples.end());
    if (med > 0) std::cout << "  " << std::setprecision(3) << npix/(med*1.e6) << " Gpixel/s";
    std::cout << '\n';
    return med;
}

template<class T>
void benchmark(const Options &o, int n) {
    const Image input = o.input.empty() ? initImage(n, o.percent, o.seed) : load_image_data(o.input, n);
    const std::size_t features = input.size() - std::count(input.begin(), input.end(), EMPTY);
    std::cout << "\n" << n << " x " << n << "  features " << features
              << " (" << std::fixed << std::setprecision(4) << 100.*features/input.size() << "%)"
              << "  " << (o.squared ? "int32 squared EDT" : "float32 EDT") << std::endl;

    FusedWorkspace<T> fused(n, o.threads);
    fused.upload(input.data());
    std::cout << "  Fused block " << o.threads << " threads, column shared memory "
              << fused.column_shared_bytes() << " B/block, theoretical maximum "
              << fused.blocks_per_sm() << " column blocks/SM\n";

    Events time(o.repeats+1);
    for (int i = 0; i < o.warmup; ++i) fused.launch();
    EDT_CUDA(cudaDeviceSynchronize());
    // One event at each pipeline boundary.
    // No per-kernel profiling, CPU transfers or sync inside this loop.
    EDT_CUDA(cudaEventRecord(time.v[0]));
    for (int i = 0; i < o.repeats; ++i) {
        fused.launch(nullptr, false);
        EDT_CUDA(cudaEventRecord(time.v[i+1]));
    }
    EDT_CUDA(cudaEventSynchronize(time.v.back()));
    std::vector<float> times;
    for (int i = 0; i < o.repeats; ++i) times.push_back(time.ms(i));

    if (o.verify || !o.output.empty()) {
        std::vector<T> got(input.size());
        fused.download(got.data());
        if (o.verify) {
            reference::compare(got, reference::squared(input,n),n);
            std::cout << "  PASS  matched independent CPU reference\n";
        }
        if (!o.output.empty()) {
            save_distances(o.output, got);
            std::cout << "  Saved " << o.output << '\n';
        }
    }
    summarize("Fused", times, input.size());
    if (o.breakdown) breakdown(fused,"Fused",FUSED_LABELS,o.repeats);
}

} // namespace

int main(int argc, char **argv) {
    try {
        const Options o = parse(argc, argv);
        EDT_CUDA(cudaSetDevice(o.gpu));
        cudaDeviceProp p{};
        EDT_CUDA(cudaGetDeviceProperties(&p, o.gpu));
        if (p.warpSize != 32 || p.maxThreadsPerBlock < 1024)
            throw std::runtime_error("Expected 32-lane warps and support for 1024-thread blocks");
        std::cout << "GPU " << o.gpu << "  " << p.name << "  sm_" << p.major << p.minor
                  << "  CUDA runtime headers " << CUDART_VERSION << '\n';
        if (o.check) { run_checks(o.threads); return 0; }
        std::cout << "Warmup " << o.warmup << "  repeats " << o.repeats;
        if (o.input.empty()) std::cout << "  seed " << o.seed << "  requested " << o.percent << "%";
        else std::cout << "  input " << o.input;
        std::cout << "\nTiming includes both transposes and distance evaluation. "
                     "Transfers, allocations and CPU verification are excluded.\n";
        const auto run = [&](int n) {
            if (o.squared) benchmark<int>(o,n);
            else benchmark<float>(o,n);
        };
        if (o.sweep) { for (int n = 512; n <= 8192; n *= 2) run(n); }
        else run(o.n);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "ERROR  " << e.what() << '\n';
        return 1;
    }
}
