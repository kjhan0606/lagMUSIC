// Run in a fresh directory. Build with transfer_camb.cc, transfer_function.cc,
// and log.cc, enabling FFTW3 headers, OpenMP, GSL, and --wrap=gsl_spline_eval.
#include "transfer_function.hh"

#include <algorithm>
#include <array>
#include <cstring>
#include <iomanip>
#include <memory>
#include <omp.h>

namespace {
constexpr std::array<tf_type, 6> fields{{total, cdm, baryon, vtotal, vcdm, vbaryon}};
constexpr int thread_count = 4;
std::array<std::vector<const gsl_interp_accel *>, thread_count> thread_accelerators;

void write_fixture(const std::string &name, int rows, bool signed_baryons) {
  std::ofstream table(name + ".dat");
  table << std::setprecision(17);
  for (int i = 0; i < rows; ++i) {
    const double k = std::pow(10.0, -2.0 + 4.0 * i / (rows - 1));
    const double c = 2.0 / (1.0 + k);
    const double b = (signed_baryons ? std::cos(5.0 * k) : 1.0) * c * 0.3;
    table << k << ' ' << c << ' ' << b << " 0 0 0 "
          << (0.85 * c + 0.15 * b) << " 0 0 0 "
          << 0.5 * c << ' ' << 0.8 * b << " 0\n";
  }
  std::ofstream config(name + ".conf");
  config << "[setup]\nzstart = 49\n"
            "[cosmology]\nOmega_b = 0.045\nOmega_m = 0.3\nOmega_L = 0.7\n"
            "H0 = 67.36\nsigma_8 = 0.8\nnspec = 0.965\ntransfer = camb_file\n"
            "transfer_file = " << name << ".dat\n";
  if (!table || !config)
    throw std::runtime_error("Could not write CAMB replay fixtures");
}

struct TransferPair {
  config_file fine_config{"fine.conf"};
  config_file coarse_config{"coarse.conf"};
  std::unique_ptr<transfer_function> fine{select_transfer_function_plugin(fine_config)};
  std::unique_ptr<transfer_function> coarse{select_transfer_function_plugin(coarse_config)};

  std::array<double, 2> evaluate(int sample) const {
    const tf_type field = fields[sample % fields.size()];
    const double fraction = ((sample / fields.size()) * 797 % 4093) / 4093.0;
    // Alternate intervals and table sizes, with in-range points and both tails.
    const double k = std::pow(10.0, -2.2 + 4.4 * fraction);
    return {{fine->compute(k, field), coarse->compute(k, field)}};
  }
};
}

extern "C" double __real_gsl_spline_eval(const gsl_spline *, double, gsl_interp_accel *);

extern "C" double __wrap_gsl_spline_eval(const gsl_spline *spline, double log_k,
                                       gsl_interp_accel *accelerator) {
  if (omp_in_parallel() && accelerator) {
    auto &seen = thread_accelerators[omp_get_thread_num()];
    if (std::find(seen.begin(), seen.end(), accelerator) == seen.end())
      seen.push_back(accelerator);
  }
  return __real_gsl_spline_eval(spline, log_k, accelerator);
}

int main() {
  write_fixture("fine", 4097, true);
  write_fixture("coarse", 17, false);
  const TransferPair transfers;
  constexpr int samples = 4093 * fields.size();
  std::vector<std::array<double, 2>> serial(samples), parallel(samples);
  for (int i = 0; i < samples; ++i) {
    serial[i] = transfers.evaluate(i);
    if (!std::isfinite(serial[i][0]) || !std::isfinite(serial[i][1]))
      throw std::runtime_error("Nonfinite serial spline evaluation");
  }

  omp_set_dynamic(0);
  int team_size = 0;
  #pragma omp parallel num_threads(thread_count)
  {
    #pragma omp single
    team_size = omp_get_num_threads();
    #pragma omp for schedule(static, 13)
    for (int i = 0; i < samples; ++i)
      parallel[i] = transfers.evaluate(i);
  }

  if (team_size != thread_count)
    throw std::runtime_error("CAMB replay requires four OpenMP threads");
  int shared_accelerators = 0;
  for (int i = 0; i < team_size; ++i)
    for (int j = i + 1; j < team_size; ++j)
      for (const auto *accelerator : thread_accelerators[i]) {
        const auto &others = thread_accelerators[j];
        if (std::find(others.begin(), others.end(), accelerator) != others.end())
          ++shared_accelerators;
      }
  int mismatches = 0;
  for (int i = 0; i < samples; ++i)
    if (std::memcmp(serial[i].data(), parallel[i].data(), 2 * sizeof(double)) != 0)
      ++mismatches;
  std::cout << "CAMB thread replay: " << samples * 2 << " evaluations, "
            << mismatches << " mismatched pairs, " << shared_accelerators
            << " cache addresses shared across thread pairs\n";
  return mismatches == 0 && shared_accelerators == 0 ? 0 : 1;
}
