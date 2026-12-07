// Per-step pair potential energy and configurational pressure for the XL MD driver.
#include "compute.h"
#include "domain.h"
#include "error.h"
#include "fix.h"
#include "modify.h"
#include "update.h"

#include <algorithm>
#include <array>
#include <string>

namespace {
using namespace LAMMPS_NS;

class FixXLPairObservables : public Fix {
 public:
  FixXLPairObservables(LAMMPS *lmp, int narg, char **arg) : Fix(lmp, narg, arg) {
    if (narg != 3 || igroup != 0 || domain->dimension != 3)
      error->all(FLERR, "Use fix ID all xl/pair/observables in three dimensions");
    energy_id = std::string(id) + "_pair_pe";
    pressure_id = std::string(id) + "_pair_pressure";
    if (modify->get_compute_by_id(energy_id) || modify->get_compute_by_id(pressure_id))
      error->all(FLERR, "Compute ID already in use for fix {}", id);

    // Both stock computes read global pair tallies only. In particular the
    // pressure has no temperature compute and the energy excludes other fixes.
    energy = modify->add_compute(energy_id + " all pe pair", 0);
    pressure = modify->add_compute(pressure_id + " all pressure NULL pair", 0);
    datamask_read = datamask_modify = 0;
    kokkosable = 1;
    nevery = global_freq = 1;
    vector_flag = 1;
    size_vector = values.size();
    extvector = -1;
    extlist = extensive.data();
    schedule(update->ntimestep);
  }

  ~FixXLPairObservables() override {
    if (modify->get_compute_by_id(energy_id) == energy) modify->delete_compute(energy_id);
    if (modify->get_compute_by_id(pressure_id) == pressure) modify->delete_compute(pressure_id);
  }

  void init() override {
    if (modify->get_compute_by_id(energy_id) != energy ||
        modify->get_compute_by_id(pressure_id) != pressure)
      error->all(FLERR, "Computes owned by fix {} were removed or replaced", id);
    schedule(update->ntimestep);
  }

  int setmask() override { return FixConst::END_OF_STEP; }
  void setup(int) override { end_of_step(); }

  void end_of_step() override {
    values[0] = energy->compute_scalar();
    pressure->compute_vector();
    std::copy_n(pressure->vector, 6, values.begin() + 1);
    schedule(update->ntimestep + 1);
  }

  double compute_vector(int i) override { return values[i]; }

 private:
  void schedule(bigint step) {
    energy->addstep(step);
    pressure->addstep(step);
  }

  std::string energy_id, pressure_id;
  Compute *energy = nullptr, *pressure = nullptr;
  std::array<int, 7> extensive{1, 0, 0, 0, 0, 0, 0};
  std::array<double, 7> values{};
};

const bool registered = [] {
  Modify::fix_styles().set_plugin("xl/pair/observables",
      [](LAMMPS *lmp, int narg, char **arg) -> Fix * { return new FixXLPairObservables(lmp, narg, arg); });
  return true;
}();
}  // namespace
