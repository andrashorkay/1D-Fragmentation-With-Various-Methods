#include "make_bar.hh"

#include "material_field.hh"
#include "parameters.hh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

Bar makeBar(const Parameters& params, const MaterialField& material_field) {
  Bar bar;

  // Physical bar length is kept fixed.
  const double L = params.length;

  // Number of material points corresponding approximately to the requested dx.
  const std::size_t num_points =
      static_cast<std::size_t>(std::llround(L / params.dx));

  if (num_points < 2) {
    throw std::runtime_error(
        "The bar must contain at least two material points.");
  }

  // Actual discretisation spacing. This guarantees that the bar length
  // remains exactly L.
  const double dx = L / static_cast<double>(num_points);

  // Physical peridynamic horizon, independent of the discretisation spacing.
  const double horizon = params.horizon;

  if (horizon <= dx) {
    throw std::runtime_error(
        "The peridynamic horizon must be greater than dx.");
  }

  // Number of point spacings contained in one horizon.
  const double m = horizon / dx;

  // Each point owns a cell dx wide. A neighbour whose centre lies up to
  // half a cell beyond the horizon still partially overlaps the horizon.
  const double radius = dx / 2.0;

  const std::size_t reach =
      static_cast<std::size_t>(std::floor((horizon + radius) / dx + 1e-12));

  if (reach == 0) {
    throw std::runtime_error(
        "The peridynamic horizon contains no neighbouring points.");
  }

  const std::size_t num_boundary = reach;
  const std::size_t num_total = num_points + 2 * num_boundary;

  // Coordinates of all points, including ghost points.
  // The physical bar is centred on x = 0, consistently with the CZM.
  std::vector<double> x(num_total);

  for (std::size_t i = 0; i < num_total; ++i) {
    x[i] =
        -0.5 * L +
        (static_cast<double>(i) + 0.5 - static_cast<double>(num_boundary)) * dx;
  }

  // Indices of points inside the physical bar.
  std::vector<std::size_t> inside;
  inside.reserve(num_points);

  for (std::size_t i = 0; i < num_points; ++i) {
    inside.push_back(num_boundary + i);
  }

  // Boundary points are the ghost points on the two ends.
  std::vector<std::size_t> boundary;
  boundary.reserve(2 * num_boundary);

  for (std::size_t i = 0; i < num_boundary; ++i) {
    boundary.push_back(i);
  }

  for (std::size_t i = num_boundary + num_points; i < num_total; ++i) {
    boundary.push_back(i);
  }

  // Physical cross-sectional area and material-point volume.
  // The area must not depend on the discretisation spacing.
  const double area = params.area;
  const double volume = area * dx;

  // bonds
  std::size_t num_bonds = 0;
  for (std::size_t gap = 1; gap <= reach; ++gap) {
    num_bonds += num_total - gap;
  }

  std::vector<std::size_t> bi;
  std::vector<std::size_t> bj;
  bi.reserve(num_bonds);
  bj.reserve(num_bonds);

  for (std::size_t gap = 1; gap <= reach; ++gap) {
    const std::size_t n = num_total - gap;

    for (std::size_t i = 0; i < n; ++i) {
      bi.push_back(i);
      bj.push_back(i + gap);
    }
  }

  std::vector<double> bond_length(num_bonds);

  for (std::size_t b = 0; b < num_bonds; ++b) {
    bond_length[b] = x[bj[b]] - x[bi[b]];
  }

  // Partial-volume correction.

  std::vector<double> overlap(num_bonds);
  for (std::size_t b = 0; b < num_bonds; ++b) {
    overlap[b] = (horizon + radius - bond_length[b]) / (2.0 * radius);
    if (bond_length[b] <= horizon - radius) {
      overlap[b] = 1.0;
    }
    if (bond_length[b] > horizon + radius) {
      overlap[b] = 0.0;
    }
    overlap[b] = std::clamp(overlap[b], 0.0, 1.0);
  }

  // Bond weighting.
  std::string bond_shape = params.bond_shape;

  std::transform(bond_shape.begin(),
                 bond_shape.end(),
                 bond_shape.begin(),
                 [](unsigned char c) { return std::tolower(c); });

  std::vector<double> weight(num_bonds);

  if (bond_shape == "constant") {
    std::fill(weight.begin(), weight.end(), 1.0);

  } else if (bond_shape == "conical") {
    for (std::size_t b = 0; b < num_bonds; ++b) {
      weight[b] = std::max(0.0, 1.0 - bond_length[b] / horizon);
      if (bond_length[b] >= horizon * (1.0 - 1e-12)) {
        weight[b] = 0.0;
      }
    }
  } else {
    throw std::invalid_argument("bond_shape must be 'constant' or 'conical'.");
  }

  // Remove bonds with zero overlap or zero weight.
  std::vector<std::size_t> bi_keep;
  std::vector<std::size_t> bj_keep;
  std::vector<double> length_keep;
  std::vector<double> overlap_keep;
  std::vector<double> weight_keep;

  bi_keep.reserve(num_bonds);
  bj_keep.reserve(num_bonds);
  length_keep.reserve(num_bonds);
  overlap_keep.reserve(num_bonds);
  weight_keep.reserve(num_bonds);

  // first physical point index
  const std::size_t first_physical = num_boundary;

  // Last physical point index
  const std::size_t end_physical = num_boundary + num_points;

  // mask to check if a point is physical (inside the bar) or not (ghost)
  const auto is_physical = [&](std::size_t i) {
    return i >= first_physical && i < end_physical;
  };

  // only keep bonds that have at least one physical point and non-zero overlap
  // and weight
  for (std::size_t b = 0; b < num_bonds; ++b) {
    if (overlap[b] > 0.0 && weight[b] > 0.0 &&
        (is_physical(bi[b]) || is_physical(bj[b]))) {
      bi_keep.push_back(bi[b]);
      bj_keep.push_back(bj[b]);
      length_keep.push_back(bond_length[b]);
      overlap_keep.push_back(overlap[b]);
      weight_keep.push_back(weight[b]);
    }
  }

  // move back to the original vectors, which are now smaller
  bi = std::move(bi_keep);
  bj = std::move(bj_keep);
  bond_length = std::move(length_keep);
  overlap = std::move(overlap_keep);
  weight = std::move(weight_keep);

  num_bonds = bi.size();

  // stiffness
  const double E = params.E;
  const double kc = E / (area * horizon * horizon);

  double c;

  if (bond_shape == "constant") {
    c = 2.0 * kc;
  } else {
    c = 6.0 * kc;
  }

  std::vector<double> k_bond(num_bonds);

  for (std::size_t b = 0; b < num_bonds; ++b) {
    k_bond[b] = c * weight[b] * volume * overlap[b];
  }

  const std::size_t mid =
      num_boundary + static_cast<std::size_t>(std::llround(num_points / 2.0)) -
      1;

  double E_as_built = 0.0;

  for (std::size_t b = 0; b < num_bonds; ++b) {
    if (bi[b] == mid || bj[b] == mid) {
      E_as_built += k_bond[b] * bond_length[b];
    }
  }

  E_as_built *= 0.5;
  if (E_as_built <= 0.0) {
    throw std::runtime_error("Computed peridynamic stiffness is not positive.");
  }

  const double stiffness_scale = E / E_as_built;

  for (double& k : k_bond) {
    k *= stiffness_scale;
  }

  std::vector<double> energy_coef(num_bonds);

  for (std::size_t b = 0; b < num_bonds; ++b) {
    energy_coef[b] = 0.5 * k_bond[b] * bond_length[b] * volume;
  }

  // The point values are retained for diagnostics. Bond properties are
  // evaluated directly at the bond midpoint so that the PD model samples the
  // same physical material field as the CZM without introducing additional
  // averaging.

  std::vector<double> strength_pt(num_total);
  std::vector<double> toughness_pt(num_total);

  for (std::size_t i = 0; i < num_total; ++i) {
    strength_pt[i] = material_field.GetSigmac(x[i]);

    toughness_pt[i] = material_field.GetGc(x[i]);
  }

  // Bond strength and toughness.
  std::vector<double> strength(num_bonds);
  std::vector<double> toughness(num_bonds);

  for (std::size_t b = 0; b < num_bonds; ++b) {
    const double bond_midpoint = 0.5 * (x[bi[b]] + x[bj[b]]);

    strength[b] = material_field.GetSigmac(bond_midpoint);

    toughness[b] = material_field.GetGc(bond_midpoint);
  }

  // Elastic-limit stretch.
  std::vector<double> s_elastic(num_bonds);

  for (std::size_t b = 0; b < num_bonds; ++b) {
    s_elastic[b] = strength[b] / E;
  }

  // Compute the energy required to produce one cut.
  double cut_sum = 0.0;
  long long previous_gap = -1;
  for (std::size_t b = 0; b < num_bonds; ++b) {
    const long long gap = std::llround(bond_length[b] / dx);

    if (gap != previous_gap) {
      cut_sum += static_cast<double>(gap) * energy_coef[b];
      previous_gap = gap;
    }
  }

  if (cut_sum <= 0.0) {
    throw std::runtime_error(
        "Could not determine a positive fracture-energy normalisation.");
  }

  std::vector<double> target(num_bonds);
  for (std::size_t b = 0; b < num_bonds; ++b) {
    target[b] = toughness[b] * area / cut_sum;
  }

  std::string bond_law = params.bond_law;
  std::transform(bond_law.begin(),
                 bond_law.end(),
                 bond_law.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  std::vector<double> s_break(num_bonds);
  if (bond_law == "bilinear") {
    for (std::size_t b = 0; b < num_bonds; ++b) {
      s_break[b] = target[b] / s_elastic[b];
    }

  } else if (bond_law == "pmb") {
    for (std::size_t b = 0; b < num_bonds; ++b) {
      s_break[b] = std::sqrt(target[b]);
    }

  } else {
    throw std::invalid_argument("bond_law must be 'bilinear' or 'pmb'.");
  }

  // safety: a bond must break after it starts softening
  if (bond_law == "bilinear") {
    for (std::size_t b = 0; b < num_bonds; ++b) {
      if (s_break[b] <= s_elastic[b]) {
        s_break[b] = s_elastic[b] * (1.0 + 1e-6);
      }
    }
  }

  // Mean elastic and failure stretches actually used by the simulation.
  double mean_s_elastic = 0.0;
  double mean_s_break = 0.0;

  for (std::size_t b = 0; b < num_bonds; ++b) {
    mean_s_elastic += s_elastic[b];
    mean_s_break += s_break[b];
  }

  mean_s_elastic /= static_cast<double>(num_bonds);
  mean_s_break /= static_cast<double>(num_bonds);

  // Every retained interaction touches the physical bar, including bonds
  // joining physical particles to prescribed ghost particles. These bonds
  // must be allowed to soften and break; otherwise they store unbounded
  // recoverable energy after the physical bar fragments.
  // Fragment counting still considers physical-to-physical connectivity only.
  std::vector<bool> can_break(num_bonds, true);

  // The largest stable time step is determined by the stiffest point.
  // The actual time step is obtained by applying the user-defined
  // time-step safety factor.
  std::vector<double> total_spring(num_total, 0.0);
  for (std::size_t b = 0; b < num_bonds; ++b) {
    const double spring = k_bond[b] / bond_length[b];
    total_spring[bi[b]] += spring;
    total_spring[bj[b]] += spring;
  }

  double max_total_spring = 0.0;
  for (const std::size_t i : inside) {
    max_total_spring = std::max(max_total_spring, total_spring[i]);
  }
  if (max_total_spring <= 0.0) {
    throw std::runtime_error(
        "Could not determine a positive stable time step.");
  }

  const double dt_max = std::sqrt(2.0 * params.density / max_total_spring);

  const double dt = params.time_step_factor * dt_max;

  // Calibration diagnostics
  std::cout << "\nPD calibration diagnostics\n";
  std::cout << "E_as_built: " << E_as_built << "\n";
  std::cout << "stiffness_scale: " << stiffness_scale << "\n";
  std::cout << "cut_sum: " << cut_sum << "\n";
  std::cout << "mean_s_elastic: " << mean_s_elastic << "\n";
  std::cout << "mean_s_break: " << mean_s_break << "\n";
  std::cout << "dt_max: " << dt_max << "\n";
  std::cout << "dt: " << dt << "\n";
  std::cout << "time_step_factor: " << params.time_step_factor << "\n";
  std::cout << "dx_calibration: " << dx << "\n";
  std::cout << "horizon_calibration: " << horizon << "\n";
  std::cout << "m_calibration: " << m << "\n\n";
  // Save all the data in the Bar struct.
  bar.L = L;
  bar.dx = dx;
  bar.horizon = horizon;
  bar.m = m;
  bar.num_points = num_points;
  bar.num_boundary = num_boundary;
  bar.num_total = num_total;
  bar.x = std::move(x);
  bar.inside = std::move(inside);
  bar.boundary = std::move(boundary);
  bar.area = area;
  bar.volume = volume;
  bar.wave_speed = std::sqrt(E / params.density);
  bar.dt = dt;
  bar.bond.i = std::move(bi);
  bar.bond.j = std::move(bj);
  bar.bond.length = std::move(bond_length);
  bar.bond.overlap = std::move(overlap);
  bar.bond.k = std::move(k_bond);
  bar.bond.energy_coef = std::move(energy_coef);
  bar.bond.s_elastic = std::move(s_elastic);
  bar.bond.s_break = std::move(s_break);
  bar.bond.can_break = std::move(can_break);
  bar.bond.count = num_bonds;
  bar.mean_s_break = mean_s_break;
  bar.strength_pt = strength_pt;
  bar.toughness_pt = toughness_pt;

  return bar;
}