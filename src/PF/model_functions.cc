#include "model_functions.hh"
#include "diagnostic_writer.hh"
#include "generate_model.hh"
#include "phasefield_fragments.hh"
#include <aka_common.hh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mesh.hh>
#include <node_synchronizer.hh>
#include <non_linear_solver_tao.hh>
#include <solver_vector_petsc.hh>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
using namespace akantu;

// -------------------------------------------------------------------------- //
// Read the simulation settings already registered in Akantu's user parser.
PhaseFieldParameters readSimulationParameters() {
  // Access the parsed entries in the simulation input file.
  const auto& user = getUserParser();
  PhaseFieldParameters params;

  // Geometry and imposed tensile loading.
  params.bar_length = user.getParameterValue<Real>("bar_length");
  params.number_elements = user.getParameterValue<UInt>("number_elements");
  params.strain_rate = user.getParameterValue<Real>("strain_rate");
  params.displacement = user.getParameterValue<Real>("displacement");
  params.increment_displacement =
      user.getParameterValue<bool>("increment_displacement");

  // Damage threshold and time-integration controls.
  params.damage_limit = user.getParameterValue<Real>("damage_limit");
  params.time_step_factor = user.getParameterValue<Real>("time_step_factor");

  // Frequency and destinations of diagnostic outputs.
  params.dump_freq = user.getParameterValue<UInt>("dump_freq");
  params.output_dir = user.getParameterValue<std::string>("output_dir");
  params.diagnostics_file =
      user.getParameterValue<std::string>("diagnostics_file");
  params.fragment_file = user.getParameterValue<std::string>("fragment_file");

  // Read the convergence and termination settings.
  params.phase_energy_tolerance =
      user.getParameterValue<Real>("phase_energy_tolerance");
  params.stable_steps = user.getParameterValue<UInt>("stable_steps");
  params.max_time = user.getParameterValue<Real>("max_time");
  params.enable_early_stopping =
      user.getParameterValue<bool>("enable_early_stopping");
  return params;
}

// -------------------------------------------------------------------------- //
// Collect simulation diagnostics and write one output snapshot.
// Reactions exerted by the supports on the bar. For prescribed x-motion,
// work is the reaction multiplied by the imposed end displacement increment.
// These local sums are valid for the current one-MPI-rank PF quick test;
// distributed meshes would require an MPI reduction across ranks.
static std::pair<Real, Real> computeBoundaryReactionsForWork(
    SolidMechanicsModel & solid) {
  auto & mesh = solid.getMesh();
  const auto & internal_force = solid.getInternalForce();
  const auto & left_nodes =
      mesh.getElementGroup("left").getNodeGroup().getNodes();
  const auto & right_nodes =
      mesh.getElementGroup("right").getNodeGroup().getNodes();
  Real left = 0.;
  Real right = 0.;
  for (auto node : left_nodes) {
    left -= internal_force(node, 0);
  }
  for (auto node : right_nodes) {
    right -= internal_force(node, 0);
  }
  return {left, right};
}

void writeSimulationDump(CouplerSolidPhaseField& model,
                         const PhaseFieldParameters& params,
                         Int step,
                         Real time,
                         Real dt,
                         Real E_tot_0,
                         Real boundary_work) {
  // Access the solid mechanics and phase-field submodels.
  auto& solid = model.getSolidMechanicsModel();
  auto& phase = model.getPhaseFieldModel();
  auto& mesh = solid.getMesh();
  // Build paths for the global diagnostic and fragment files.
  const std::string diagnostics_file =
      params.output_dir + "/" + params.diagnostics_file;
  const std::string fragments_file =
      params.output_dir + "/" + params.fragment_file;
  // Energies

  // Retrieve the elastic, kinetic and phase-field energies from Akantu.
  const Real E_pot = solid.getEnergy("potential");
  const Real E_kin = solid.getEnergy("kinetic");
  std::cerr << "[PF] BEFORE initial phase energy" << std::endl;
  const Real E_phase = phase.getEnergy();
  std::cerr << "[PF] AFTER initial phase energy" << std::endl;

  // Sum the energy contributions used in the diagnostic balance.
  const Real E_tot = E_pot + E_kin + E_phase;

  // Compare the energy change with the external work reported by Akantu.
  // Akantu reports zero work for imposed Dirichlet increments in this run.
  // Add the independently accumulated boundary reaction work.
  const Real W_ext = solid.getEnergy("external_work") + boundary_work;
  const Real balance_error = W_ext - (E_tot - E_tot_0);

  // Global displacement and strain
  // Compute the nominal extension and strain from the prescribed strain rate.
  const Real displacement = params.strain_rate * params.bar_length * time;
  const Real strain = displacement / params.bar_length;

  // Fragmentation analysis
  // Identify connected fragments using the chosen damage threshold.
  PhaseFieldFragmentManager fragment_data(
      phase, params.damage_limit, "fragments");
  const Int n_fragments = fragment_data.countFragments1D();
  const auto fragment_sizes = fragment_data.computeFragmentSizes1D();

  // Stop if the fragment counter and size calculator disagree.
  if (static_cast<Int>(fragment_sizes.size()) != n_fragments) {
    throw std::runtime_error(
        "1D fragment count and fragment-size vector are inconsistent.");
  }

  // Obtain nodal coordinates, lumped masses and velocities for fragment
  // statistics.
  const auto& coordinates = mesh.getNodes();
  const auto& mass = solid.getMass();
  const auto& velocity = solid.getVelocity();
  std::vector<FragmentRecord> fragments;
  fragments.reserve(n_fragments);
  Real mean_fragment_size = 0.0;
  Real min_fragment_size = 0.0;
  Real max_fragment_size = 0.0;

  // Initialise size extrema only when at least one fragment exists.
  if (n_fragments > 0) {
    min_fragment_size = fragment_sizes[0];
    max_fragment_size = fragment_sizes[0];
  }
  // Find the left edge of the reference mesh.
  Real bar_left = std::numeric_limits<Real>::max();
  for (Int node = 0; node < mesh.getNbNodes(); ++node) {
    bar_left = std::min(bar_left, coordinates(node, 0));
  }
  // Reconstruct each fragment interval by accumulating the reported sizes.
  Real fragment_left = bar_left;
  for (Int i = 0; i < n_fragments; ++i) {
    const Real fragment_size = fragment_sizes[i];
    const Real fragment_right = fragment_left + fragment_size;

    // Accumulate nodal mass and mass-weighted position and velocity.
    Real fragment_mass = 0.0;
    Real weighted_centre = 0.0;
    Real weighted_velocity = 0.0;
    for (Int node = 0; node < mesh.getNbNodes(); ++node) {
      const Real x = coordinates(node, 0);
      bool belongs_to_fragment = false;

      // Use half-open intervals except for the last fragment, which includes
      // its right edge.
      if (i == n_fragments - 1) {
        belongs_to_fragment = x >= fragment_left && x <= fragment_right;
      } else {
        belongs_to_fragment = x >= fragment_left && x < fragment_right;
      }
      if (!belongs_to_fragment) {
        continue;
      }
      const Real node_mass = mass(node, 0);
      fragment_mass += node_mass;
      weighted_centre += node_mass * x;
      weighted_velocity += node_mass * velocity(node, 0);
    }

    // Use the geometric midpoint if the fragment contains no positive nodal
    // mass.
    Real fragment_centre = 0.5 * (fragment_left + fragment_right);
    Real fragment_velocity = 0.0;
    if (fragment_mass > 0.0) {
      fragment_centre = weighted_centre / fragment_mass;
      fragment_velocity = weighted_velocity / fragment_mass;
    }

    // Store the size, mass, mass centre and mean velocity of this fragment.
    FragmentRecord fragment{};
    fragment.fragment_id = static_cast<std::size_t>(i);
    fragment.size = fragment_size;
    fragment.mass = fragment_mass;
    fragment.centre = fragment_centre;
    fragment.mean_velocity = fragment_velocity;
    fragments.push_back(fragment);
    mean_fragment_size += fragment_size;
    min_fragment_size = std::min(min_fragment_size, fragment_size);
    max_fragment_size = std::max(max_fragment_size, fragment_size);
    fragment_left = fragment_right;
  }

  // Divide the accumulated fragment lengths by the final fragment count.
  if (n_fragments > 0) {
    mean_fragment_size /= static_cast<Real>(n_fragments);
  }

  // Momentum
  // Compute the total nodal linear momentum in the x-direction.
  Real momentum = 0.0;
  for (Int node = 0; node < mesh.getNbNodes(); ++node) {
    momentum += mass(node, 0) * velocity(node, 0);
  }

  // Stress and strain
  // Access stress and displacement-gradient values stored for material index 0.
  const auto& bulk_material = solid.getMaterial(0);
  const auto& stress = bulk_material.getStress(_triangle_3);
  const auto& grad_u = bulk_material.getGradU(_triangle_3);
  const auto& element_filter = bulk_material.getElementFilter(_triangle_3);

  // Determine the coordinates of the material integration points.
  Array<Real> quadrature_coordinates(0, mesh.getSpatialDimension());
  solid.getFEEngine().computeIntegrationPointsCoordinates(
      quadrature_coordinates, _triangle_3, _not_ghost, element_filter);
  std::vector<MaterialFieldRecord> material_fields;
  material_fields.reserve(stress.size());

  // Prepare arithmetic averages and maximum values over integration points.
  Real average_stress = 0.0;
  Real max_stress = std::numeric_limits<Real>::lowest();
  Real average_strain = 0.0;
  Real max_strain = std::numeric_limits<Real>::lowest();

  // Extract the xx stress and displacement-gradient components at each point.
  for (Int q = 0; q < stress.size(); ++q) {
    const Real stress_xx = stress(q, 0);
    const Real strain_xx = grad_u(q, 0);
    MaterialFieldRecord field{};
    field.x = quadrature_coordinates(q, 0);
    field.strain = strain_xx;
    field.stress = stress_xx;
    material_fields.push_back(field);
    average_stress += stress_xx;
    average_strain += strain_xx;
    if (stress_xx > max_stress) {
      max_stress = stress_xx;
    }
    if (strain_xx > max_strain) {
      max_strain = strain_xx;
    }
  }

  // Convert sums into arithmetic (not volume-weighted) averages.
  if (stress.size() > 0) {
    average_stress /= static_cast<Real>(stress.size());
    average_strain /= static_cast<Real>(stress.size());
  } else {
    average_stress = 0.0;
    max_stress = 0.0;
    average_strain = 0.0;
    max_strain = 0.0;
  }

  // Nodal fields
  // Export the mechanical and damage fields at each mesh node.
  const auto& displacement_field = solid.getDisplacement();
  const auto& acceleration_field = solid.getAcceleration();
  const auto& damage_field = phase.getDamage();
  std::vector<NodalFieldRecord> nodal_fields;
  nodal_fields.reserve(mesh.getNbNodes());
  for (Int node = 0; node < mesh.getNbNodes(); ++node) {
    NodalFieldRecord field{};
    field.x = coordinates(node, 0);
    field.displacement = displacement_field(node, 0);
    field.velocity = velocity(node, 0);
    field.acceleration = acceleration_field(node, 0);
    field.damage = damage_field(node);
    nodal_fields.push_back(field);
  }

  // Boundary reactions
  // Estimate boundary reactions by summing the negative internal nodal forces.
  const auto& internal_force = solid.getInternalForce();
  const auto& nodes_left =
      mesh.getElementGroup("left").getNodeGroup().getNodes();
  const auto& nodes_right =
      mesh.getElementGroup("right").getNodeGroup().getNodes();
  Real reaction_left = 0.0;
  Real reaction_right = 0.0;
  for (auto node : nodes_left) {
    reaction_left -= internal_force(node, 0);
  }
  for (auto node : nodes_right) {
    reaction_right -= internal_force(node, 0);
  }

  // Field output files
  const std::string nodal_file =
      params.output_dir + "/fields/nodal_" + std::to_string(step) + ".out";
  const std::string material_file =
      params.output_dir + "/fields/material_" + std::to_string(step) + ".out";

  // Global diagnostics
  // Populate the record containing global diagnostics for this time step.
  GlobalDiagnostics data{};
  data.step = static_cast<std::size_t>(step);
  data.time = time;
  data.dt = dt;
  data.displacement = displacement;
  data.strain = strain;
  data.reaction_left = reaction_left;
  data.reaction_right = reaction_right;
  data.kinetic_energy = E_kin;
  data.elastic_energy = E_pot;

  // Cohesive and contact energies are not computed separately here.
  data.reversible_cohesive_energy = 0.0;
  data.fracture_energy = E_phase;
  data.contact_energy = 0.0;
  data.external_work = W_ext;
  data.total_energy = E_tot;
  data.energy_error = balance_error;
  data.num_fragments = static_cast<std::size_t>(n_fragments);
  data.mean_fragment_size = mean_fragment_size;
  data.min_fragment_size = min_fragment_size;
  data.max_fragment_size = max_fragment_size;
  data.average_stress = average_stress;
  data.max_stress = max_stress;
  data.average_strain = average_strain;
  data.max_strain = max_strain;
  data.momentum = momentum;

  // Write output
  // Append global and fragment data and write the field snapshots.
  writeDiagnostics(diagnostics_file, data);
  writeFragments(fragments_file, time, fragments);
  writeNodalFieldSnapshot(nodal_file, nodal_fields);
  writeMaterialFieldSnapshot(material_file, material_fields);

  // Export the phase-field state using Akantu's dumper.
  phase.dump("phase_field");
}

// -------------------------------------------------------------------------- //
// Integrate the coupled system until the time limit or fragment-count
// convergence.
void runSimulation(CouplerSolidPhaseField& model,
                   const PhaseFieldParameters& params) {
  // Start wall-clock timing for the whole run.
  const auto wall_start = std::chrono::steady_clock::now();

  // Identify this MPI process.
  const auto& comm = Communicator::getStaticCommunicator();
  const Int prank = comm.whoAmI();
  auto& solid = model.getSolidMechanicsModel();
  auto& phase = model.getPhaseFieldModel();

  // Access PETSc vectors and TAO, which handle phase-field damage constraints.
  auto& DOFManager = aka::as_type<DOFManagerPETSc>(phase.getDOFManager());
  auto& tao_solver =
      aka::as_type<NonLinearSolverTAO>(phase.getNonLinearSolver());

  // Scale Akantu's stable explicit time step by the user-defined factor.
  const Real dt = solid.getStableTimeStep() * params.time_step_factor;
  solid.setTimeStep(dt);

  // Impose the initial velocity gradient corresponding to uniform expansion.
  applyInitialVelocity(solid, params.strain_rate);

  // Initial energy after imposing the initial velocity field
  const Real E_pot_0 = solid.getEnergy("potential");
  const Real E_kin_0 = solid.getEnergy("kinetic");
  const Real E_phase_0 = phase.getEnergy();

  // Use the energy after velocity initialisation as the reference energy.
  const Real E_tot_0 = E_pot_0 + E_kin_0 + E_phase_0;
  // Work injected by moving Dirichlet boundaries, integrated each step.
  Real boundary_work = 0.;
  Real reaction_left_previous = 0.;
  Real reaction_right_previous = 0.;
  if (params.increment_displacement) {
    // Obtain the reaction at the initial state before the first increment.
    solid.assembleInternalForces();
    const auto reactions = computeBoundaryReactionsForWork(solid);
    reaction_left_previous = reactions.first;
    reaction_right_previous = reactions.second;
  }

  // Phase-field bounds
  // Initialise the allowable phase-field solver interval to [0, 1].
  SolverVectorPETSc lower_bound(DOFManager, "lower_bound");
  lower_bound.resize();
  lower_bound.set(0.);
  SolverVectorPETSc upper_bound(DOFManager, "upper_bound");
  upper_bound.resize();
  upper_bound.set(1.);
  tao_solver.setBounds(lower_bound, upper_bound);

  // Only rank zero produces console and summary output.
  if (prank == 0) {
    std::cout << "Time step: " << dt << "\n";
    std::cout << "Strain rate: " << params.strain_rate << "\n";
  }

  // Safety checks
  // Reject zero frequencies before using them in modulo operations.
  if (params.dump_freq == 0) {
    throw std::runtime_error("dump_freq must be greater than zero.");
  }
  if (params.stable_steps == 0) {
    throw std::runtime_error("stable_steps must be greater than zero.");
  }

  // Output files
  const std::string diagnostics_file =
      params.output_dir + "/" + params.diagnostics_file;
  const std::string fragments_file =
      params.output_dir + "/" + params.fragment_file;
  std::cerr << "[PF][rank " << prank << "] BEFORE output initialisation"
            << std::endl;
  if (prank == 0) {
    std::filesystem::create_directories(params.output_dir);
    std::filesystem::create_directories(params.output_dir + "/fields");
    initialiseDiagnostics(diagnostics_file);
    initialiseFragments(fragments_file);
  }
  std::cerr << "[PF][rank " << prank << "] AFTER output initialisation"
            << std::endl;

  // Fragment-count convergence
  // Track consecutive checks at which the number of fragments is unchanged.
  Int previous_nb_fragments = -1;
  UInt stable_fragment_checks = 0;
  const UInt check_frequency = 1000;
  const UInt required_stable_checks = params.stable_steps;

  // Simulation variables
  // Simulation time, step index and accumulated solver time.
  Real time = 0.0;
  Int step = 0;
  double simulation_wall_time = 0.0;

  // Obtain the phase-field degrees of freedom used to update solver bounds.
  auto& dof_damage = DOFManager.getDOFs("damage");

  // Time integration
  std::string stopping_reason;

  // Advance while the time limit has not been reached and stopping is not
  // triggered.
  while (time < params.max_time &&
         (!params.enable_early_stopping ||
          stable_fragment_checks < required_stable_checks)) {
    const auto step_start = std::chrono::steady_clock::now();

    // Split the extension for this step equally between the two bar ends.
    const Real current_du = 0.5 * params.bar_length * params.strain_rate * dt;
    solid.setTimeStep(dt);

    // Prescribe opposite displacement increments on the right and left
    // boundaries.
    if (params.increment_displacement) {
      solid.applyBC(BC::Dirichlet::IncrementValue(current_du, _x), "right");
      solid.applyBC(BC::Dirichlet::IncrementValue(-current_du, _x), "left");
    }
    if (step < 3) {
      std::cerr << "[PF][rank " << prank
                << "] BEFORE model.solve(), step=" << step << std::endl;
    }

    // Advance solid dynamics explicitly and solve the phase-field problem
    // statically.
    model.solve("explicit_lumped", "static");
    if (params.increment_displacement) {
      // Trapezoidal work: sum R_x * prescribed displacement increment
      // over both ends. The left increment is -current_du.
      const auto reactions = computeBoundaryReactionsForWork(solid);
      boundary_work +=
          0.5 * (reaction_left_previous + reactions.first) * (-current_du)
          + 0.5 * (reaction_right_previous + reactions.second) * current_du;
      reaction_left_previous = reactions.first;
      reaction_right_previous = reactions.second;
    }
    if (step < 3) {
      std::cerr << "[PF][rank " << prank
                << "] AFTER model.solve(), step=" << step << std::endl;
    }

    // Update phase-field bounds:
    // 0 <= delta_d <= 1 - d
    lower_bound.set(0.);
    upper_bound.set(1.);

    // Subtract the current damage-related DOFs from the unit upper bound.
    DOFManager.assembleToGlobalArray("damage", dof_damage, upper_bound, -1.);
    tao_solver.setBounds(lower_bound, upper_bound);
    time += dt;
    ++step;

    // Check whether the fragment count has stabilised
    // Assess fragment-count convergence every fixed number of time steps.
    if (step % check_frequency == 0) {
      PhaseFieldFragmentManager fragment_count(
          phase, params.damage_limit, "check");
      const Int nb_fragments = fragment_count.countFragments1D();

      // Count a stable check only if the fragment number is unchanged and
      // exceeds one.
      if (nb_fragments == previous_nb_fragments && nb_fragments > 1) {
        ++stable_fragment_checks;
      } else {
        stable_fragment_checks = 0;
      }
      previous_nb_fragments = nb_fragments;
      if (prank == 0) {
        std::cout << "Step: " << step << " -- fragments = " << nb_fragments
                  << " -- stable checks = " << stable_fragment_checks << "/"
                  << required_stable_checks << "\n";
      }
    }

    // Accumulate the elapsed time spent inside the integration loop.
    const auto step_end = std::chrono::steady_clock::now();
    simulation_wall_time +=
        std::chrono::duration<double>(step_end - step_start).count();

    // Periodic diagnostics
    // Write periodic diagnostics from the root MPI rank.
    if (step % params.dump_freq == 0 && prank == 0) {
      writeSimulationDump(model, params, step, time, dt, E_tot_0, boundary_work);
    }
  }

  // Record whether stopping was caused by convergence or by the time limit.
  if (stable_fragment_checks >= required_stable_checks) {
    stopping_reason = "fragment_count_converged";
  } else {
    stopping_reason = "maximum_time_reached";
  }
  if (prank == 0) {
    if (stopping_reason == "fragment_count_converged") {
      std::cout << "Fragment count stable for " << required_stable_checks
                << " consecutive checks.\n";
    } else {
      std::cout << "Maximum simulation time reached.\n";
    }
    std::cout << "Final time: " << time << "\n";

    // Final fragment count
    // Count the fragments in the final phase-field state.
    PhaseFieldFragmentManager final_fragments(
        phase, params.damage_limit, "final_fragments");
    const Int n_fragments = final_fragments.countFragments1D();

    // Final energy balance
    // Evaluate the final energy balance against the initial energy reference.
    const Real E_pot_final = solid.getEnergy("potential");
    const Real E_kin_final = solid.getEnergy("kinetic");
    const Real E_phase_final = phase.getEnergy();
    const Real E_tot_final = E_pot_final + E_kin_final + E_phase_final;
    const Real W_ext_final = solid.getEnergy("external_work") + boundary_work;
    const Real final_energy_error = W_ext_final - (E_tot_final - E_tot_0);
  if (prank == 0) {
    std::cout << "Boundary displacement work: " << boundary_work << " J\n";
    std::cout << "Recorded total external work: " << W_ext_final << " J\n";
  }

    // Finish wall-clock timing.
    const auto wall_end = std::chrono::steady_clock::now();
    const double wall_time =
        std::chrono::duration<double>(wall_end - wall_start).count();

    // Run summary
    if (prank == 0) {
      // Write the final run statistics and stopping reason.
      const std::string summary_file = params.output_dir + "/summary.out";
      RunSummary summary{};
      summary.physical_time = time;
      summary.wall_time = wall_time;
      summary.simulation_wall_time = simulation_wall_time;
      summary.steps = static_cast<std::size_t>(step);
      summary.num_fragments = static_cast<std::size_t>(n_fragments);
      summary.energy_error = final_energy_error;
      summary.stopping_reason = stopping_reason;
      writeRunSummary(summary_file, summary);
      std::cout << "Number of fragments: " << n_fragments << "\n";
    }
  }
}
