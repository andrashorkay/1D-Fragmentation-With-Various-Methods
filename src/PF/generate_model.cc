#include "generate_model.hh"

#include <memory>
#include <non_linear_solver_tao.hh>
#include <solver_vector_petsc.hh>

using namespace akantu;

// -------------------------------------------------------------------------- //
// Initialise the axial velocity to impose a uniform strain rate.
// The bar expands symmetrically about x = 0.
void applyInitialVelocity(SolidMechanicsModel& solid, Real strain_rate) {
  auto& velocities = solid.getVelocity();
  const auto& positions = solid.getMesh().getNodes();

  for (Int n = 0; n < solid.getMesh().getNbNodes(); ++n) {
    velocities(n, 0) = strain_rate * positions(n, 0);
  }
}

// -------------------------------------------------------------------------- //
// Initialise a linear displacement profile along the bar.
void applyInitialDisplacement(SolidMechanicsModel& solid,
                              Real displacement,
                              Real bar_length) {
  auto& u = solid.getDisplacement();
  const auto& positions = solid.getMesh().getNodes();

  for (Int n = 0; n < solid.getMesh().getNbNodes(); ++n) {
    u(n, 0) = 2. * displacement * positions(n, 0) / bar_length;
  }

  // Fix the end displacements to +displacement and -displacement.
  solid.applyBC(BC::Dirichlet::FixedValue(displacement, _x), "right");
  solid.applyBC(BC::Dirichlet::FixedValue(-displacement, _x), "left");
}

// Initialise the solid and phase-field models and their numerical solvers.
void initialiseModel(CouplerSolidPhaseField& model,
                     const PhaseFieldParameters& params) {
  // Access the two submodels managed by the coupled model.
  auto& solid = model.getSolidMechanicsModel();
  auto& phase = model.getPhaseFieldModel();

  // Initialise the solid with a static solver.
  // This is used to establish equilibrium if an initial displacement is
  // imposed.
  solid.initFull(_analysis_method = _static);

  auto& solver = solid.getNonLinearSolver("static");

  // Configure the static solver's convergence criteria.
  solver.set("max_iterations", 2000);
  solver.set("threshold", 1e-8);
  solver.set("convergence_type", SolveConvergenceCriteria::_solution);

  // Add an explicit lumped-mass solver for the dynamic simulation.
  solid.initNewSolver(_explicit_lumped_mass);

  // Select phase-field materials using the mesh's physical_names labels.
  // These labels were assigned as pf_zone_XXXXXX in main.cc.
  auto selector = std::make_shared<MeshDataPhaseFieldSelector<std::string>>(
      "physical_names", phase);

  phase.setPhaseFieldSelector(selector);

  // Configure PETSc TAO to use the gradient projection conjugate gradient
  // method.
  PetscOptionsSetValue(NULL, "-tao_type", "gpcg");

  // Initialise the phase-field degrees of freedom using PETSc.
  phase.initDOFManager("petsc");

  // Initialise a static phase-field problem solved with PETSc TAO.
  // Damage is calculated through equilibrium/minimisation, not its own inertia.
  phase.initFull(_analysis_method = _static,
                 _solver_options = ModelSolverOptions{
                     .non_linear_solver_type = NonLinearSolverType::_petsc_tao,
                     .sparse_solver_type = SparseSolverType::_petsc});

  // Configure output filenames and select phase-field quantities to save.
  solid.setBaseNameToDumper("solid_mechanics_model", "phasefield_solid");
  phase.setBaseNameToDumper("phase_field", "phasefield_damage");
  phase.addDumpFieldToDumper("phase_field", "damage");
  phase.addDumpFieldToDumper("phase_field", "blocked_dofs");

  // Include MPI partition information when the mesh is distributed.
  if (model.getMesh().isDistributed()) {
    phase.addDumpFieldToDumper("phase_field", "partitions");
  }

  // Write the initial phase-field state.
  phase.dump("phase_field");

  // Prevent transverse displacement on the Yblocked node group.
  solid.applyBC(BC::Dirichlet::FixedValue(0., _y), "Yblocked");

  // Set the phase-field variable to zero at both ends of the bar.
  phase.applyBC(BC::Dirichlet::FixedValue(0., _x), "left");
  phase.applyBC(BC::Dirichlet::FixedValue(0., _x), "right");

  // Optionally impose an initial displacement and establish static equilibrium.
  if (params.increment_displacement) {
    applyInitialDisplacement(solid, params.displacement, params.bar_length);

    solid.solveStep("static");
  }
}