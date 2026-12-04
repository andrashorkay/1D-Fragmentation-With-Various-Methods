#include <aka_common.hh>
#include <mesh.hh>

#include "coupler_solid_phasefield.hh"
#include "generate_mesh.hh"
#include "generate_model.hh"
#include "material_field.hh"
#include "material_field_setup.hh"
#include "model_functions.hh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

using namespace akantu;

// -------------------------------------------------------------------------- //
// Assign each triangular element to one of the spatial material zones.
void assignPhaseFieldZones(Mesh& mesh, Real length, UInt number_zones) {
  // Coordinates of all mesh nodes.
  const auto& nodes = mesh.getNodes();

  // Process both locally owned and ghost elements (relevant for MPI).
  for (const auto ghost_type : {_not_ghost, _ghost}) {
    const Int nb_elements = mesh.getNbElement(_triangle_3, ghost_type);

    if (nb_elements == 0)
      continue;

    // Each triangle is defined by the indices of its three nodes.
    const auto& connectivity = mesh.getConnectivity(_triangle_3, ghost_type);

    // Access the element labels used to select material definitions.
    auto& names = mesh.getDataPointer<std::string>(
        "physical_names", _triangle_3, ghost_type);

    for (Int el = 0; el < nb_elements; ++el) {
      // Calculate the x-coordinate of the triangle's centre.
      const Real x =
          (nodes(connectivity(el, 0), 0) + nodes(connectivity(el, 1), 0) +
           nodes(connectivity(el, 2), 0)) /
          3.0;

      // Convert the position from [-L/2, L/2] to [0, 1].
      const Real fraction = (x + 0.5 * length) / length;

      // Determine which of the equally spaced material zones contains it.
      const Int zone =
          std::clamp(static_cast<Int>(std::floor(fraction * number_zones)),
                     Int{0},
                     static_cast<Int>(number_zones - 1));

      // Construct the material label, e.g. "pf_zone_000042".
      std::ostringstream name;

      name << "pf_zone_" << std::setw(6) << std::setfill('0') << zone;

      // Store the zone label directly in the mesh's physical_names data.
      names(el) = name.str();
    }
  }
}

// -------------------------------------------------------------------------- //
int main(int argc, char* argv[]) {
  // Load the spatially varying strength and toughness used by the models.
  std::cerr << "[PF] BEFORE MaterialField::load()" << std::endl;

  const MaterialField material_field =
      MaterialField::load("../src/common/material_field.dat");

  std::cerr << "[PF] AFTER MaterialField::load()" << std::endl;

  // Generate an Akantu material file with the heterogeneous PF parameters.
  std::cerr << "[PF] BEFORE prepareMaterialInput()" << std::endl;

  const std::string material_input =
      pf_setup::prepareMaterialInput("../src/PF/material.dat", material_field);
  std::filesystem::copy_file(material_input,
                             "../src/PF/material_generated.dat",
                             std::filesystem::copy_options::overwrite_existing);

  std::cerr << "[PF] AFTER prepareMaterialInput()" << std::endl;

  // Initialise Akantu using the generated material file.
  // This also initialises the required MPI environment.
  std::cerr << "[PF] BEFORE Akantu initialize()" << std::endl;

  initialize(material_input, argc, argv);

  // Identify the MPI rank; rank 0 handles most informational output.
  const auto& comm = Communicator::getStaticCommunicator();
  const Int prank = comm.whoAmI();

  if (prank == 0) {
    std::cerr << "[PF] AFTER Akantu initialize()" << std::endl;
  }

  // Read geometry, loading, time integration and stopping parameters.
  if (prank == 0) {
    std::cerr << "[PF] BEFORE readSimulationParameters()" << std::endl;
  }

  const PhaseFieldParameters params = readSimulationParameters();

  if (prank == 0) {
    std::cerr << "[PF] AFTER readSimulationParameters()" << std::endl;
  }

  // Read the environment variables controlling material zoning and l0.
  const char* zones_env = std::getenv("PF_MATERIAL_ZONES");
  const char* l0_env = std::getenv("PF_L0_SCALE");

  // Determine the actual number of zones, independently of mesh resolution.
  const auto number_zones =
      pf_setup::numberMaterialZones(params.number_elements);

  if (prank == 0) {
    std::cerr << "\n"
              << "========== PF CONFIGURATION ==========\n"
              << "Number of mesh elements: " << params.number_elements << "\n"
              << "PF_MATERIAL_ZONES: " << (zones_env ? zones_env : "NOT SET")
              << "\n"
              << "Actual material zones: " << number_zones << "\n"
              << "PF_L0_SCALE: " << (l0_env ? l0_env : "NOT SET") << "\n"
              << "Strain rate: " << params.strain_rate << " 1/s\n"
              << "Maximum time: " << params.max_time << " s\n"
              << "Material input: " << material_input << "\n"
              << "======================================\n"
              << std::endl;

    // Warn when the executable falls back to its default configuration.
    if (!zones_env) {
      std::cerr << "[PF WARNING] PF_MATERIAL_ZONES is not set. "
                << "The code will use one material zone per mesh element."
                << std::endl;
    }

    if (!l0_env) {
      std::cerr << "[PF WARNING] PF_L0_SCALE is not set. "
                << "The default multiplier is 1.0." << std::endl;
    }
  }

  // Create a thin 2D mesh representing the nominally 1D bar.
  Mesh mesh(2);

  const Real x0 = -0.5 * params.bar_length;
  const Real xf = 0.5 * params.bar_length;

  // Generate the mesh on rank 0.
  if (prank == 0) {
    std::cerr << "[PF] BEFORE generateMesh()" << std::endl;

    generateMesh(mesh, params.bar_length, x0, xf, params.number_elements);

    std::cerr << "[PF] AFTER generateMesh()" << std::endl;
  }

  // Distribute the mesh among MPI ranks.
  // The call remains valid when running with a single rank.
  if (prank == 0) {
    std::cerr << "[PF] BEFORE mesh.distribute()" << std::endl;
  }

  mesh.distribute();

  if (prank == 0) {
    std::cerr << "[PF] AFTER mesh.distribute()" << std::endl;
  }

  // Label each triangle according to its position along the bar.
  if (prank == 0) {
    std::cerr << "[PF] BEFORE assignPhaseFieldZones()" << std::endl;
  }

  assignPhaseFieldZones(
      mesh, params.bar_length, static_cast<UInt>(number_zones));

  if (prank == 0) {
    std::cerr << "[PF] AFTER assignPhaseFieldZones()" << std::endl;
  }

  // Create a coupled model containing solid mechanics and phase field.
  if (prank == 0) {
    std::cerr << "[PF] BEFORE CouplerSolidPhaseField()" << std::endl;
  }

  CouplerSolidPhaseField model(mesh);

  if (prank == 0) {
    std::cerr << "[PF] AFTER CouplerSolidPhaseField()" << std::endl;
  }

  // Initialise materials, degrees of freedom and numerical solvers.
  if (prank == 0) {
    std::cerr << "[PF] BEFORE initialiseModel()" << std::endl;
  }

  initialiseModel(model, params);

  if (prank == 0) {
    std::cerr << "[PF] AFTER initialiseModel()" << std::endl;
  }

  // Perform the coupled time integration and write simulation results.
  if (prank == 0) {
    std::cerr << "[PF] BEFORE runSimulation()" << std::endl;
  }

  runSimulation(model, params);

  if (prank == 0) {
    std::cerr << "[PF] AFTER runSimulation()" << std::endl;
  }

  // Release Akantu resources and finalise MPI.
  if (prank == 0) {
    std::cerr << "[PF] BEFORE finalize()" << std::endl;
  }

  finalize();

  // Remove the temporary generated material configuration.
  std::filesystem::remove(material_input);

  return EXIT_SUCCESS;
}