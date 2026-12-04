#pragma once

#include "material_field.hh"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace pf_setup {

// -------------------------------------------------------------------------- //
// Read an entire text file into a string.
inline std::string readFile(const std::string& filename) {
  std::ifstream file(filename);

  if (!file)
    throw std::runtime_error("Cannot open " + filename);

  return {std::istreambuf_iterator<char>(file),
          std::istreambuf_iterator<char>()};
}

// -------------------------------------------------------------------------- //
// Store the location and contents of a section in a material file.
struct Section {
  std::size_t begin;
  std::size_t end;
  std::string contents;
};

// -------------------------------------------------------------------------- //
// Find a section such as "model phase_field_model [...]".
// Bracket depth allows the section to contain nested material definitions.
inline Section findSection(const std::string& text,
                           const std::string& heading) {
  const auto begin = text.find(heading);

  if (begin == std::string::npos)
    throw std::runtime_error("Missing section: " + heading);

  const auto open = text.find('[', begin + heading.size());

  if (open == std::string::npos)
    throw std::runtime_error("Missing opening bracket");

  int depth = 0;

  // Find the closing bracket corresponding to the opening bracket.
  for (std::size_t i = open; i < text.size(); ++i) {
    if (text[i] == '[')
      ++depth;

    if (text[i] == ']' && --depth == 0) {
      return {begin, i + 1, text.substr(open + 1, i - open - 1)};
    }
  }

  throw std::runtime_error("Unclosed section: " + heading);
}

// -------------------------------------------------------------------------- //
// Remove whitespace at the beginning and end of a string.
inline std::string trim(const std::string& text) {
  const auto first = text.find_first_not_of(" \t\r\n");

  if (first == std::string::npos)
    return "";

  const auto last = text.find_last_not_of(" \t\r\n");

  return text.substr(first, last - first + 1);
}

// -------------------------------------------------------------------------- //
// Extract a parameter value from a section, for example E or l0.
inline std::string getValue(const std::string& body, const std::string& key) {
  std::istringstream stream(body);
  std::string line;

  // Search for a line whose parameter name matches the requested key.
  while (std::getline(stream, line)) {
    const auto eq = line.find('=');

    if (eq != std::string::npos && trim(line.substr(0, eq)) == key) {
      return trim(line.substr(eq + 1));
    }
  }

  throw std::runtime_error("Missing parameter: " + key);
}

// -------------------------------------------------------------------------- //
// Replace an existing parameter value while preserving the other lines.
inline std::string setValue(const std::string& body,
                            const std::string& key,
                            const std::string& value) {
  std::istringstream stream(body);
  std::ostringstream out;
  std::string line;
  bool found = false;

  while (std::getline(stream, line)) {
    const auto eq = line.find('=');

    if (eq != std::string::npos && trim(line.substr(0, eq)) == key) {
      // Keep the original parameter name and replace only its value.
      out << line.substr(0, eq + 1) << ' ' << value << '\n';

      found = true;
    } else {
      out << line << '\n';
    }
  }

  if (!found)
    throw std::runtime_error("Missing parameter: " + key);

  return out.str();
}

// -------------------------------------------------------------------------- //
// Determine how many spatial material zones to generate.
inline std::size_t numberMaterialZones(std::size_t mesh_elements) {
  const char* raw = std::getenv("PF_MATERIAL_ZONES");

  // Without an environment variable, use one zone per mesh element.
  if (!raw)
    return mesh_elements;

  const std::string value(raw);
  std::size_t consumed = 0;

  const auto zones = std::stoul(value, &consumed);

  // Reject invalid values or more zones than longitudinal mesh elements.
  if (consumed != value.size() || zones == 0 || zones > mesh_elements) {
    throw std::runtime_error("Invalid PF_MATERIAL_ZONES");
  }

  return zones;
}

// -------------------------------------------------------------------------- //
// Generate a new Akantu material file containing heterogeneous PF materials.
inline std::string prepareMaterialInput(const std::string& source,
                                        const MaterialField& field) {
  // Read the original material.dat template.
  const auto text = readFile(source);

  // Locate the complete phase-field model section.
  const auto phase_section = findSection(text, "model phase_field_model");

  // Extract the original AT1 phase-field material as a template.
  const auto phase_law =
      findSection(phase_section.contents, "phasefield linear no_split");

  // Extract the solid material and user parameters.
  const auto solid = findSection(text, "material phasefield no_split");
  const auto user = findSection(text, "user parameters");

  // Read material properties and geometry from the template.
  const double E = std::stod(getValue(solid.contents, "E"));
  const double pf_E = std::stod(getValue(phase_law.contents, "E"));

  const double L = std::stod(getValue(user.contents, "bar_length"));

  const auto N_mesh = std::stoul(getValue(user.contents, "number_elements"));

  const auto N = numberMaterialZones(N_mesh);

  // Check that the solid and PF moduli agree and the geometry is valid.
  if (E <= 0 || L <= 0 || N == 0 || std::abs(E - pf_E) > 1e-12 * E) {
    throw std::runtime_error("Inconsistent PF modulus or geometry");
  }

  // Begin constructing a replacement phase-field model section.
  std::ostringstream generated;
  generated << std::setprecision(17);

  generated << "model phase_field_model [\n";

  // Read the optional multiplier for the regularisation length l0.
  const char* raw = std::getenv("PF_L0_SCALE");

  const double l0_scale = raw ? std::stod(raw) : 1.0;

  if (!std::isfinite(l0_scale) || l0_scale <= 0.0) {
    throw std::runtime_error("Invalid PF_L0_SCALE");
  }

  // Generate one phase-field material definition for each spatial zone.
  for (std::size_t i = 0; i < N; ++i) {
    // Position of the centre of zone i along the bar.
    const double x = -L / 2 + (i + 0.5) * L / N;

    // Obtain the local strength and toughness from the common material field.
    // This ensures the same heterogeneity is sampled as in the CZM model.
    const double sigma = field.GetSigmac(x);
    const double gc = field.GetGc(x);

    // Verify that the sampled material properties are physically valid.
    if (sigma <= 0 || gc <= 0 || !std::isfinite(sigma) || !std::isfinite(gc)) {
      throw std::runtime_error("Invalid common material field");
    }

    // AT1 strength calibration:
    // sigma_c = sqrt(3 * E * Gc / (8 * l0)).
    // The scale factor modifies l0 and therefore the effective strength.
    const double l0 = l0_scale * 3. * E * gc / (8. * sigma * sigma);

    std::ostringstream name, length, toughness;

    // Generate the same zone labels used in main.cc.
    name << "pf_zone_" << std::setw(6) << std::setfill('0') << i;

    length << std::setprecision(17) << l0;
    toughness << std::setprecision(17) << gc;

    // Copy the original PF material, replacing its name, l0 and Gc.
    auto body = setValue(phase_law.contents, "name", name.str());

    body = setValue(body, "l0", length.str());
    body = setValue(body, "gc", toughness.str());

    // Append the new material definition to the generated model.
    generated << "  phasefield linear no_split [" << body << "  ]\n";
  }

  generated << "]";

  // Replace only the phase_field_model section in the original file.
  // The solid_mechanics_model and user parameters remain unchanged.
  const std::string new_input = text.substr(0, phase_section.begin) +
                                generated.str() +
                                text.substr(phase_section.end);

  // Create a temporary file with a process-specific name.
  const auto temporary_file =
      std::filesystem::temp_directory_path() /
      ("fragmentation_pf_" + std::to_string(::getpid()) + ".dat");

  std::ofstream output(temporary_file);

  if (!output)
    throw std::runtime_error("Cannot create PF material input file");

  // Write the generated configuration for Akantu to read.
  output << new_input;
  output.close();

  return temporary_file.string();
}

} // namespace pf_setup