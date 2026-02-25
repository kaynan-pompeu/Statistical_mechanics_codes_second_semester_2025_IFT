#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Vec2 {
    double x = 0.0;
    double y = 0.0;

    Vec2 operator+(const Vec2 &v) const { return {x + v.x, y + v.y}; }
    Vec2 operator-(const Vec2 &v) const { return {x - v.x, y - v.y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
    Vec2 &operator+=(const Vec2 &v) {
        x += v.x;
        y += v.y;
        return *this;
    }
    double dot(const Vec2 &v) const { return x * v.x + y * v.y; }
    double normSq() const { return x * x + y * y; }
};

struct Particle {
    Vec2 pos;
    Vec2 vel;
    double mass = 1.0;
    double radius = 0.01;
};

struct MoleculeSpec {
    std::string molecule;
    int n = 0;
    double v_mean = 0.0; // kept for API compatibility
    double v_std = 1.0;  // interpreted as target speed scale
    std::string color = "black";
};

static void write_npy_header(std::ofstream &out, const std::string &descr, const std::vector<size_t> &shape) {
    std::ostringstream shape_stream;
    shape_stream << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_stream << shape[i];
        if (shape.size() == 1) {
            shape_stream << ",";
        } else if (i + 1 < shape.size()) {
            shape_stream << ", ";
        }
    }
    shape_stream << ")";

    std::ostringstream header_stream;
    header_stream << "{'descr': '" << descr
                  << "', 'fortran_order': False, 'shape': " << shape_stream.str() << ", }";
    std::string header = header_stream.str();

    const std::string magic = "\x93NUMPY";
    const uint8_t major = 1;
    const uint8_t minor = 0;
    const size_t preamble = magic.size() + 2 + 2;
    size_t header_len = header.size() + 1;
    size_t pad = (16 - ((preamble + header_len) % 16)) % 16;
    header.append(pad, ' ');
    header.push_back('\n');

    const uint16_t hlen = static_cast<uint16_t>(header.size());
    out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
    out.put(static_cast<char>(major));
    out.put(static_cast<char>(minor));
    out.put(static_cast<char>(hlen & 0xFF));
    out.put(static_cast<char>((hlen >> 8) & 0xFF));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
}

static void save_npy_f32_3d(const std::string &filename, const std::vector<float> &data,
                            size_t d0, size_t d1, size_t d2) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open file: " + filename);
    }
    write_npy_header(out, "<f4", {d0, d1, d2});
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
}

static void save_npy_f64_1d(const std::string &filename, const std::vector<double> &data) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open file: " + filename);
    }
    write_npy_header(out, "<f8", {data.size()});
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(double)));
}

static std::string shell_quote(const std::string &s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

class SimulationVerletLJ {
public:
    SimulationVerletLJ(std::string sim_name, double dt,
                       std::array<double, 2> dims, double p_radius,
                       std::string pos_distribution, std::string v_distribution,
                       double lj_sigma_, double lj_epsilon_, double lj_cutoff_,
                       double mass_value)
        : name(std::move(sim_name)),
          t_step(dt),
          box_dim(dims),
          particle_radius(p_radius),
          pos_dist(std::move(pos_distribution)),
          v_dist(std::move(v_distribution)),
          lj_sigma(lj_sigma_),
          lj_epsilon(lj_epsilon_),
          lj_cutoff(lj_cutoff_),
          default_mass(mass_value),
          rng(std::random_device{}()) {
        perimeter = 2.0 * (box_dim[0] + box_dim[1]);
        confinement_velocity = std::sqrt(2.0 * lj_epsilon / default_mass);
    }

    void add_molecules(const std::string &molecule, int n, double v_mean, double v_std,
                       const std::string &color = "black") {
        specs.push_back({molecule, n, v_mean, v_std, color});
        populate_from_spec(specs.back());
    }

    double run_simulation(double max_time, const std::string &data_prefix, int runs) {
        if (runs < 1) {
            throw std::invalid_argument("runs must be >= 1");
        }
        n_iters = static_cast<int>(std::floor(max_time / t_step));
        if (n_iters <= 0) {
            throw std::invalid_argument("max_time/t_step must produce at least 1 iteration");
        }
        if (specs.empty()) {
            throw std::runtime_error("No molecules configured. Call add_molecules first.");
        }

        std::cout << "Starting simulation: " << name << " | runs=" << runs
                  << " | v_conf=" << confinement_velocity << "\n";

        std::vector<double> avg_temp(n_iters, 0.0);
        std::vector<double> avg_pressure(n_iters, 0.0);
        std::vector<double> pooled_final_speed;
        std::vector<double> pooled_final_pos_x;
        std::vector<double> pooled_final_pos_y;
        std::vector<int> pooled_run_id;
        std::vector<float> first_run_coords;

        for (int run_idx = 0; run_idx < runs; ++run_idx) {
            wall_momentum = 0.0;
            wall_collisions = 0;
            reset_particles_from_specs();
            compute_forces();

            const size_t n_particles = particles.size();
            if (n_particles == 0) {
                throw std::runtime_error("Particle count is zero.");
            }

            std::vector<double> run_temp(n_iters, 0.0);
            std::vector<double> run_pressure(n_iters, 0.0);

            if (run_idx == 0) {
                first_run_coords.assign(n_particles * 2ULL * static_cast<size_t>(n_iters), 0.0f);
            }

            for (int i = 0; i < n_iters; ++i) {
                if (run_idx == 0) {
                    for (size_t p = 0; p < n_particles; ++p) {
                        const size_t base = p * 2ULL * static_cast<size_t>(n_iters);
                        first_run_coords[base + static_cast<size_t>(i)] =
                            static_cast<float>(particles[p].pos.x);
                        first_run_coords[base + static_cast<size_t>(n_iters) + static_cast<size_t>(i)] =
                            static_cast<float>(particles[p].pos.y);
                    }
                }

                run_temp[i] = get_temperature();
                const double total_time = (static_cast<double>(i) + 1.0) * t_step;
                run_pressure[i] = wall_momentum / (total_time * perimeter);

                if (i % 200 == 0) {
                    std::cout << "Run:" << std::setw(2) << std::setfill('0') << (run_idx + 1)
                              << "/" << std::setw(2) << runs << std::setfill(' ')
                              << " | Step:" << std::setw(4) << std::setfill('0') << i
                              << std::setfill(' ')
                              << " | T:" << std::scientific << std::setprecision(3) << run_temp[i]
                              << " | P:" << std::scientific << std::setprecision(3) << run_pressure[i]
                              << "\n";
                }

                update_positions();
            }

            for (int i = 0; i < n_iters; ++i) {
                avg_temp[i] += run_temp[i];
                avg_pressure[i] += run_pressure[i];
            }

            pooled_final_speed.reserve(pooled_final_speed.size() + n_particles);
            pooled_final_pos_x.reserve(pooled_final_pos_x.size() + n_particles);
            pooled_final_pos_y.reserve(pooled_final_pos_y.size() + n_particles);
            pooled_run_id.reserve(pooled_run_id.size() + n_particles);
            for (size_t p = 0; p < n_particles; ++p) {
                const double vx = particles[p].vel.x;
                const double vy = particles[p].vel.y;
                pooled_final_speed.push_back(std::sqrt(vx * vx + vy * vy));
                pooled_final_pos_x.push_back(particles[p].pos.x);
                pooled_final_pos_y.push_back(particles[p].pos.y);
                pooled_run_id.push_back(run_idx + 1);
            }
        }

        for (int i = 0; i < n_iters; ++i) {
            avg_temp[i] /= static_cast<double>(runs);
            avg_pressure[i] /= static_cast<double>(runs);
        }

        save_data(data_prefix, avg_temp, avg_pressure, pooled_final_speed, pooled_final_pos_x,
                  pooled_final_pos_y, pooled_run_id, first_run_coords, runs);
        return avg_pressure.back();
    }

    double get_confinement_velocity() const { return confinement_velocity; }

private:
    std::string name;
    double t_step = 1e-4;
    std::array<double, 2> box_dim{1.0, 1.0};
    double particle_radius = 0.01;
    std::string pos_dist = "uniform";
    std::string v_dist = "constant";
    double perimeter = 0.0;
    int n_iters = 0;

    double lj_sigma = 0.01;
    double lj_epsilon = 1.0;
    double lj_cutoff = 0.025;
    double default_mass = 1.0;
    double confinement_velocity = 0.0;

    std::vector<MoleculeSpec> specs;
    std::vector<Particle> particles;
    std::vector<Vec2> forces;

    double wall_momentum = 0.0;
    int wall_collisions = 0;

    std::mt19937_64 rng;

    void populate_from_spec(const MoleculeSpec &spec) {
        const auto positions = generate_initial_positions_nonoverlap(spec.n);
        const auto velocities = generate_initial_velocities(spec.n, spec.v_std);
        for (int i = 0; i < spec.n; ++i) {
            particles.push_back({positions[static_cast<size_t>(i)],
                                 velocities[static_cast<size_t>(i)],
                                 default_mass,
                                 particle_radius});
        }
        forces.assign(particles.size(), Vec2{});
    }

    void reset_particles_from_specs() {
        particles.clear();
        for (const auto &spec : specs) {
            populate_from_spec(spec);
        }
    }

    std::vector<Vec2> generate_initial_positions_nonoverlap(int n) {
        if (pos_dist != "uniform") {
            throw std::invalid_argument("Unsupported position distribution: " + pos_dist);
        }

        const double hx = box_dim[0] * 0.5;
        const double hy = box_dim[1] * 0.5;
        std::uniform_real_distribution<double> dist_x(-hx + particle_radius, hx - particle_radius);
        std::uniform_real_distribution<double> dist_y(-hy + particle_radius, hy - particle_radius);

        const double min_dist = std::max(2.0 * particle_radius, std::pow(2.0, 1.0 / 6.0) * lj_sigma);
        const double min_dist_sq = min_dist * min_dist;

        std::vector<Vec2> out;
        out.reserve(static_cast<size_t>(n));

        for (int i = 0; i < n; ++i) {
            bool placed = false;
            for (int tries = 0; tries < 8000; ++tries) {
                const Vec2 candidate{dist_x(rng), dist_y(rng)};
                bool ok = true;
                for (const auto &p : out) {
                    const Vec2 d = candidate - p;
                    if (d.normSq() < min_dist_sq) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    out.push_back(candidate);
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                throw std::runtime_error(
                    "Failed to place non-overlapping particles. Reduce N or enlarge box.");
            }
        }
        return out;
    }

    std::vector<Vec2> generate_initial_velocities(int n, double target_speed) {
        std::vector<Vec2> out(static_cast<size_t>(n));

        if (v_dist == "normal") {
            const double sigma = target_speed / std::sqrt(2.0); // v_rms ~= target_speed
            std::normal_distribution<double> dist(0.0, sigma);
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = {dist(rng), dist(rng)};
            }
        } else if (v_dist == "uniform") {
            const double a = std::sqrt(1.5) * target_speed; // rms in 2D ~= target_speed
            std::uniform_real_distribution<double> dist(-a, a);
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = {dist(rng), dist(rng)};
            }
        } else if (v_dist == "constant") {
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = {target_speed, 0.0};
            }
        } else {
            throw std::invalid_argument("Unsupported velocity distribution: " + v_dist);
        }

        return out;
    }

    void compute_forces() {
        const size_t n = particles.size();
        forces.assign(n, Vec2{});
        if (n < 2) {
            return;
        }

        const double cutoff_sq = lj_cutoff * lj_cutoff;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                const Vec2 rij = particles[i].pos - particles[j].pos;
                const double r2 = rij.normSq();
                if (r2 <= 1e-14 || r2 >= cutoff_sq) {
                    continue;
                }

                const double inv_r2 = 1.0 / r2;
                const double sig2_over_r2 = (lj_sigma * lj_sigma) * inv_r2;
                const double sig6 = sig2_over_r2 * sig2_over_r2 * sig2_over_r2;
                const double sig12 = sig6 * sig6;
                const double scalar = 24.0 * lj_epsilon * (2.0 * sig12 - sig6) * inv_r2;
                const Vec2 fij = rij * scalar;

                forces[i] += fij;
                forces[j] += fij * (-1.0);
            }
        }
    }

    void handle_wall_collisions(std::vector<Vec2> &v_half) {
        const double low_x = -box_dim[0] * 0.5 + particle_radius;
        const double high_x = box_dim[0] * 0.5 - particle_radius;
        const double low_y = -box_dim[1] * 0.5 + particle_radius;
        const double high_y = box_dim[1] * 0.5 - particle_radius;

        for (size_t i = 0; i < particles.size(); ++i) {
            auto &p = particles[i];

            if (p.pos.x > high_x) {
                if (v_half[i].x > 0.0) {
                    wall_momentum += 2.0 * p.mass * std::abs(v_half[i].x);
                    ++wall_collisions;
                    v_half[i].x *= -1.0;
                }
                p.pos.x = high_x;
            } else if (p.pos.x < low_x) {
                if (v_half[i].x < 0.0) {
                    wall_momentum += 2.0 * p.mass * std::abs(v_half[i].x);
                    ++wall_collisions;
                    v_half[i].x *= -1.0;
                }
                p.pos.x = low_x;
            }

            if (p.pos.y > high_y) {
                if (v_half[i].y > 0.0) {
                    wall_momentum += 2.0 * p.mass * std::abs(v_half[i].y);
                    ++wall_collisions;
                    v_half[i].y *= -1.0;
                }
                p.pos.y = high_y;
            } else if (p.pos.y < low_y) {
                if (v_half[i].y < 0.0) {
                    wall_momentum += 2.0 * p.mass * std::abs(v_half[i].y);
                    ++wall_collisions;
                    v_half[i].y *= -1.0;
                }
                p.pos.y = low_y;
            }
        }
    }

    void update_positions() {
        const size_t n = particles.size();
        std::vector<Vec2> v_half(n);

        for (size_t i = 0; i < n; ++i) {
            const Vec2 accel{forces[i].x / particles[i].mass, forces[i].y / particles[i].mass};
            v_half[i] = particles[i].vel + accel * (0.5 * t_step);
            particles[i].pos += v_half[i] * t_step;
        }

        handle_wall_collisions(v_half);
        compute_forces();

        for (size_t i = 0; i < n; ++i) {
            const Vec2 new_accel{forces[i].x / particles[i].mass, forces[i].y / particles[i].mass};
            particles[i].vel = v_half[i] + new_accel * (0.5 * t_step);
        }
    }

    double get_temperature() const {
        if (particles.empty()) {
            return 0.0;
        }
        double ke_total = 0.0;
        for (const auto &p : particles) {
            ke_total += 0.5 * p.mass * (p.vel.x * p.vel.x + p.vel.y * p.vel.y);
        }
        return ke_total / static_cast<double>(particles.size());
    }

    void save_data(const std::string &prefix,
                   const std::vector<double> &temp,
                   const std::vector<double> &pressure,
                   const std::vector<double> &final_speed,
                   const std::vector<double> &final_pos_x,
                   const std::vector<double> &final_pos_y,
                   const std::vector<int> &final_run_id,
                   const std::vector<float> &animation_coords,
                   int runs) const {
        std::cout << "Saving data to " << prefix << "...\n";

        {
            std::ofstream thermo(prefix + "_thermo.csv");
            thermo << "time,temperature,pressure,init_v_dist\n";
            thermo << std::setprecision(12);
            for (int i = 0; i < n_iters; ++i) {
                const double time = static_cast<double>(i) * t_step;
                thermo << time << "," << temp[static_cast<size_t>(i)] << ","
                       << pressure[static_cast<size_t>(i)] << "," << v_dist << "\n";
            }
        }

        {
            std::ofstream snapshot(prefix + "_final_snapshot.csv");
            snapshot << "run_id,final_speed,final_pos_x,final_pos_y,init_v_dist\n";
            snapshot << std::setprecision(12);
            for (size_t i = 0; i < final_speed.size(); ++i) {
                snapshot << final_run_id[i] << "," << final_speed[i] << ","
                         << final_pos_x[i] << "," << final_pos_y[i] << ","
                         << v_dist << "\n";
            }
        }

        save_npy_f32_3d(prefix + "_animation_coords.npy", animation_coords,
                        particles.size(), 2, static_cast<size_t>(n_iters));

        {
            std::ofstream metadata(prefix + "_metadata.json");
            metadata << "{\n"
                     << "  \"box_dim\": [" << box_dim[0] << ", " << box_dim[1] << "],\n"
                     << "  \"shape\": \"square\",\n"
                     << "  \"particle_radius\": " << particle_radius << ",\n"
                     << "  \"t_step\": " << t_step << ",\n"
                     << "  \"runs\": " << runs << ",\n"
                     << "  \"v_dist\": \"" << v_dist << "\",\n"
                     << "  \"pos_dist\": \"" << pos_dist << "\",\n"
                     << "  \"potential\": \"LJ\",\n"
                     << "  \"lj_sigma\": " << lj_sigma << ",\n"
                     << "  \"lj_epsilon\": " << lj_epsilon << ",\n"
                     << "  \"lj_cutoff\": " << lj_cutoff << ",\n"
                     << "  \"confinement_velocity\": " << confinement_velocity << "\n"
                     << "}\n";
        }

        const std::string json_path = prefix + "_metadata.json";
        const std::string npy_path = prefix + "_metadata.npy";
        const std::string py_cmd =
            "python3 -c \"import json,numpy as np; "
            "d=json.load(open(" + shell_quote(json_path) + ")); "
            "np.save(" + shell_quote(npy_path) + ", d)\"";
        const int rc = std::system(py_cmd.c_str());
        if (rc != 0) {
            const std::vector<double> metadata_vector = {
                box_dim[0], box_dim[1], particle_radius, t_step,
                static_cast<double>(runs), lj_sigma, lj_epsilon, lj_cutoff, confinement_velocity
            };
            save_npy_f64_1d(npy_path, metadata_vector);
        }

        std::cout << "Data export complete.\n";
    }
};

int main() {
    try {
        const double time_step = 1e-4;
        const double particle_radius = 0.005;
        const int number_of_particles = 500;
        const double total_time = 7.0;
        const int runs = 5;
        const std::string pos_dist = "uniform";
        const std::vector<std::string> velocity_distributions = {"normal", "uniform", "constant"};
        const std::string output_dir =
            "/home/kaynan_pompeu/CAMB2/CAMB-HDS/projects/stat_mec_proj/c_plus_plus_projects";
        const std::array<double, 2> box_dim = {1.5, 1.5};

        // LJ parameters (reduced units)
        const double mass = 1.0;
        const double lj_sigma = 2.0 * particle_radius;
        const double lj_epsilon = 1.0;
        const double lj_cutoff = 2.5 * lj_sigma;

        const double v_conf = std::sqrt(2.0 * lj_epsilon / mass); // confinement velocity scale from LJ potential
        const double speed_factor = 0.1;
        const double target_initial_speed = speed_factor * v_conf;

        std::cout << "LJ confinement-speed scale: v_conf = sqrt(2*epsilon/m) = " << v_conf << "\n";
        std::cout << "Using target initial speed = " << target_initial_speed
                  << " (factor " << speed_factor << " above confinement scale)\n";

        for (const auto &v_dist : velocity_distributions) {
            SimulationVerletLJ sim_lj(
                "LJ-Verlet", time_step, box_dim, particle_radius,
                pos_dist, v_dist, lj_sigma, lj_epsilon, lj_cutoff, mass
            );

            const std::string prefix =
                output_dir + "/LJ-Verlet_" + std::string("vdist_") + v_dist + "_" +
                std::string("vscale_") + std::to_string(speed_factor) + "xConf_" +
                std::string("runs_") + std::to_string(runs) + "_" +
                std::to_string(number_of_particles) + "_particles";

            sim_lj.add_molecules("Gas", number_of_particles, 0.0, target_initial_speed);
            sim_lj.run_simulation(total_time, prefix, runs);
        }
    } catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
