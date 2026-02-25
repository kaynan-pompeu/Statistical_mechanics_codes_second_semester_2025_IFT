#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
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
    double dot(const Vec2 &v) const { return x * v.x + y * v.y; }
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
    double v_mean = 0.0; // Kept for API compatibility with Python version.
    double v_std = 1.0;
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

class SimulationHardSphere {
public:
    SimulationHardSphere(std::string sim_name, double dt, bool enable_collisions,
                         std::array<double, 2> dims, double p_radius,
                         std::string pos_distribution, std::string v_distribution)
        : name(std::move(sim_name)),
          t_step(dt),
          collision(enable_collisions),
          box_dim(dims),
          particle_radius(p_radius),
          pos_dist(std::move(pos_distribution)),
          v_dist(std::move(v_distribution)),
          rng(std::random_device{}()) {
        perimeter = 2.0 * (box_dim[0] + box_dim[1]);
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

        std::cout << "Starting simulation: " << name << " | runs=" << runs << "\n";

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

            // Keep final-state particles from each run pooled (not particle-wise averaged)
            // so velocity distribution diagnostics remain physically meaningful.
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

private:
    std::string name;
    double t_step = 0.001;
    bool collision = true;
    std::array<double, 2> box_dim{1.0, 1.0};
    double particle_radius = 0.01;
    std::string pos_dist = "uniform";
    std::string v_dist = "constant";
    double perimeter = 0.0;
    int n_iters = 0;

    std::vector<MoleculeSpec> specs;
    std::vector<Particle> particles;

    double wall_momentum = 0.0;
    int wall_collisions = 0;

    std::mt19937_64 rng;

    void populate_from_spec(const MoleculeSpec &spec) {
        const auto positions = generate_initial_positions(spec.n);
        const auto velocities = generate_initial_velocities(spec.n, spec.v_std);
        for (int i = 0; i < spec.n; ++i) {
            particles.push_back({positions[static_cast<size_t>(i)],
                                 velocities[static_cast<size_t>(i)],
                                 1.0,
                                 particle_radius});
        }
    }

    void reset_particles_from_specs() {
        particles.clear();
        for (const auto &spec : specs) {
            populate_from_spec(spec);
        }
    }

    std::vector<Vec2> generate_initial_positions(int n) {
        if (pos_dist != "uniform") {
            throw std::invalid_argument("Unsupported position distribution: " + pos_dist);
        }
        const double hx = box_dim[0] * 0.5;
        const double hy = box_dim[1] * 0.5;
        std::uniform_real_distribution<double> dist_x(-hx + particle_radius, hx - particle_radius);
        std::uniform_real_distribution<double> dist_y(-hy + particle_radius, hy - particle_radius);

        std::vector<Vec2> out(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            out[static_cast<size_t>(i)] = {dist_x(rng), dist_y(rng)};
        }
        return out;
    }

    std::vector<Vec2> generate_initial_velocities(int n, double sigma_square) {
        std::vector<Vec2> out(static_cast<size_t>(n));

        if (v_dist == "normal") {
            std::normal_distribution<double> dist(0.0, sigma_square);
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = {dist(rng), dist(rng)};
            }
        } else if (v_dist == "uniform") {
            const double limit = std::sqrt(3.0 * sigma_square);
            std::uniform_real_distribution<double> dist(-limit, limit);
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = {dist(rng), dist(rng)};
            }
        } else if (v_dist == "constant") {
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = {sigma_square, 0.0};
            }
        } else {
            throw std::invalid_argument("Unsupported velocity distribution: " + v_dist);
        }

        return out;
    }

    static bool is_outside_square(const Vec2 &pos, const std::array<double, 2> &box_dim, double radius) {
        return std::abs(pos.x) > (box_dim[0] * 0.5 - radius) ||
               std::abs(pos.y) > (box_dim[1] * 0.5 - radius);
    }

    static Vec2 square_normal(const Vec2 &pos, const std::array<double, 2> &box_dim) {
        const double nx = std::abs(pos.x) / box_dim[0];
        const double ny = std::abs(pos.y) / box_dim[1];
        if (nx >= ny) {
            return {-((pos.x >= 0.0) ? 1.0 : -1.0), 0.0};
        }
        return {0.0, -((pos.y >= 0.0) ? 1.0 : -1.0)};
    }

    void update_positions() {
        if (collision && particles.size() > 1) {
            const double min_dist_sq = 4.0 * particle_radius * particle_radius;
            const double cell_size = 2.0 * particle_radius;
            const int nx = std::max(1, static_cast<int>(std::ceil(box_dim[0] / cell_size)));
            const int ny = std::max(1, static_cast<int>(std::ceil(box_dim[1] / cell_size)));
            const double half_x = box_dim[0] * 0.5;
            const double half_y = box_dim[1] * 0.5;

            std::vector<std::vector<size_t>> cells(static_cast<size_t>(nx * ny));
            auto clamp_index = [](int v, int lo, int hi) { return std::max(lo, std::min(v, hi)); };
            auto to_cell_id = [nx](int cx, int cy) { return static_cast<size_t>(cy * nx + cx); };

            for (size_t i = 0; i < particles.size(); ++i) {
                int cx = static_cast<int>((particles[i].pos.x + half_x) / cell_size);
                int cy = static_cast<int>((particles[i].pos.y + half_y) / cell_size);
                cx = clamp_index(cx, 0, nx - 1);
                cy = clamp_index(cy, 0, ny - 1);
                cells[to_cell_id(cx, cy)].push_back(i);
            }

            auto resolve_pair = [&](size_t ia, size_t ib) {
                if (ia == ib) {
                    return;
                }
                Particle &p1 = particles[ia];
                Particle &p2 = particles[ib];
                const Vec2 rel_pos = p1.pos - p2.pos;
                const double dist_sq = rel_pos.dot(rel_pos);
                if (dist_sq >= min_dist_sq || dist_sq <= 1e-18) {
                    return;
                }

                const Vec2 rel_vel = p1.vel - p2.vel;
                if (rel_vel.dot(rel_pos) < 0.0) {
                    const double common =
                        2.0 / (p1.mass + p2.mass) * rel_vel.dot(rel_pos) / dist_sq;
                    p1.vel = p1.vel - rel_pos * (p2.mass * common);
                    p2.vel = p2.vel + rel_pos * (p1.mass * common);
                }
            };

            // Half-neighborhood avoids duplicate pair checks.
            const std::array<std::array<int, 2>, 5> neighbor_offsets = {{
                {{0, 0}}, {{1, -1}}, {{1, 0}}, {{1, 1}}, {{0, 1}}
            }};

            for (int cy = 0; cy < ny; ++cy) {
                for (int cx = 0; cx < nx; ++cx) {
                    const auto &cell_particles = cells[to_cell_id(cx, cy)];
                    if (cell_particles.empty()) {
                        continue;
                    }

                    // Pairs inside current cell.
                    for (size_t a = 0; a < cell_particles.size(); ++a) {
                        for (size_t b = a + 1; b < cell_particles.size(); ++b) {
                            resolve_pair(cell_particles[a], cell_particles[b]);
                        }
                    }

                    // Pairs with selected neighbor cells.
                    for (size_t off = 1; off < neighbor_offsets.size(); ++off) {
                        const int nx_cell = cx + neighbor_offsets[off][0];
                        const int ny_cell = cy + neighbor_offsets[off][1];
                        if (nx_cell < 0 || nx_cell >= nx || ny_cell < 0 || ny_cell >= ny) {
                            continue;
                        }

                        const auto &neighbor_particles = cells[to_cell_id(nx_cell, ny_cell)];
                        if (neighbor_particles.empty()) {
                            continue;
                        }

                        for (size_t a = 0; a < cell_particles.size(); ++a) {
                            for (size_t b = 0; b < neighbor_particles.size(); ++b) {
                                resolve_pair(cell_particles[a], neighbor_particles[b]);
                            }
                        }
                    }
                }
            }
        }

        for (auto &p : particles) {
            Vec2 x_next = p.pos + p.vel * t_step;
            if (is_outside_square(x_next, box_dim, particle_radius)) {
                const Vec2 n_hat = square_normal(x_next, box_dim);
                if (p.vel.dot(n_hat) < 0.0) {
                    const double v_perp = p.vel.dot(n_hat);
                    p.vel = p.vel - n_hat * (2.0 * v_perp);
                    wall_momentum += 2.0 * p.mass * std::abs(v_perp);
                    ++wall_collisions;
                    x_next = p.pos + p.vel * t_step;
                }
            }
            p.pos = x_next;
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
                     << "  \"collision\": " << (collision ? "true" : "false") << "\n"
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
            // Fallback to numeric metadata if Python/Numpy conversion is unavailable.
            const std::vector<double> metadata_vector = {
                box_dim[0], box_dim[1], particle_radius, t_step, static_cast<double>(runs), 0.0
            };
            save_npy_f64_1d(npy_path, metadata_vector);
        }

        std::cout << "Data export complete.\n";
    }
};

int main() {
    try {
        const double time_step = 0.001;
        const double particle_radius = 0.005;
        const int number_of_particles = 3000;
        const double total_time = 10.0;
        const int runs = 50;
        const std::string pos_dist = "uniform";
        const std::vector<std::string> velocity_distributions = {"normal", "uniform", "constant"};
        const std::string output_dir =
            "/home/kaynan_pompeu/CAMB2/CAMB-HDS/projects/stat_mec_proj/c_plus_plus_projects";
        const std::array<double, 2> box_dim = {1.0, 1.0};

        for (const auto &v_dist : velocity_distributions) {
            SimulationHardSphere sim_no_collision(
                "No-Collision", time_step, false, box_dim, particle_radius, pos_dist, v_dist);
            const std::string prefix_no_collision =
                output_dir + "/No-Collision_" + std::string("vdist_") + v_dist + "_" +
                std::string("runs_") + std::to_string(runs) + "_" +
                std::to_string(number_of_particles) + "_particles";
            sim_no_collision.add_molecules("Gas", number_of_particles, 1.0, 0.5);
            sim_no_collision.run_simulation(total_time, prefix_no_collision, runs);

            SimulationHardSphere sim_collision(
                "Hard-spheres", time_step, true, box_dim, particle_radius, pos_dist, v_dist);
            const std::string prefix_collision =
                output_dir + "/Hard-spheres_" + std::string("vdist_") + v_dist + "_" +
                std::string("runs_") + std::to_string(runs) + "_" +
                std::to_string(number_of_particles) + "_particles";
            sim_collision.add_molecules("Gas", number_of_particles, 1.0, 0.5);
            sim_collision.run_simulation(total_time, prefix_collision, runs);
        }
    } catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
