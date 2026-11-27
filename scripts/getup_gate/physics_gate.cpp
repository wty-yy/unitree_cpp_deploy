// MuJoCo 1 kHz closed-loop physics backend for Go2 getup regression gate.
// Faithfully models motor-side PD proportional torque limiting from
// deploy/robots/go2/include/JointTorqueLimit.h and tracks substep-level
// velocity peaks and hard-limit impacts.

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

namespace {

mjModel* g_model = nullptr;
mjData* g_data = nullptr;

// Actuator IDs in SDK order: FR(0..2), FL(3..5), RR(6..8), RL(9..11).
std::array<int, 12> g_sdk_motors{};
// Policy index -> SDK index mapping (default: FL, FR, RL, RR).
std::array<int, 12> g_joint_ids_map{3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};

std::array<int, 4> g_feet{};
int g_floor_id = -1;
int g_base_id = -1;

std::array<double, 12> g_kp{25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25};
std::array<double, 12> g_kd{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
double g_torque_cap = 20.0;
double g_near_margin = 0.05;
double g_inward_dq = 3.0;

int policy_actuator(int policy_idx) {
    return g_sdk_motors[g_joint_ids_map[policy_idx]];
}

bool state_is_finite() {
    for (int i = 0; i < g_model->nq; ++i) {
        if (!std::isfinite(g_data->qpos[i])) return false;
    }
    for (int i = 0; i < g_model->nv; ++i) {
        if (!std::isfinite(g_data->qvel[i])) return false;
    }
    return true;
}

}  // namespace

extern "C" {

int load_scene(const char* path, double timestep) {
    if (g_data) {
        mj_deleteData(g_data);
        g_data = nullptr;
    }
    if (g_model) {
        mj_deleteModel(g_model);
        g_model = nullptr;
    }

    char error[1024]{};
    g_model = mj_loadXML(path, nullptr, error, sizeof(error));
    if (!g_model) {
        std::fprintf(stderr, "physics_gate: mj_loadXML failed: %s\n", error);
        return -1;
    }
    if (timestep > 0.0) {
        g_model->opt.timestep = timestep;
    }
    g_data = mj_makeData(g_model);
    if (!g_data) {
        std::fprintf(stderr, "physics_gate: mj_makeData failed\n");
        return -2;
    }

    // SDK actuator order matches go2.xml and Unitree SDK: FR, FL, RR, RL.
    const char* sdk_legs[4] = {"FR", "FL", "RR", "RL"};
    const char* joints[3] = {"hip", "thigh", "calf"};
    for (int i = 0; i < 12; ++i) {
        const std::string name = std::string(sdk_legs[i / 3]) + "_" + joints[i % 3];
        g_sdk_motors[i] = mj_name2id(g_model, mjOBJ_ACTUATOR, name.c_str());
        if (g_sdk_motors[i] < 0) {
            std::fprintf(stderr, "physics_gate: actuator not found: %s\n", name.c_str());
            return -3;
        }
    }

    const char* foot_names[4] = {"FL", "FR", "RL", "RR"};
    for (int i = 0; i < 4; ++i) {
        g_feet[i] = mj_name2id(g_model, mjOBJ_GEOM, foot_names[i]);
        if (g_feet[i] < 0) {
            std::fprintf(stderr, "physics_gate: foot geom not found: %s\n", foot_names[i]);
            return -4;
        }
    }
    g_floor_id = mj_name2id(g_model, mjOBJ_GEOM, "floor");
    g_base_id = mj_name2id(g_model, mjOBJ_BODY, "base_link");
    if (g_floor_id < 0 || g_base_id < 0) {
        std::fprintf(stderr, "physics_gate: floor (%d) or base_link (%d) missing\n", g_floor_id, g_base_id);
        return -5;
    }
    return 0;
}

int set_joint_ids_map(const int* jmap) {
    std::array<bool, 12> seen{};
    for (int i = 0; i < 12; ++i) {
        if (jmap[i] < 0 || jmap[i] >= 12 || seen[jmap[i]]) return -1;
        seen[jmap[i]] = true;
    }
    for (int i = 0; i < 12; ++i) g_joint_ids_map[i] = jmap[i];
    return 0;
}

void set_gains(const double* kp, const double* kd) {
    std::copy_n(kp, 12, g_kp.begin());
    std::copy_n(kd, 12, g_kd.begin());
}

void set_torque_cap(double cap) {
    g_torque_cap = cap;
}

void set_hard_limit_params(double near_margin_rad, double inward_dq_rad_s) {
    g_near_margin = near_margin_rad;
    g_inward_dq = inward_dq_rad_s;
}

void get_joint_ranges(double* lower_out, double* upper_out) {
    for (int i = 0; i < 12; ++i) {
        const int a = policy_actuator(i);
        const int j = g_model->actuator_trnid[2 * a];
        lower_out[i] = g_model->jnt_range[2 * j];
        upper_out[i] = g_model->jnt_range[2 * j + 1];
    }
}

void reset_pose(const double* quat_wxyz, const double* q_policy, double clearance_m) {
    mj_resetData(g_model, g_data);
    std::copy_n(quat_wxyz, 4, g_data->qpos + 3);
    for (int i = 0; i < 12; ++i) {
        const int a = policy_actuator(i);
        const int j = g_model->actuator_trnid[2 * a];
        g_data->qpos[g_model->jnt_qposadr[j]] = q_policy[i];
    }
    g_data->qpos[2] = 1.0;
    mj_forward(g_model, g_data);

    double min_dist = 2.0;
    for (int g = 0; g < g_model->ngeom; ++g) {
        if (g_model->geom_bodyid[g] && g_model->geom_contype[g]) {
            min_dist = std::min(min_dist, mj_geomDistance(g_model, g_data, g_floor_id, g, 2.0, nullptr));
        }
    }
    g_data->qpos[2] += clearance_m - min_dist;
    mj_forward(g_model, g_data);
}

int passive_settle(int n_steps, double passive_kd) {
    for (int s = 0; s < n_steps; ++s) {
        for (int i = 0; i < 12; ++i) {
            const int a = policy_actuator(i);
            const int j = g_model->actuator_trnid[2 * a];
            const double dq = g_data->qvel[g_model->jnt_dofadr[j]];
            const double effort = g_model->actuator_ctrlrange[2 * a + 1];
            const double eff_cap = std::min(g_torque_cap, effort);
            double tau = -passive_kd * dq;
            tau = std::clamp(tau, -eff_cap, eff_cap);
            g_data->ctrl[a] = tau;
        }
        mj_step(g_model, g_data);
        if (!state_is_finite()) return -1;
    }
    return 0;
}

void observe(double* out32) {
    mj_forward(g_model, g_data);
    for (int i = 0; i < 12; ++i) {
        const int a = policy_actuator(i);
        const int j = g_model->actuator_trnid[2 * a];
        out32[i] = g_data->qpos[g_model->jnt_qposadr[j]];
        out32[12 + i] = g_data->qvel[g_model->jnt_dofadr[j]];
    }
    // MuJoCo freejoint qvel[3..5] is angular velocity in the body local frame.
    std::copy_n(g_data->qvel + 3, 3, out32 + 24);
    // Projected gravity in body frame: R^T * [0, 0, -1] = -row2(R_world_from_body).
    for (int i = 0; i < 3; ++i) {
        out32[27 + i] = -g_data->xmat[g_base_id * 9 + 6 + i];
    }
    out32[30] = g_data->qpos[2];

    double support[4]{};
    for (int k = 0; k < g_data->ncon; ++k) {
        const mjContact& c = g_data->contact[k];
        for (int i = 0; i < 4; ++i) {
            if ((c.geom1 == g_floor_id && c.geom2 == g_feet[i]) ||
                (c.geom2 == g_floor_id && c.geom1 == g_feet[i])) {
                double force[6]{};
                mj_contactForce(g_model, g_data, k, force);
                support[i] += force[0];
            }
        }
    }
    int contacts = 0;
    for (int i = 0; i < 4; ++i) {
        if (support[i] >= 5.0) ++contacts;
    }
    out32[31] = static_cast<double>(contacts);
}

// Advance one control tick consisting of `n_substeps` physics steps.
// `lowcmd_period` specifies how often motor-side PD proportional torque scaling
// (limit_motor_torque) refreshes (1 = every substep = 1 kHz, 2 = 500 Hz LowCmd + 1 kHz motor PD).
//
// `stats_out` must point to an array of 16 doubles:
//   [0]  peak_abs_dq (rad/s)
//   [1]  peak_dq_joint (0..11)
//   [2]  peak_abs_raw_pd (N*m)
//   [3]  peak_raw_pd_joint (0..11)
//   [4]  peak_abs_applied_tau (N*m)
//   [5]  inward_hard_hits (count of joint-substep inward high-speed hits near hard stop)
//   [6]  outside_urdf_hits (count of joint-substep measured q outside hard URDF limits)
//   [7]  total_hard_limit_hits (count of joint-substeps with either hit condition)
//   [8]  max_urdf_excursion_rad (max distance measured q exceeded hard URDF limits)
//   [9]  worst_hit_joint (-1 if none, else 0..11)
//   [10] worst_hit_q (rad)
//   [11] worst_hit_dq (rad/s)
//   [12] sat_joint_substeps (count where |raw| > eff_cap)
//   [13] peak_abs_q_err (rad)
//   [14] nan_flag (0 or 1)
//   [15] reserved (0)
int step_control(
    const double* target_policy,
    int n_substeps,
    int lowcmd_period,
    double* stats_out
) {
    if (lowcmd_period < 1) lowcmd_period = 1;

    double peak_abs_dq = 0.0;
    int peak_dq_joint = -1;
    double peak_abs_raw_pd = 0.0;
    int peak_raw_pd_joint = -1;
    double peak_abs_applied = 0.0;
    double peak_abs_q_err = 0.0;

    int inward_hard_hits = 0;
    int outside_urdf_hits = 0;
    int total_hard_hits = 0;
    double max_urdf_excursion = 0.0;
    int worst_hit_joint = -1;
    double worst_hit_q = 0.0;
    double worst_hit_dq = 0.0;
    double worst_hit_severity = -1.0;
    int sat_joint_substeps = 0;

    std::array<double, 12> eff_kp{};
    std::array<double, 12> eff_kd{};

    for (int sub = 0; sub < n_substeps; ++sub) {
        const bool refresh_lowcmd = (sub % lowcmd_period == 0);
        for (int i = 0; i < 12; ++i) {
            const int a = policy_actuator(i);
            const int j = g_model->actuator_trnid[2 * a];
            const double q = g_data->qpos[g_model->jnt_qposadr[j]];
            const double dq = g_data->qvel[g_model->jnt_dofadr[j]];
            const double effort = g_model->actuator_ctrlrange[2 * a + 1];
            const double eff_cap = std::min(g_torque_cap, effort);

            const double q_err = target_policy[i] - q;
            const double raw = g_kp[i] * q_err - g_kd[i] * dq;

            if (std::abs(q_err) > peak_abs_q_err) peak_abs_q_err = std::abs(q_err);
            if (std::abs(raw) > peak_abs_raw_pd) {
                peak_abs_raw_pd = std::abs(raw);
                peak_raw_pd_joint = i;
            }

            if (refresh_lowcmd) {
                if (!std::isfinite(raw) || eff_cap <= 0.0) {
                    eff_kp[i] = 0.0;
                    eff_kd[i] = 0.0;
                } else if (std::abs(raw) > eff_cap) {
                    // Exact JointTorqueLimit.h motor-side PD proportional scaling.
                    const double scale = eff_cap / std::abs(raw);
                    eff_kp[i] = g_kp[i] * scale;
                    eff_kd[i] = g_kd[i] * scale;
                    ++sat_joint_substeps;
                } else {
                    eff_kp[i] = g_kp[i];
                    eff_kd[i] = g_kd[i];
                }
            } else if (std::abs(raw) > eff_cap) {
                ++sat_joint_substeps;
            }

            double applied = eff_kp[i] * (target_policy[i] - q) - eff_kd[i] * dq;
            if (!std::isfinite(applied)) applied = 0.0;
            applied = std::clamp(applied, -effort, effort);
            g_data->ctrl[a] = applied;
            if (std::abs(applied) > peak_abs_applied) peak_abs_applied = std::abs(applied);
        }

        mj_step(g_model, g_data);
        if (!state_is_finite()) {
            std::fill_n(stats_out, 16, 0.0);
            stats_out[0] = peak_abs_dq;
            stats_out[1] = static_cast<double>(peak_dq_joint);
            stats_out[2] = peak_abs_raw_pd;
            stats_out[3] = static_cast<double>(peak_raw_pd_joint);
            stats_out[4] = peak_abs_applied;
            stats_out[5] = static_cast<double>(inward_hard_hits);
            stats_out[6] = static_cast<double>(outside_urdf_hits);
            stats_out[7] = static_cast<double>(total_hard_hits);
            stats_out[8] = max_urdf_excursion;
            stats_out[9] = static_cast<double>(worst_hit_joint);
            stats_out[10] = worst_hit_q;
            stats_out[11] = worst_hit_dq;
            stats_out[12] = static_cast<double>(sat_joint_substeps);
            stats_out[13] = peak_abs_q_err;
            stats_out[14] = 1.0;
            return -1;
        }

        for (int i = 0; i < 12; ++i) {
            const int a = policy_actuator(i);
            const int j = g_model->actuator_trnid[2 * a];
            const double q_post = g_data->qpos[g_model->jnt_qposadr[j]];
            const double dq_post = g_data->qvel[g_model->jnt_dofadr[j]];
            const double q_lo = g_model->jnt_range[2 * j];
            const double q_hi = g_model->jnt_range[2 * j + 1];

            const double abs_dq = std::abs(dq_post);
            if (abs_dq > peak_abs_dq) {
                peak_abs_dq = abs_dq;
                peak_dq_joint = i;
            }

            const bool near_lo_inward = (q_post <= q_lo + g_near_margin) && (dq_post <= -g_inward_dq);
            const bool near_hi_inward = (q_post >= q_hi - g_near_margin) && (dq_post >= g_inward_dq);
            const bool inward_hit = near_lo_inward || near_hi_inward;

            const double exc_lo = std::max(0.0, q_lo - q_post);
            const double exc_hi = std::max(0.0, q_post - q_hi);
            const double exc = std::max(exc_lo, exc_hi);
            const bool outside_hit = exc > 0.0;

            if (inward_hit) ++inward_hard_hits;
            if (outside_hit) {
                ++outside_urdf_hits;
                if (exc > max_urdf_excursion) max_urdf_excursion = exc;
            }
            if (inward_hit || outside_hit) {
                ++total_hard_hits;
                const double severity = exc * 100.0 + (inward_hit ? abs_dq : 0.0);
                if (severity > worst_hit_severity) {
                    worst_hit_severity = severity;
                    worst_hit_joint = i;
                    worst_hit_q = q_post;
                    worst_hit_dq = dq_post;
                }
            }
        }
    }

    stats_out[0] = peak_abs_dq;
    stats_out[1] = static_cast<double>(peak_dq_joint);
    stats_out[2] = peak_abs_raw_pd;
    stats_out[3] = static_cast<double>(peak_raw_pd_joint);
    stats_out[4] = peak_abs_applied;
    stats_out[5] = static_cast<double>(inward_hard_hits);
    stats_out[6] = static_cast<double>(outside_urdf_hits);
    stats_out[7] = static_cast<double>(total_hard_hits);
    stats_out[8] = max_urdf_excursion;
    stats_out[9] = static_cast<double>(worst_hit_joint);
    stats_out[10] = worst_hit_q;
    stats_out[11] = worst_hit_dq;
    stats_out[12] = static_cast<double>(sat_joint_substeps);
    stats_out[13] = peak_abs_q_err;
    stats_out[14] = 0.0;
    stats_out[15] = 0.0;
    return 0;
}

}  // extern "C"
