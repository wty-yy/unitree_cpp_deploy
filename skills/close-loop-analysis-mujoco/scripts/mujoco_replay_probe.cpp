// Offline MuJoCo kinematics, terrain clearance, contact, and ground-truth heightmap
// evaluator for Go2 simulation closed-loop debug bundles.
//
// Reads a compact binary frame table (stdin or file) containing per-frame:
//   double valid_world_pose (0.0 or 1.0)
//   double imu_pos[3]       (world-frame imu site position, m)
//   double imu_vel[3]       (world-frame imu site linear velocity, m/s)
//   double imu_quat[4]      (w, x, y, z)
//   double imu_gyro[3]      (body-frame angular velocity, rad/s)
//   double q_hw[12]         (FR, FL, RR, RL hip/thigh/calf, rad)
//
// For every frame, executes mj_forward on the exact scene XML and outputs:
//   - base_link world pos & vel (removing exact imu site offset from mjModel)
//   - 4-foot (FR, FL, RR, RL) positions in world, base, and gravity-leveled frames
//   - exact terrain_z directly under each foot & under base_link (downward terrain-only mj_ray)
//   - exact vertical sole clearance (foot_z_world - foot_radius - terrain_z)
//   - exact 3D signed distance to nearest terrain geom (mj_geomDistance) + geom name
//   - foot contact flags & penetration depth
//   - non-foot robot-vs-terrain contact count, worst penetration, and geom/body pairs
//   - optional ground-truth policy heightmap grid [2, W, 11] matching PolicyHeightMapPublisher
//
// Also supports:
//   mujoco_replay_probe --validate-only <scene.xml>
// which verifies XML compilation, Go2 actuators/joints/imu/foot geoms, and one mj_forward.

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kNumFeet = 4;
constexpr const char* kFootNames[kNumFeet] = {"FR", "FL", "RR", "RL"};
constexpr const char* kSdkLegs[4] = {"FR", "FL", "RR", "RL"};
constexpr const char* kJointTypes[3] = {"hip", "thigh", "calf"};

// Matches simulate/src/camera_height_map.h::isHeightMapTerrain exactly.
inline bool isTerrainGeom(const mjModel* m, int g) {
  return m->body_weldid[m->geom_bodyid[g]] == 0 &&
         m->geom_group[g] != 4 &&
         (m->geom_contype[g] || m->geom_conaffinity[g]);
}

inline bool isRobotGeom(const mjModel* m, int g) {
  return m->body_weldid[m->geom_bodyid[g]] != 0 &&
         (m->geom_contype[g] || m->geom_conaffinity[g]);
}

inline void cross3(const double a[3], const double b[3], double out[3]) {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

inline void mat3_mul_vec(const double R[9], const double v[3], double out[3]) {
  out[0] = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
  out[1] = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
  out[2] = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
}

inline void mat3_T_mul_vec(const double R[9], const double v[3], double out[3]) {
  out[0] = R[0] * v[0] + R[3] * v[1] + R[6] * v[2];
  out[1] = R[1] * v[0] + R[4] * v[1] + R[7] * v[2];
  out[2] = R[2] * v[0] + R[5] * v[1] + R[8] * v[2];
}

// Roll/pitch rotation matrix removing world yaw (matches extract_clips.py::rpy_to_level_rotmat).
inline void rpy_level_rotmat(double roll, double pitch, double R_lvl[9]) {
  const double cr = std::cos(roll), sr = std::sin(roll);
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  // R_y(pitch) * R_x(roll)
  R_lvl[0] = cp;      R_lvl[1] = sp * sr;  R_lvl[2] = sp * cr;
  R_lvl[3] = 0.0;     R_lvl[4] = cr;       R_lvl[5] = -sr;
  R_lvl[6] = -sp;     R_lvl[7] = cp * sr;  R_lvl[8] = cp * cr;
}

inline void quat_wxyz_to_rpy(const double q[4], double& roll, double& pitch, double& yaw) {
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  roll = std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
  pitch = std::asin(std::clamp(2.0 * (w * y - z * x), -1.0, 1.0));
  yaw = std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

struct InputFrame {
  double valid_world_pose;
  double imu_pos[3];
  double imu_vel[3];
  double imu_quat[4];
  double imu_gyro[3];
  double q_hw[12];
};

// Fixed-size numeric output record per frame (written as packed float64 binary).
struct OutputFrame {
  double base_pos_world[3];
  double base_vel_world[3];
  double base_vel_body[3];
  double terrain_z_under_base;

  double foot_pos_world[4][3];
  double foot_pos_base[4][3];
  double foot_pos_level[4][3];
  double foot_terrain_z[4];
  double foot_clearance_z[4];
  double foot_signed_dist[4];
  double foot_in_contact[4];
  double foot_penetration[4];

  double nonfoot_contact_count;
  double nonfoot_min_dist;
};

std::string safe_geom_label(const mjModel* m, int g) {
  const char* gname = mj_id2name(m, mjOBJ_GEOM, g);
  const char* bname = mj_id2name(m, mjOBJ_BODY, m->geom_bodyid[g]);
  if (gname && gname[0]) return std::string(gname);
  if (bname && bname[0]) return std::string(bname) + "#g" + std::to_string(g);
  return "geom#" + std::to_string(g);
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

const char* geom_type_name(int t) {
  switch (t) {
    case mjGEOM_PLANE: return "plane";
    case mjGEOM_HFIELD: return "hfield";
    case mjGEOM_SPHERE: return "sphere";
    case mjGEOM_CAPSULE: return "capsule";
    case mjGEOM_ELLIPSOID: return "ellipsoid";
    case mjGEOM_CYLINDER: return "cylinder";
    case mjGEOM_BOX: return "box";
    case mjGEOM_MESH: return "mesh";
    default: return "other";
  }
}

void resolve_geom_rgba(const mjModel* m, int g, float rgba_out[4], bool& has_texture) {
  has_texture = false;
  const int matid = m->geom_matid[g];
  if (matid >= 0 && matid < m->nmat) {
    for (int k = 0; k < 4; ++k) rgba_out[k] = m->mat_rgba[4 * matid + k];
    for (int r = 0; r < mjNTEXROLE; ++r) {
      if (m->mat_texid[matid * mjNTEXROLE + r] >= 0) {
        has_texture = true;
        break;
      }
    }
  } else {
    for (int k = 0; k < 4; ++k) rgba_out[k] = m->geom_rgba[4 * g + k];
  }
}

struct ExportedMeshMeta {
  std::string name;
  std::string kind;  // "mesh" or "hfield"
  uint64_t vert_byte_offset = 0;
  uint32_t vert_count = 0;
  uint64_t norm_byte_offset = 0;
  uint64_t face_byte_offset = 0;
  uint32_t face_count = 0;
};

int append_mj_mesh(
    const mjModel* m,
    int mid,
    std::vector<uint8_t>& blob,
    std::vector<ExportedMeshMeta>& out_meshes,
    std::unordered_map<int, int>& mj_mesh_to_idx) {
  auto it = mj_mesh_to_idx.find(mid);
  if (it != mj_mesh_to_idx.end()) return it->second;
  if (mid < 0 || mid >= m->nmesh) return -1;

  const int vadr = m->mesh_vertadr[mid];
  const int vn = m->mesh_vertnum[mid];
  const int fadr = m->mesh_faceadr[mid];
  const int fn = m->mesh_facenum[mid];
  const int nadr = m->mesh_normaladr[mid];
  const int nn = m->mesh_normalnum[mid];
  if (vn <= 0 || fn <= 0) return -1;

  std::vector<float> verts;
  std::vector<float> norms;
  std::vector<uint32_t> faces;
  faces.reserve(static_cast<std::size_t>(fn) * 3);

  bool has_norms = (nn > 0 && m->mesh_facenormal != nullptr);
  bool direct_copy = false;
  if (has_norms && nn == vn) {
    direct_copy = true;
    for (int i = 0; i < fn * 3; ++i) {
      if (m->mesh_face[fadr * 3 + i] != m->mesh_facenormal[fadr * 3 + i]) {
        direct_copy = false;
        break;
      }
    }
  }

  if (direct_copy) {
    verts.assign(m->mesh_vert + 3 * vadr, m->mesh_vert + 3 * (vadr + vn));
    norms.assign(m->mesh_normal + 3 * nadr, m->mesh_normal + 3 * (nadr + nn));
    for (int i = 0; i < fn * 3; ++i) {
      faces.push_back(static_cast<uint32_t>(m->mesh_face[fadr * 3 + i]));
    }
  } else if (has_norms) {
    // Preserve crease-aware normals by deduplicating (vertex_idx, normal_idx) pairs.
    std::unordered_map<uint64_t, uint32_t> pair_map;
    pair_map.reserve(static_cast<std::size_t>(vn) * 2);
    verts.reserve(static_cast<std::size_t>(vn) * 3);
    norms.reserve(static_cast<std::size_t>(vn) * 3);
    for (int i = 0; i < fn * 3; ++i) {
      const int vi = m->mesh_face[fadr * 3 + i];
      const int ni = m->mesh_facenormal[fadr * 3 + i];
      const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(vi)) << 32) |
                           static_cast<uint32_t>(ni);
      auto pit = pair_map.find(key);
      if (pit == pair_map.end()) {
        const uint32_t new_id = static_cast<uint32_t>(verts.size() / 3);
        pair_map.emplace(key, new_id);
        const float* vp = m->mesh_vert + 3 * (vadr + vi);
        verts.push_back(vp[0]);
        verts.push_back(vp[1]);
        verts.push_back(vp[2]);
        if (ni >= 0 && ni < nn) {
          const float* np = m->mesh_normal + 3 * (nadr + ni);
          norms.push_back(np[0]);
          norms.push_back(np[1]);
          norms.push_back(np[2]);
        } else {
          norms.push_back(0.0f);
          norms.push_back(0.0f);
          norms.push_back(1.0f);
        }
        faces.push_back(new_id);
      } else {
        faces.push_back(pit->second);
      }
    }
  } else {
    verts.assign(m->mesh_vert + 3 * vadr, m->mesh_vert + 3 * (vadr + vn));
    norms.assign(static_cast<std::size_t>(vn) * 3, 0.0f);
    for (int f = 0; f < fn; ++f) {
      const uint32_t i0 = static_cast<uint32_t>(m->mesh_face[3 * (fadr + f) + 0]);
      const uint32_t i1 = static_cast<uint32_t>(m->mesh_face[3 * (fadr + f) + 1]);
      const uint32_t i2 = static_cast<uint32_t>(m->mesh_face[3 * (fadr + f) + 2]);
      faces.push_back(i0);
      faces.push_back(i1);
      faces.push_back(i2);
      const float* p0 = &verts[3 * i0];
      const float* p1 = &verts[3 * i1];
      const float* p2 = &verts[3 * i2];
      const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
      const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
      const float nx = e1[1] * e2[2] - e1[2] * e2[1];
      const float ny = e1[2] * e2[0] - e1[0] * e2[2];
      const float nz = e1[0] * e2[1] - e1[1] * e2[0];
      for (uint32_t idx : {i0, i1, i2}) {
        norms[3 * idx + 0] += nx;
        norms[3 * idx + 1] += ny;
        norms[3 * idx + 2] += nz;
      }
    }
    for (int v = 0; v < vn; ++v) {
      float* np = &norms[3 * v];
      const float len = std::sqrt(np[0] * np[0] + np[1] * np[1] + np[2] * np[2]);
      if (len > 1e-12f) {
        np[0] /= len;
        np[1] /= len;
        np[2] /= len;
      } else {
        np[0] = 0.0f;
        np[1] = 0.0f;
        np[2] = 1.0f;
      }
    }
  }

  auto append_bytes = [&](const void* ptr, std::size_t nbytes) -> uint64_t {
    const uint64_t off = static_cast<uint64_t>(blob.size());
    const auto* src = reinterpret_cast<const uint8_t*>(ptr);
    blob.insert(blob.end(), src, src + nbytes);
    return off;
  };

  ExportedMeshMeta meta;
  const char* mname = mj_id2name(m, mjOBJ_MESH, mid);
  meta.name = (mname && mname[0]) ? std::string(mname) : ("mesh#" + std::to_string(mid));
  meta.kind = "mesh";
  meta.vert_count = static_cast<uint32_t>(verts.size() / 3);
  meta.face_count = static_cast<uint32_t>(faces.size() / 3);
  meta.vert_byte_offset = append_bytes(verts.data(), verts.size() * sizeof(float));
  meta.norm_byte_offset = append_bytes(norms.data(), norms.size() * sizeof(float));
  meta.face_byte_offset = append_bytes(faces.data(), faces.size() * sizeof(uint32_t));

  const int out_idx = static_cast<int>(out_meshes.size());
  out_meshes.push_back(std::move(meta));
  mj_mesh_to_idx.emplace(mid, out_idx);
  return out_idx;
}

int append_mj_hfield(
    const mjModel* m,
    int hid,
    std::vector<uint8_t>& blob,
    std::vector<ExportedMeshMeta>& out_meshes,
    std::unordered_map<int, int>& mj_hf_to_idx) {
  auto it = mj_hf_to_idx.find(hid);
  if (it != mj_hf_to_idx.end()) return it->second;
  if (hid < 0 || hid >= m->nhfield) return -1;

  const int nrow = m->hfield_nrow[hid];
  const int ncol = m->hfield_ncol[hid];
  if (nrow < 2 || ncol < 2) return -1;

  const double rx = m->hfield_size[4 * hid + 0];
  const double ry = m->hfield_size[4 * hid + 1];
  const double ztop = m->hfield_size[4 * hid + 2];
  const float* hdata = m->hfield_data + m->hfield_adr[hid];

  const int max_dim = 220;
  const int rstep = std::max(1, (nrow + max_dim - 1) / max_dim);
  const int cstep = std::max(1, (ncol + max_dim - 1) / max_dim);
  std::vector<int> rows, cols;
  for (int r = 0; r < nrow; r += rstep) rows.push_back(r);
  if (rows.back() != nrow - 1) rows.push_back(nrow - 1);
  for (int c = 0; c < ncol; c += cstep) cols.push_back(c);
  if (cols.back() != ncol - 1) cols.push_back(ncol - 1);

  const int nr = static_cast<int>(rows.size());
  const int nc = static_cast<int>(cols.size());
  std::vector<float> verts(static_cast<std::size_t>(nr) * nc * 3);
  std::vector<float> norms(static_cast<std::size_t>(nr) * nc * 3, 0.0f);
  std::vector<uint32_t> faces;
  faces.reserve(static_cast<std::size_t>(nr - 1) * (nc - 1) * 6);

  for (int ri = 0; ri < nr; ++ri) {
    const int r = rows[ri];
    const float y = static_cast<float>(-ry + 2.0 * ry * static_cast<double>(r) / (nrow - 1));
    for (int ci = 0; ci < nc; ++ci) {
      const int c = cols[ci];
      const float x = static_cast<float>(-rx + 2.0 * rx * static_cast<double>(c) / (ncol - 1));
      const float z = static_cast<float>(hdata[r * ncol + c] * ztop);
      const std::size_t vi = (static_cast<std::size_t>(ri) * nc + ci) * 3;
      verts[vi + 0] = x;
      verts[vi + 1] = y;
      verts[vi + 2] = z;
    }
  }

  auto add_tri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
    faces.push_back(i0);
    faces.push_back(i1);
    faces.push_back(i2);
    const float* p0 = &verts[3 * i0];
    const float* p1 = &verts[3 * i1];
    const float* p2 = &verts[3 * i2];
    const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    const float nx = e1[1] * e2[2] - e1[2] * e2[1];
    const float ny = e1[2] * e2[0] - e1[0] * e2[2];
    const float nz = e1[0] * e2[1] - e1[1] * e2[0];
    for (uint32_t idx : {i0, i1, i2}) {
      norms[3 * idx + 0] += nx;
      norms[3 * idx + 1] += ny;
      norms[3 * idx + 2] += nz;
    }
  };

  for (int ri = 0; ri < nr - 1; ++ri) {
    for (int ci = 0; ci < nc - 1; ++ci) {
      const uint32_t i00 = static_cast<uint32_t>(ri * nc + ci);
      const uint32_t i01 = static_cast<uint32_t>(ri * nc + (ci + 1));
      const uint32_t i10 = static_cast<uint32_t>((ri + 1) * nc + ci);
      const uint32_t i11 = static_cast<uint32_t>((ri + 1) * nc + (ci + 1));
      add_tri(i00, i01, i11);
      add_tri(i00, i11, i10);
    }
  }
  const std::size_t nv = static_cast<std::size_t>(nr) * nc;
  for (std::size_t v = 0; v < nv; ++v) {
    float* np = &norms[3 * v];
    const float len = std::sqrt(np[0] * np[0] + np[1] * np[1] + np[2] * np[2]);
    if (len > 1e-12f) {
      np[0] /= len;
      np[1] /= len;
      np[2] /= len;
    } else {
      np[0] = 0.0f;
      np[1] = 0.0f;
      np[2] = 1.0f;
    }
  }

  auto append_bytes = [&](const void* ptr, std::size_t nbytes) -> uint64_t {
    const uint64_t off = static_cast<uint64_t>(blob.size());
    const auto* src = reinterpret_cast<const uint8_t*>(ptr);
    blob.insert(blob.end(), src, src + nbytes);
    return off;
  };

  ExportedMeshMeta meta;
  const char* hname = mj_id2name(m, mjOBJ_HFIELD, hid);
  meta.name = (hname && hname[0]) ? std::string(hname) : ("hfield#" + std::to_string(hid));
  meta.kind = "hfield";
  meta.vert_count = static_cast<uint32_t>(nv);
  meta.face_count = static_cast<uint32_t>(faces.size() / 3);
  meta.vert_byte_offset = append_bytes(verts.data(), verts.size() * sizeof(float));
  meta.norm_byte_offset = append_bytes(norms.data(), norms.size() * sizeof(float));
  meta.face_byte_offset = append_bytes(faces.data(), faces.size() * sizeof(uint32_t));

  const int out_idx = static_cast<int>(out_meshes.size());
  out_meshes.push_back(std::move(meta));
  mj_hf_to_idx.emplace(hid, out_idx);
  return out_idx;
}

bool export_scene_3d(
    const mjModel* m,
    mjData* d,
    int base_id,
    const std::array<int, kNumFeet>& foot_geom_id,
    const std::vector<int>& robot_bodies,
    const std::string& out_dir_str) {
  std::filesystem::path out_dir(out_dir_str);
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    std::cerr << "Failed to create export-scene-3d dir " << out_dir_str << ": " << ec.message() << "\n";
    return false;
  }

  mj_resetData(m, d);
  mj_forward(m, d);

  std::vector<uint8_t> mesh_blob;
  std::vector<ExportedMeshMeta> meshes;
  std::unordered_map<int, int> mj_mesh_map;
  std::unordered_map<int, int> mj_hf_map;

  auto is_foot_geom = [&](int g) -> bool {
    for (int f = 0; f < kNumFeet; ++f) {
      if (g == foot_geom_id[f]) return true;
    }
    return false;
  };

  struct StaticGeomRec {
    int id;
    std::string name;
    std::string type;
    int group;
    bool is_terrain;
    bool has_texture;
    double pos[3];
    double quat[4];
    double size[3];
    float rgba[4];
    int mesh_idx;
  };

  std::vector<StaticGeomRec> static_geoms;
  for (int g = 0; g < m->ngeom; ++g) {
    if (m->body_weldid[m->geom_bodyid[g]] != 0) continue;
    if (m->geom_group[g] == 4) continue;  // runtime policy heightmap debug spheres
    float rgba[4] = {};
    bool has_tex = false;
    resolve_geom_rgba(m, g, rgba, has_tex);
    if (rgba[3] <= 0.001f) continue;

    int mesh_idx = -1;
    if (m->geom_type[g] == mjGEOM_MESH) {
      mesh_idx = append_mj_mesh(m, m->geom_dataid[g], mesh_blob, meshes, mj_mesh_map);
    } else if (m->geom_type[g] == mjGEOM_HFIELD) {
      mesh_idx = append_mj_hfield(m, m->geom_dataid[g], mesh_blob, meshes, mj_hf_map);
    }

    StaticGeomRec rec;
    rec.id = g;
    rec.name = safe_geom_label(m, g);
    rec.type = geom_type_name(m->geom_type[g]);
    rec.group = m->geom_group[g];
    rec.is_terrain = isTerrainGeom(m, g);
    rec.has_texture = has_tex;
    for (int k = 0; k < 3; ++k) rec.pos[k] = d->geom_xpos[3 * g + k];
    mju_mat2Quat(rec.quat, d->geom_xmat + 9 * g);
    for (int k = 0; k < 3; ++k) rec.size[k] = m->geom_size[3 * g + k];
    for (int k = 0; k < 4; ++k) rec.rgba[k] = rgba[k];
    rec.mesh_idx = mesh_idx;
    static_geoms.push_back(std::move(rec));
  }

  struct RobotGeomRec {
    int id;
    std::string name;
    std::string type;
    int group;
    bool is_visual;
    bool is_collision;
    bool is_foot;
    double local_pos[3];
    double local_quat[4];
    double size[3];
    float rgba[4];
    int mesh_idx;
  };
  struct RobotBodyRec {
    int body_id;
    std::string name;
    bool is_base;
    std::vector<RobotGeomRec> geoms;
  };

  std::vector<RobotBodyRec> rb_recs;
  rb_recs.reserve(robot_bodies.size());
  for (int b : robot_bodies) {
    RobotBodyRec brec;
    brec.body_id = b;
    const char* bname = mj_id2name(m, mjOBJ_BODY, b);
    brec.name = (bname && bname[0]) ? std::string(bname) : ("body#" + std::to_string(b));
    brec.is_base = (b == base_id);
    const int gadr = m->body_geomadr[b];
    const int gnum = m->body_geomnum[b];
    for (int gi = 0; gi < gnum; ++gi) {
      const int g = gadr + gi;
      if (m->geom_group[g] == 4) continue;
      float rgba[4] = {};
      bool has_tex = false;
      resolve_geom_rgba(m, g, rgba, has_tex);
      if (rgba[3] <= 0.001f) continue;

      int mesh_idx = -1;
      if (m->geom_type[g] == mjGEOM_MESH) {
        mesh_idx = append_mj_mesh(m, m->geom_dataid[g], mesh_blob, meshes, mj_mesh_map);
      }
      RobotGeomRec grec;
      grec.id = g;
      grec.name = safe_geom_label(m, g);
      grec.type = geom_type_name(m->geom_type[g]);
      grec.group = m->geom_group[g];
      grec.is_collision = (m->geom_contype[g] != 0 || m->geom_conaffinity[g] != 0);
      grec.is_visual = (!grec.is_collision) || (m->geom_group[g] == 2);
      grec.is_foot = is_foot_geom(g);
      for (int k = 0; k < 3; ++k) grec.local_pos[k] = m->geom_pos[3 * g + k];
      for (int k = 0; k < 4; ++k) grec.local_quat[k] = m->geom_quat[4 * g + k];
      for (int k = 0; k < 3; ++k) grec.size[k] = m->geom_size[3 * g + k];
      for (int k = 0; k < 4; ++k) grec.rgba[k] = rgba[k];
      grec.mesh_idx = mesh_idx;
      brec.geoms.push_back(std::move(grec));
    }
    rb_recs.push_back(std::move(brec));
  }

  std::ofstream fbin(out_dir / "scene_3d_meshes.bin", std::ios::binary);
  if (!fbin) {
    std::cerr << "Failed to open scene_3d_meshes.bin\n";
    return false;
  }
  if (!mesh_blob.empty()) {
    fbin.write(reinterpret_cast<const char*>(mesh_blob.data()), mesh_blob.size());
  }
  fbin.close();

  std::ofstream fjson(out_dir / "scene_3d.json");
  if (!fjson) {
    std::cerr << "Failed to open scene_3d.json\n";
    return false;
  }
  fjson.precision(7);
  fjson << "{\n";
  fjson << "  \"meshes_bin\": \"scene_3d_meshes.bin\",\n";
  fjson << "  \"meshes\": [\n";
  for (std::size_t i = 0; i < meshes.size(); ++i) {
    const auto& mm = meshes[i];
    fjson << "    {\"name\":\"" << json_escape(mm.name)
          << "\",\"kind\":\"" << mm.kind
          << "\",\"vert_byte_offset\":" << mm.vert_byte_offset
          << ",\"vert_count\":" << mm.vert_count
          << ",\"norm_byte_offset\":" << mm.norm_byte_offset
          << ",\"face_byte_offset\":" << mm.face_byte_offset
          << ",\"face_count\":" << mm.face_count << "}"
          << (i + 1 < meshes.size() ? ",\n" : "\n");
  }
  fjson << "  ],\n";
  fjson << "  \"static_geoms\": [\n";
  for (std::size_t i = 0; i < static_geoms.size(); ++i) {
    const auto& sg = static_geoms[i];
    fjson << "    {\"id\":" << sg.id
          << ",\"name\":\"" << json_escape(sg.name)
          << "\",\"type\":\"" << sg.type
          << "\",\"group\":" << sg.group
          << ",\"is_terrain\":" << (sg.is_terrain ? "true" : "false")
          << ",\"has_texture\":" << (sg.has_texture ? "true" : "false")
          << ",\"pos\":[" << sg.pos[0] << "," << sg.pos[1] << "," << sg.pos[2] << "]"
          << ",\"quat_wxyz\":[" << sg.quat[0] << "," << sg.quat[1] << "," << sg.quat[2] << "," << sg.quat[3] << "]"
          << ",\"size\":[" << sg.size[0] << "," << sg.size[1] << "," << sg.size[2] << "]"
          << ",\"rgba\":[" << sg.rgba[0] << "," << sg.rgba[1] << "," << sg.rgba[2] << "," << sg.rgba[3] << "]"
          << ",\"mesh_idx\":" << sg.mesh_idx << "}"
          << (i + 1 < static_geoms.size() ? ",\n" : "\n");
  }
  fjson << "  ],\n";
  fjson << "  \"robot_bodies\": [\n";
  for (std::size_t bi = 0; bi < rb_recs.size(); ++bi) {
    const auto& rb = rb_recs[bi];
    fjson << "    {\"body_id\":" << rb.body_id
          << ",\"name\":\"" << json_escape(rb.name)
          << "\",\"is_base\":" << (rb.is_base ? "true" : "false")
          << ",\"geoms\":[";
    for (std::size_t gi = 0; gi < rb.geoms.size(); ++gi) {
      const auto& gg = rb.geoms[gi];
      if (gi) fjson << ",";
      fjson << "{\"id\":" << gg.id
            << ",\"name\":\"" << json_escape(gg.name)
            << "\",\"type\":\"" << gg.type
            << "\",\"group\":" << gg.group
            << ",\"is_visual\":" << (gg.is_visual ? "true" : "false")
            << ",\"is_collision\":" << (gg.is_collision ? "true" : "false")
            << ",\"is_foot\":" << (gg.is_foot ? "true" : "false")
            << ",\"local_pos\":[" << gg.local_pos[0] << "," << gg.local_pos[1] << "," << gg.local_pos[2] << "]"
            << ",\"local_quat_wxyz\":[" << gg.local_quat[0] << "," << gg.local_quat[1] << "," << gg.local_quat[2] << "," << gg.local_quat[3] << "]"
            << ",\"size\":[" << gg.size[0] << "," << gg.size[1] << "," << gg.size[2] << "]"
            << ",\"rgba\":[" << gg.rgba[0] << "," << gg.rgba[1] << "," << gg.rgba[2] << "," << gg.rgba[3] << "]"
            << ",\"mesh_idx\":" << gg.mesh_idx << "}";
    }
    fjson << "]}" << (bi + 1 < rb_recs.size() ? ",\n" : "\n");
  }
  fjson << "  ]\n}\n";
  return fjson.good();
}

}  // namespace

int main(int argc, char** argv) {
  bool validate_only = false;
  std::string scene_path;
  std::string input_path;
  std::string output_path;
  std::string events_path;

  if (argc >= 3 && std::string(argv[1]) == "--validate-only") {
    validate_only = true;
    scene_path = argv[2];
  } else if (argc < 5) {
    std::cerr << "Usage:\n"
              << "  mujoco_replay_probe <scene.xml> <input.bin> <output.bin> <events.jsonl> "
              << "[--truth-hm <hm.bin> <width:17|9> <origin_x>]\n"
              << "  mujoco_replay_probe --validate-only <scene.xml>\n";
    return 2;
  } else {
    scene_path = argv[1];
    input_path = argv[2];
    output_path = argv[3];
    events_path = argv[4];
  }

  std::string truth_hm_path;
  std::string export_scene_3d_dir;
  std::string body_poses_path;
  std::string contact_points_path;
  bool emit_progress = false;
  int hm_width = 17;
  double hm_origin_x = -0.5;
  if (!validate_only) {
    for (int i = 5; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--truth-hm" && i + 3 < argc) {
        truth_hm_path = argv[i + 1];
        hm_width = std::atoi(argv[i + 2]);
        hm_origin_x = std::atof(argv[i + 3]);
        i += 3;
      } else if (arg == "--export-scene-3d" && i + 1 < argc) {
        export_scene_3d_dir = argv[i + 1];
        ++i;
      } else if (arg == "--body-poses" && i + 1 < argc) {
        body_poses_path = argv[i + 1];
        ++i;
      } else if (arg == "--contact-points" && i + 1 < argc) {
        contact_points_path = argv[i + 1];
        ++i;
      } else if (arg == "--progress") {
        emit_progress = true;
      }
    }
  }

  char err[1024] = {};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
      mj_loadXML(scene_path.c_str(), nullptr, err, sizeof(err)), mj_deleteModel);
  if (!m) {
    std::cerr << "mj_loadXML failed on " << scene_path << ": " << err << "\n";
    return 1;
  }

  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> ray_m(
      mj_copyModel(nullptr, m.get()), mj_deleteModel);
  std::vector<int> terrain_geoms;
  for (int g = 0; g < m->ngeom; ++g) {
    if (isTerrainGeom(m.get(), g)) {
      ray_m->geom_group[g] = 0;
      terrain_geoms.push_back(g);
    } else {
      ray_m->geom_group[g] = 1;
    }
  }

  // Locate freejoint, base_link, imu site, 12 actuators/joints, and 4 foot geoms.
  int free_jnt = -1;
  for (int j = 0; j < m->njnt; ++j) {
    if (m->jnt_type[j] == mjJNT_FREE) {
      free_jnt = j;
      break;
    }
  }
  int base_id = mj_name2id(m.get(), mjOBJ_BODY, "base_link");
  if (base_id < 0 && free_jnt >= 0) {
    base_id = m->jnt_bodyid[free_jnt];
  }
  const int imu_site_id = mj_name2id(m.get(), mjOBJ_SITE, "imu");
  if (free_jnt < 0 || base_id < 0 || imu_site_id < 0) {
    std::cerr << "Missing freejoint (" << free_jnt << "), base_link (" << base_id
              << "), or imu site (" << imu_site_id << ")\n";
    return 1;
  }
  const int free_qpos_adr = m->jnt_qposadr[free_jnt];
  const double imu_local[3] = {
      m->site_pos[3 * imu_site_id + 0],
      m->site_pos[3 * imu_site_id + 1],
      m->site_pos[3 * imu_site_id + 2],
  };

  std::array<int, 12> hw_qpos_adr{};
  std::array<std::string, 12> hw_joint_names{};
  std::array<std::array<double, 2>, 12> hw_jnt_range{};
  std::array<std::array<double, 2>, 12> hw_ctrl_range{};
  for (int i = 0; i < 12; ++i) {
    const std::string aname = std::string(kSdkLegs[i / 3]) + "_" + kJointTypes[i % 3];
    const int aid = mj_name2id(m.get(), mjOBJ_ACTUATOR, aname.c_str());
    if (aid < 0) {
      std::cerr << "Missing actuator: " << aname << "\n";
      return 1;
    }
    const int jid = m->actuator_trnid[2 * aid];
    hw_qpos_adr[i] = m->jnt_qposadr[jid];
    const char* jname = mj_id2name(m.get(), mjOBJ_JOINT, jid);
    hw_joint_names[i] = (jname && jname[0]) ? std::string(jname) : (aname + "_joint");
    if (m->jnt_limited[jid]) {
      hw_jnt_range[i] = {m->jnt_range[2 * jid], m->jnt_range[2 * jid + 1]};
    } else {
      hw_jnt_range[i] = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
    if (m->actuator_ctrllimited[aid]) {
      hw_ctrl_range[i] = {m->actuator_ctrlrange[2 * aid], m->actuator_ctrlrange[2 * aid + 1]};
    } else {
      hw_ctrl_range[i] = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
  }

  std::array<int, kNumFeet> foot_geom_id{};
  std::array<double, kNumFeet> foot_radius{};
  for (int f = 0; f < kNumFeet; ++f) {
    foot_geom_id[f] = mj_name2id(m.get(), mjOBJ_GEOM, kFootNames[f]);
    if (foot_geom_id[f] < 0) {
      std::cerr << "Missing foot geom: " << kFootNames[f] << "\n";
      return 1;
    }
    foot_radius[f] = m->geom_size[3 * foot_geom_id[f]];
  }

  auto print_summary = [&](std::size_t n_frames) {
    std::printf("{\"mujoco_version\":\"%s\",\"n_frames\":%zu,\"n_terrain_geoms\":%zu,"
                "\"n_geoms\":%d,\"n_bodies\":%d,\"n_joints\":%d,\"n_actuators\":%d,"
                "\"imu_local_pos\":[%.6f,%.6f,%.6f],\"foot_radii\":[%.4f,%.4f,%.4f,%.4f],"
                "\"joint_names_hw\":[",
                mj_versionString(), n_frames, terrain_geoms.size(),
                static_cast<int>(m->ngeom), static_cast<int>(m->nbody),
                static_cast<int>(m->njnt), static_cast<int>(m->nu),
                imu_local[0], imu_local[1], imu_local[2],
                foot_radius[0], foot_radius[1], foot_radius[2], foot_radius[3]);
    for (int i = 0; i < 12; ++i) {
      if (i) std::printf(",");
      std::printf("\"%s\"", json_escape(hw_joint_names[i]).c_str());
    }
    std::printf("],\"joint_limits_hw\":[");
    for (int i = 0; i < 12; ++i) {
      if (i) std::printf(",");
      if (std::isfinite(hw_jnt_range[i][0]) && std::isfinite(hw_jnt_range[i][1])) {
        std::printf("[%.6f,%.6f]", hw_jnt_range[i][0], hw_jnt_range[i][1]);
      } else {
        std::printf("null");
      }
    }
    std::printf("],\"ctrl_limits_hw\":[");
    for (int i = 0; i < 12; ++i) {
      if (i) std::printf(",");
      if (std::isfinite(hw_ctrl_range[i][0]) && std::isfinite(hw_ctrl_range[i][1])) {
        std::printf("[%.6f,%.6f]", hw_ctrl_range[i][0], hw_ctrl_range[i][1]);
      } else {
        std::printf("null");
      }
    }
    std::printf("]}\n");
  };

  std::unique_ptr<mjData, decltype(&mj_deleteData)> d(mj_makeData(m.get()), mj_deleteData);
  if (validate_only) {
    mj_forward(m.get(), d.get());
    print_summary(0);
    return 0;
  }

  // Ordered robot bodies for optional 3D scene & per-frame pose export (base_id always index 0).
  std::vector<int> robot_bodies;
  robot_bodies.push_back(base_id);
  for (int b = 1; b < m->nbody; ++b) {
    if (b == base_id) continue;
    if (m->body_weldid[b] == 0) continue;
    if (m->body_geomnum[b] <= 0) continue;
    robot_bodies.push_back(b);
  }

  if (!export_scene_3d_dir.empty()) {
    if (!export_scene_3d(m.get(), d.get(), base_id, foot_geom_id, robot_bodies, export_scene_3d_dir)) {
      return 1;
    }
  }

  // Read input frames.
  std::ifstream fin(input_path, std::ios::binary);
  if (!fin) {
    std::cerr << "Failed to open input: " << input_path << "\n";
    return 1;
  }
  fin.seekg(0, std::ios::end);
  const std::size_t nbytes = static_cast<std::size_t>(fin.tellg());
  fin.seekg(0, std::ios::beg);
  if (nbytes % sizeof(InputFrame) != 0) {
    std::cerr << "Input byte size " << nbytes << " is not a multiple of InputFrame ("
              << sizeof(InputFrame) << ")\n";
    return 1;
  }
  const std::size_t n_frames = nbytes / sizeof(InputFrame);
  std::vector<InputFrame> frames(n_frames);
  if (n_frames > 0) {
    fin.read(reinterpret_cast<char*>(frames.data()), nbytes);
  }

  std::vector<OutputFrame> outputs(n_frames);
  std::ofstream fevents(events_path);

  const bool do_body_poses = !body_poses_path.empty();
  std::vector<float> body_poses;
  if (do_body_poses) {
    body_poses.assign(n_frames * robot_bodies.size() * 7, std::numeric_limits<float>::quiet_NaN());
  }
  const bool do_contact_points = !contact_points_path.empty();
  std::ofstream fcontact_pts;
  if (do_contact_points) {
    fcontact_pts.open(contact_points_path);
    if (!fcontact_pts) {
      std::cerr << "Failed to open contact points output: " << contact_points_path << "\n";
      return 1;
    }
  }

  const bool do_truth_hm = !truth_hm_path.empty();
  const int hm_cells = hm_width * 11;
  std::vector<float> truth_hm;
  if (do_truth_hm) {
    truth_hm.assign(n_frames * 2 * hm_cells, 0.0f);
    // Default every cell's missing_mask (channel 1) to 1.0 (missing) so invalid-pose frames
    // are never misread as known zero-elevation ground.
    for (std::size_t idx = 0; idx < n_frames; ++idx) {
      float* mask_dst = truth_hm.data() + idx * 2 * hm_cells + hm_cells;
      std::fill_n(mask_dst, hm_cells, 1.0f);
    }
  }

  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const mjtNum down_dir[3] = {0.0, 0.0, -1.0};
  const mjtByte ray_groups[6] = {1, 0, 0, 0, 0, 0};
  const std::size_t progress_step = std::max<std::size_t>(1, n_frames / 50);

  for (std::size_t idx = 0; idx < n_frames; ++idx) {
    if (emit_progress && (idx == 0 || (idx + 1) % progress_step == 0 || idx + 1 == n_frames)) {
      std::fprintf(stderr, "PROGRESS %zu %zu\n", idx + 1, n_frames);
      std::fflush(stderr);
    }
    const auto& in = frames[idx];
    auto& out = outputs[idx];
    std::fill_n(reinterpret_cast<double*>(&out), sizeof(OutputFrame) / sizeof(double), nan_val);

    mj_resetData(m.get(), d.get());

    // Normalize quaternion (fallback to identity if non-finite).
    double q[4] = {in.imu_quat[0], in.imu_quat[1], in.imu_quat[2], in.imu_quat[3]};
    double qn = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    const bool valid_quat = std::isfinite(qn) && qn > 1e-6;
    if (valid_quat) {
      for (int k = 0; k < 4; ++k) q[k] /= qn;
    } else {
      q[0] = 1.0; q[1] = q[2] = q[3] = 0.0;
    }

    double R[9] = {};
    mju_quat2Mat(R, q);
    double roll = 0.0, pitch = 0.0, yaw = 0.0;
    quat_wxyz_to_rpy(q, roll, pitch, yaw);
    double R_lvl[9] = {};
    rpy_level_rotmat(roll, pitch, R_lvl);

    const bool has_world = (in.valid_world_pose > 0.5) && valid_quat &&
        std::isfinite(in.imu_pos[0]) && std::isfinite(in.imu_pos[1]) && std::isfinite(in.imu_pos[2]);

    double base_pos[3] = {0.0, 0.0, 10.0};
    if (has_world) {
      double rot_imu[3] = {};
      mat3_mul_vec(R, imu_local, rot_imu);
      for (int k = 0; k < 3; ++k) {
        base_pos[k] = in.imu_pos[k] - rot_imu[k];
        out.base_pos_world[k] = base_pos[k];
      }
      if (std::isfinite(in.imu_vel[0]) && std::isfinite(in.imu_vel[1]) && std::isfinite(in.imu_vel[2])) {
        double wxr_body[3] = {0.0, 0.0, 0.0};
        if (std::isfinite(in.imu_gyro[0]) && std::isfinite(in.imu_gyro[1]) && std::isfinite(in.imu_gyro[2])) {
          cross3(in.imu_gyro, imu_local, wxr_body);
        }
        double wxr_world[3] = {};
        mat3_mul_vec(R, wxr_body, wxr_world);
        for (int k = 0; k < 3; ++k) {
          out.base_vel_world[k] = in.imu_vel[k] - wxr_world[k];
        }
        mat3_T_mul_vec(R, out.base_vel_world, out.base_vel_body);
      }
    }

    d->qpos[free_qpos_adr + 0] = base_pos[0];
    d->qpos[free_qpos_adr + 1] = base_pos[1];
    d->qpos[free_qpos_adr + 2] = base_pos[2];
    for (int k = 0; k < 4; ++k) d->qpos[free_qpos_adr + 3 + k] = q[k];

    bool valid_q = true;
    for (int j = 0; j < 12; ++j) {
      if (!std::isfinite(in.q_hw[j])) {
        valid_q = false;
        break;
      }
      d->qpos[hw_qpos_adr[j]] = in.q_hw[j];
    }

    if (!valid_q) continue;
    mj_forward(m.get(), d.get());

    // 1. Foot FK (world, base, gravity-leveled).
    for (int f = 0; f < kNumFeet; ++f) {
      const mjtNum* pw = d->geom_xpos + 3 * foot_geom_id[f];
      double rel[3] = {pw[0] - base_pos[0], pw[1] - base_pos[1], pw[2] - base_pos[2]};
      double pb[3] = {};
      mat3_T_mul_vec(R, rel, pb);
      for (int k = 0; k < 3; ++k) out.foot_pos_base[f][k] = pb[k];
      if (valid_quat) {
        double pl[3] = {};
        mat3_mul_vec(R_lvl, pb, pl);
        for (int k = 0; k < 3; ++k) out.foot_pos_level[f][k] = pl[k];
      }
      if (has_world) {
        for (int k = 0; k < 3; ++k) out.foot_pos_world[f][k] = pw[k];
      }
    }

    if (!has_world) {
      if (do_body_poses) {
        // Visual-only fallback for legacy logs lacking world base_pos:
        // rest the lowest point of ANY robot collision geom (feet when upright,
        // lidar guard / torso / legs when flipped) cleanly on z = 0.
        double min_robot_z = std::numeric_limits<double>::infinity();
        for (int g = 0; g < m->ngeom; ++g) {
          if (!isRobotGeom(m.get(), g)) continue;
          const mjtNum* gp = d->geom_xpos + 3 * g;
          const mjtNum* R = d->geom_xmat + 9 * g;
          const mjtNum* sz = m->geom_size + 3 * g;
          double hz = 0.0;
          switch (m->geom_type[g]) {
            case mjGEOM_SPHERE:
              hz = sz[0];
              break;
            case mjGEOM_BOX:
              hz = std::fabs(R[6]) * sz[0] + std::fabs(R[7]) * sz[1] + std::fabs(R[8]) * sz[2];
              break;
            case mjGEOM_CAPSULE:
              hz = std::fabs(R[8]) * sz[1] + sz[0];
              break;
            case mjGEOM_CYLINDER: {
              const double sin_t = std::sqrt(std::max(0.0, 1.0 - R[8] * R[8]));
              hz = std::fabs(R[8]) * sz[1] + sin_t * sz[0];
              break;
            }
            case mjGEOM_ELLIPSOID:
              hz = std::sqrt(
                  (R[6] * sz[0]) * (R[6] * sz[0]) +
                  (R[7] * sz[1]) * (R[7] * sz[1]) +
                  (R[8] * sz[2]) * (R[8] * sz[2]));
              break;
            default:
              hz = m->geom_rbound[g];
              break;
          }
          const double low_z = gp[2] - hz;
          if (std::isfinite(low_z) && low_z < min_robot_z) min_robot_z = low_z;
        }
        const double z_shift = std::isfinite(min_robot_z) ? (10.0 - min_robot_z) : 0.35;
        d->qpos[free_qpos_adr + 0] = 0.0;
        d->qpos[free_qpos_adr + 1] = 0.0;
        d->qpos[free_qpos_adr + 2] = z_shift;
        mj_kinematics(m.get(), d.get());
        float* dst = body_poses.data() + idx * robot_bodies.size() * 7;
        for (std::size_t bi = 0; bi < robot_bodies.size(); ++bi) {
          const int b = robot_bodies[bi];
          dst[7 * bi + 0] = static_cast<float>(d->xpos[3 * b + 0]);
          dst[7 * bi + 1] = static_cast<float>(d->xpos[3 * b + 1]);
          dst[7 * bi + 2] = static_cast<float>(d->xpos[3 * b + 2]);
          dst[7 * bi + 3] = static_cast<float>(d->xquat[4 * b + 0]);
          dst[7 * bi + 4] = static_cast<float>(d->xquat[4 * b + 1]);
          dst[7 * bi + 5] = static_cast<float>(d->xquat[4 * b + 2]);
          dst[7 * bi + 6] = static_cast<float>(d->xquat[4 * b + 3]);
        }
      }
      continue;
    }

    if (do_body_poses) {
      float* dst = body_poses.data() + idx * robot_bodies.size() * 7;
      for (std::size_t bi = 0; bi < robot_bodies.size(); ++bi) {
        const int b = robot_bodies[bi];
        dst[7 * bi + 0] = static_cast<float>(d->xpos[3 * b + 0]);
        dst[7 * bi + 1] = static_cast<float>(d->xpos[3 * b + 1]);
        dst[7 * bi + 2] = static_cast<float>(d->xpos[3 * b + 2]);
        dst[7 * bi + 3] = static_cast<float>(d->xquat[4 * b + 0]);
        dst[7 * bi + 4] = static_cast<float>(d->xquat[4 * b + 1]);
        dst[7 * bi + 5] = static_cast<float>(d->xquat[4 * b + 2]);
        dst[7 * bi + 6] = static_cast<float>(d->xquat[4 * b + 3]);
      }
    }

    // 2. Terrain height under base_link.
    {
      const mjtNum start[3] = {base_pos[0], base_pos[1], base_pos[2] + 0.5};
      int hit_geom = -1;
      const double dist = mj_ray(ray_m.get(), d.get(), start, down_dir, ray_groups, 1, -1, &hit_geom, nullptr);
      if (dist >= 0.0 && dist <= 20.0) {
        out.terrain_z_under_base = start[2] - dist;
      }
    }

    // 3. Per-foot downward terrain height, vertical clearance, and exact 3D signed distance.
    for (int f = 0; f < kNumFeet; ++f) {
      const mjtNum* pw = d->geom_xpos + 3 * foot_geom_id[f];
      const mjtNum start[3] = {pw[0], pw[1], pw[2] + 0.5};
      int hit_geom = -1;
      const double rdist = mj_ray(ray_m.get(), d.get(), start, down_dir, ray_groups, 1, -1, &hit_geom, nullptr);
      if (rdist >= 0.0 && rdist <= 20.0) {
        const double tz = start[2] - rdist;
        out.foot_terrain_z[f] = tz;
        out.foot_clearance_z[f] = (pw[2] - foot_radius[f]) - tz;
      }

      double best_d = 2.0;
      for (int tg : terrain_geoms) {
        const int gtype = m->geom_type[tg];
        const double rb = m->geom_rbound[tg];
        if (gtype != mjGEOM_PLANE && gtype != mjGEOM_HFIELD && rb > 0.0) {
          const mjtNum* tp = d->geom_xpos + 3 * tg;
          const double dx = pw[0] - tp[0];
          const double dy = pw[1] - tp[1];
          const double dz = pw[2] - tp[2];
          const double max_sep = rb + foot_radius[f] + std::max(best_d, 0.0);
          if (dx * dx + dy * dy + dz * dz > max_sep * max_sep) continue;
        }
        const double gd = mj_geomDistance(m.get(), d.get(), foot_geom_id[f], tg, best_d, nullptr);
        if (gd < best_d) {
          best_d = gd;
        }
      }
      out.foot_signed_dist[f] = best_d;
      out.foot_in_contact[f] = (best_d <= 0.004) ? 1.0 : 0.0;
      out.foot_penetration[f] = (best_d < 0.0) ? -best_d : 0.0;
    }

    // 4. Inspect active mj_forward contacts for both foot & non-foot terrain hits.
    int nonfoot_cnt = 0;
    double nonfoot_min_d = nan_val;
    std::vector<std::string> nonfoot_pairs;
    struct ContactPtRec {
      double pos[3];
      double dist;
      std::string pair;
    };
    std::vector<ContactPtRec> nonfoot_pts;
    for (int c = 0; c < d->ncon; ++c) {
      const auto& con = d->contact[c];
      const bool t1 = isTerrainGeom(m.get(), con.geom1);
      const bool t2 = isTerrainGeom(m.get(), con.geom2);
      const bool r1 = isRobotGeom(m.get(), con.geom1);
      const bool r2 = isRobotGeom(m.get(), con.geom2);
      if (!((t1 && r2) || (t2 && r1))) continue;

      const int rg = r1 ? con.geom1 : con.geom2;
      const int tg = t1 ? con.geom1 : con.geom2;

      int foot_idx = -1;
      for (int f = 0; f < kNumFeet; ++f) {
        if (rg == foot_geom_id[f]) { foot_idx = f; break; }
      }
      if (foot_idx >= 0) {
        if (con.dist < out.foot_signed_dist[foot_idx]) {
          out.foot_signed_dist[foot_idx] = con.dist;
        }
        if (con.dist <= 0.004) out.foot_in_contact[foot_idx] = 1.0;
        if (con.dist < 0.0 && -con.dist > out.foot_penetration[foot_idx]) {
          out.foot_penetration[foot_idx] = -con.dist;
        }
      } else if (con.dist <= 0.002) {
        ++nonfoot_cnt;
        if (!std::isfinite(nonfoot_min_d) || con.dist < nonfoot_min_d) nonfoot_min_d = con.dist;
        const std::string pair = safe_geom_label(m.get(), rg) + "@" + safe_geom_label(m.get(), tg);
        if (std::find(nonfoot_pairs.begin(), nonfoot_pairs.end(), pair) == nonfoot_pairs.end()) {
          nonfoot_pairs.push_back(pair);
        }
        if (do_contact_points) {
          nonfoot_pts.push_back({{con.pos[0], con.pos[1], con.pos[2]}, con.dist, pair});
        }
      }
    }
    out.nonfoot_contact_count = static_cast<double>(nonfoot_cnt);
    out.nonfoot_min_dist = nonfoot_min_d;

    if (nonfoot_cnt > 0) {
      fevents << "{\"frame\":" << idx << ",\"nonfoot_count\":" << nonfoot_cnt
              << ",\"min_dist_m\":" << nonfoot_min_d << ",\"pairs\":[";
      for (std::size_t p = 0; p < nonfoot_pairs.size(); ++p) {
        if (p) fevents << ",";
        fevents << "\"" << json_escape(nonfoot_pairs[p]) << "\"";
      }
      fevents << "]}\n";
      if (do_contact_points && !nonfoot_pts.empty()) {
        fcontact_pts << "{\"frame\":" << idx << ",\"contacts\":[";
        for (std::size_t p = 0; p < nonfoot_pts.size(); ++p) {
          if (p) fcontact_pts << ",";
          fcontact_pts << "{\"pos\":[" << nonfoot_pts[p].pos[0] << "," << nonfoot_pts[p].pos[1]
                       << "," << nonfoot_pts[p].pos[2] << "],\"dist\":" << nonfoot_pts[p].dist
                       << ",\"pair\":\"" << json_escape(nonfoot_pts[p].pair) << "\"}";
        }
        fcontact_pts << "]}\n";
      }
    }

    // 5. Optional ground-truth terrain heightmap at exact PolicyHeightMapPublisher grid.
    if (do_truth_hm) {
      const double cy = std::cos(yaw), sy = std::sin(yaw);
      float* elev_dst = truth_hm.data() + idx * 2 * hm_cells;
      float* mask_dst = elev_dst + hm_cells;
      for (int y = 0; y < 11; ++y) {
        for (int x = 0; x < hm_width; ++x) {
          const double lx = hm_origin_x + 0.1 * x;
          const double ly = -0.5 + 0.1 * y;
          const mjtNum start[3] = {
              base_pos[0] + cy * lx - sy * ly,
              base_pos[1] + sy * lx + cy * ly,
              base_pos[2] + 20.0,
          };
          int hit_geom = -1;
          const double dist = mj_ray(ray_m.get(), d.get(), start, down_dir, ray_groups, 1, -1, &hit_geom, nullptr);
          // Match PolicyHeightMap::sample channel layout [2, W, 11]: index = x * 11 + y
          const int cell_idx = x * 11 + y;
          if (dist >= 0.0 && dist <= 100.0) {
            elev_dst[cell_idx] = static_cast<float>(std::clamp(20.0 - dist, -2.0, 2.0));
            mask_dst[cell_idx] = 0.0f;
          } else {
            elev_dst[cell_idx] = 0.0f;
            mask_dst[cell_idx] = 1.0f;
          }
        }
      }
    }
  }

  std::ofstream fout(output_path, std::ios::binary);
  if (!fout) {
    std::cerr << "Failed to open output: " << output_path << "\n";
    return 1;
  }
  if (!outputs.empty()) {
    fout.write(reinterpret_cast<const char*>(outputs.data()), outputs.size() * sizeof(OutputFrame));
  }

  if (do_truth_hm) {
    std::ofstream fhm(truth_hm_path, std::ios::binary);
    if (!fhm) {
      std::cerr << "Failed to open truth_hm output: " << truth_hm_path << "\n";
      return 1;
    }
    if (!truth_hm.empty()) {
      fhm.write(reinterpret_cast<const char*>(truth_hm.data()), truth_hm.size() * sizeof(float));
    }
  }

  if (do_body_poses) {
    std::ofstream fbp(body_poses_path, std::ios::binary);
    if (!fbp) {
      std::cerr << "Failed to open body_poses output: " << body_poses_path << "\n";
      return 1;
    }
    if (!body_poses.empty()) {
      fbp.write(reinterpret_cast<const char*>(body_poses.data()), body_poses.size() * sizeof(float));
    }
  }

  // Print concise JSON metadata summary to stdout.
  print_summary(n_frames);
  return 0;
}
