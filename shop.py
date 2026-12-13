"""The ramen shop and its serving robot: layout, MuJoCo model, and aisle paths.

Everything here is an assumption for a fictional shop, stated once so every other file uses the same numbers.
"""
import heapq
import math

import numpy as np

# ---- Shop layout (metres). x runs from the kitchen counter (left) to the door (right). ----
SHOP_W, SHOP_H = 15.0, 7.0                 # floor size
COUNTER = (-6.6, 0.0)                      # where the robot picks up bowls
TABLE_XS = [-4.6, -2.6, -0.6, 1.4, 3.4, 5.4]   # 6 columns of tables
TABLE_YS = [-1.45, 1.45]                   # 2 rows, one on each side of the centre aisle
TABLES = [(x, y) for y in TABLE_YS for x in TABLE_XS]   # 12 tables, 4 seats each = 48 seats
TABLE_HALF = 0.45                          # tables are 0.9 m square
TABLE_TOP = 0.74
SEATS_PER_TABLE = 4

# ---- Robot ----
ROBOT_R = 0.28                             # base radius
TRAY_Z = 0.95                              # tray height
TRAY_SLOTS = [(0.10, 0.11), (0.10, -0.11), (-0.12, 0.11), (-0.12, -0.11)]  # up to 4 bowls on the tray
SPEED = 0.8                                # m/s: a typical serving-robot top speed indoors
ACCEL = 0.6                                # m/s^2: gentle starts and stops

# ---- Soup slosh: first sloshing mode of a bowl as a spring-mass (a standard equivalent model) ----
BOWL_R = 0.085                             # bowl inner radius
SOUP_DEPTH = 0.05
G = 9.81
_k = 1.841 / BOWL_R                        # first mode wavenumber for a round container
SLOSH_OMEGA = math.sqrt(G * _k * math.tanh(_k * SOUP_DEPTH))   # rad/s (about 13.6, about 2.2 Hz)
SLOSH_ZETA = 0.06                          # light damping: soup with noodles
SLOSH_MASS = 0.25                          # kg of soup that moves
SPILL_AT = 0.016                           # m: slosh mass offset at which soup goes over the rim

# ---- Aisles: the robot drives only along these lanes, in 4 directions (no diagonals) ----
# Chairs sit above and below each table, so an open aisle runs on every side of every table:
# each table can be reached by more than one way, and the robot can detour when an aisle is blocked.
LANE_X = [-5.6, -3.6, -1.6, 0.4, 2.4, 4.4, 6.4]   # aisles between the table columns (counter side to door side)
LANE_Y = [-2.9, 0.0, 2.9]                  # aisles along the walls and down the middle
ROW_Y = [-1.45, 1.45]                      # where the robot stops beside a table (in a column aisle)
PICK = (-6.2, 0.0)                         # where the robot waits at the kitchen counter


def _lane_graph():
    nodes = [PICK] + [(x, y) for x in LANE_X for y in sorted(LANE_Y + ROW_Y)]
    idx = {n: k for k, n in enumerate(nodes)}
    edges = [(idx[PICK], idx[(LANE_X[0], 0.0)])]
    ys = sorted(LANE_Y + ROW_Y)
    for x in LANE_X:                                       # up and down every column aisle
        for y0, y1 in zip(ys, ys[1:]):
            edges.append((idx[(x, y0)], idx[(x, y1)]))
    for y in LANE_Y:                                       # along the wall aisles and the middle aisle
        for x0, x1 in zip(LANE_X, LANE_X[1:]):
            edges.append((idx[(x0, y)], idx[(x1, y)]))
    return nodes, edges


NODES, EDGES = _lane_graph()
NODE = {n: k for k, n in enumerate(NODES)}


def stops(i):
    """The two lane nodes where the robot can stop to serve table i: left and right of the table."""
    tx, ty = TABLES[i]
    return [NODE[(round(tx - 1.0, 2), ty)], NODE[(round(tx + 1.0, 2), ty)]]


def busy(e):
    """How likely guests are to stand on an aisle: the middle and between tables more than along the walls."""
    (x0, y0), (x1, y1) = NODES[EDGES[e][0]], NODES[EDGES[e][1]]
    if e == 0:
        return 0.0                                         # the counter area is for staff
    return 0.25 if abs(y0) > 2 or abs(y1) > 2 else 1.0


# ---------------- MuJoCo model ----------------
# Colours follow the channel palette (bg #FBF3E4, steel #CBD1D9, navy #1C2B5A, red #E2533B, blue #3E7BD6 ...)
COL = {
    'sky': '0.984 0.953 0.894', 'floor1': '0.88 0.81 0.69', 'floor2': '0.84 0.76 0.64',
    'wall': '1 0.99 0.97 1', 'table': '0.80 0.60 0.40 1', 'table_on': '0.24 0.61 0.42 1',
    'chair': '0.55 0.38 0.25 1', 'counter': '0.89 0.33 0.23 1', 'counter_top': '1 0.99 0.97 1',
    'robot': '0.80 0.82 0.85 1', 'robot_head': '1 1 1 1', 'robot_dark': '0.11 0.17 0.35 1',
    'eye': '0.24 0.48 0.84 1', 'antenna': '0.89 0.33 0.23 1', 'bowl': '1 1 1 1', 'soup': '0.91 0.64 0.23 1',
    'skin': '0.96 0.84 0.72 1', 'hair': '0.23 0.21 0.20 1', 'pants': '0.23 0.28 0.38 1',
}
SHIRTS = ['0.24 0.48 0.84 1', '0.95 0.71 0.25 1', '0.24 0.61 0.42 1', '0.89 0.33 0.23 1',
          '0.11 0.17 0.35 1', '0.55 0.45 0.75 1']


def model_xml(n_tray=4, guests=None, n_standing=0, n_walkers=0):
    """guests: seat counts per table to draw seated guests (named sg{table}_{seat}_{part} so the replay can hide
    them until they arrive); n_standing: children standing in the aisles; n_walkers: guests walking in from the door."""
    guests = guests or [0] * len(TABLES)
    W, H = SHOP_W / 2, SHOP_H / 2
    g = []
    # walls: a back wall and a left wall behind the counter; the near sides stay open for the camera
    g.append(f'<geom type="box" pos="0 {H + 0.05} 0.6" size="{W + 0.1} 0.05 0.6" rgba="{COL["wall"]}"/>')
    g.append(f'<geom type="box" pos="{-W - 0.05} 0 0.6" size="0.05 {H + 0.1} 0.6" rgba="{COL["wall"]}"/>')
    # windows with the view along the far end of the back wall, and the door mat at the entrance (right end)
    for wx in (1.4, 3.4, 5.4):
        g.append(f'<geom type="box" pos="{wx} {H - 0.005} 0.78" size="0.8 0.02 0.34" rgba="0.62 0.80 0.93 1"/>')
        g.append(f'<geom type="box" pos="{wx} {H - 0.03} 0.78" size="0.02 0.02 0.34" rgba="1 0.99 0.97 1"/>')
    g.append(f'<geom name="door" type="box" pos="{W - 0.35} 0 0.004" size="0.3 0.75 0.004" rgba="{COL["robot_dark"]}"/>')
    # counter
    cx, cy = COUNTER
    g.append(f'<geom name="counter" type="box" pos="{cx - 0.45} {cy} 0.48" size="0.3 1.6 0.48" rgba="{COL["counter"]}"/>')
    g.append(f'<geom type="box" pos="{cx - 0.45} {cy} 0.98" size="0.33 1.65 0.02" rgba="{COL["counter_top"]}"/>')
    # kitchen bowls waiting on the counter (shown/hidden by the replay)
    for k in range(6):
        g.append(f'<geom name="ready{k}" type="cylinder" pos="{cx - 0.4} {cy - 0.75 + k * 0.3} 1.03" size="{BOWL_R + 0.01} 0.03" rgba="1 1 1 0"/>')
    for i, (tx, ty) in enumerate(TABLES):
        g.append(f'<geom name="table{i}" type="box" pos="{tx} {ty} {TABLE_TOP - 0.02}" size="{TABLE_HALF} {TABLE_HALF} 0.02" rgba="{COL["table"]}"/>')
        g.append(f'<geom type="cylinder" pos="{tx} {ty} {TABLE_TOP / 2 - 0.03}" size="0.06 {TABLE_TOP / 2 - 0.03}" rgba="{COL["robot_dark"]}"/>')
        seats = [(-1, -0.22), (-1, 0.22), (1, -0.22), (1, 0.22)]   # (side, dx): chairs below and above the table
        for s, (side, dx) in enumerate(seats):
            sx_, sy_ = tx + dx, ty + side * (TABLE_HALF + 0.25)
            # chair: seat, base, and a backrest on the far side from the table
            g.append(f'<geom type="box" pos="{sx_} {sy_} 0.44" size="0.17 0.17 0.025" rgba="{COL["chair"]}"/>')
            g.append(f'<geom type="box" pos="{sx_} {sy_} 0.21" size="0.13 0.13 0.21" rgba="{COL["chair"]}"/>')
            g.append(f'<geom type="box" pos="{sx_} {sy_ + side * 0.16} 0.72" size="0.17 0.02 0.27" rgba="{COL["chair"]}"/>')
            if s < guests[i]:
                shirt = SHIRTS[(3 * i + s) % len(SHIRTS)]
                f = -side                                   # facing the table
                hy = sy_ + side * 0.03
                for dx2 in (-0.075, 0.075):
                    g.append(f'<geom name="sg{i}_{s}_{len(g)}" type="capsule" fromto="{sx_ + dx2} {hy} 0.53 {sx_ + dx2} {hy + f * 0.32} 0.53" size="0.065" rgba="{COL["pants"]}"/>')
                    g.append(f'<geom name="sg{i}_{s}_{len(g)}" type="capsule" fromto="{sx_ + dx2} {hy + f * 0.32} 0.53 {sx_ + dx2} {hy + f * 0.34} 0.06" size="0.055" rgba="{COL["pants"]}"/>')
                g.append(f'<geom name="sg{i}_{s}_{len(g)}" type="capsule" fromto="{sx_} {hy} 0.6 {sx_} {hy + f * 0.03} 0.98" size="0.15" rgba="{shirt}"/>')
                for dx2 in (-0.17, 0.17):
                    g.append(f'<geom name="sg{i}_{s}_{len(g)}" type="capsule" fromto="{sx_ + dx2} {hy + f * 0.02} 1.0 {sx_ + dx2 * 0.8} {hy + f * 0.30} 0.80" size="0.05" rgba="{shirt}"/>')
                g.append(f'<geom name="sg{i}_{s}_{len(g)}" type="sphere" pos="{sx_} {hy + f * 0.05} 1.25" size="0.12" rgba="{COL["skin"]}"/>')
                g.append(f'<geom name="sg{i}_{s}_{len(g)}" type="sphere" pos="{sx_} {hy + f * 0.02} 1.29" size="0.115" rgba="{COL["hair"]}"/>')
            # served bowl on the table, hidden until served
            bx, by = tx + dx, ty + side * 0.22
            g.append(f'<geom name="served{i}_{s}" type="cylinder" pos="{bx} {by} {TABLE_TOP + 0.035}" size="{BOWL_R + 0.01} 0.035" rgba="1 1 1 0"/>')
    # children standing in the aisles (moved by the replay; parked under the floor when not standing)
    for k in range(n_standing):
        shirt = SHIRTS[(k * 5 + 2) % len(SHIRTS)]
        g.append(f'''
    <body name="stand{k}" mocap="true" pos="0 0 -5">
      <geom type="capsule" fromto="-0.045 0 0.04 -0.045 0 0.4" size="0.04" rgba="{COL['pants']}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0.045 0 0.04 0.045 0 0.4" size="0.04" rgba="{COL['pants']}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 0.45 0 0 0.68" size="0.10" rgba="{shirt}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="-0.12 0 0.72 -0.13 0 0.45" size="0.03" rgba="{shirt}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0.12 0 0.72 0.13 0 0.45" size="0.03" rgba="{shirt}" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0 0 0.88" size="0.105" rgba="{COL['skin']}" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0 -0.025 0.92" size="0.10" rgba="{COL['hair']}" contype="0" conaffinity="0"/>
    </body>''')
    # guests walking in from the door (moved by the replay; parked under the floor until they come in)
    for k in range(n_walkers):
        shirt = SHIRTS[(3 * (k // 4) + k % 4) % len(SHIRTS)]
        g.append(f'''
    <body name="walk{k}" mocap="true" pos="0 0 -5">
      <geom type="capsule" fromto="-0.08 0 0.05 -0.08 0 0.8" size="0.065" rgba="{COL['pants']}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0.08 0 0.05 0.08 0 0.8" size="0.065" rgba="{COL['pants']}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 0.85 0 0 1.35" size="0.17" rgba="{shirt}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="-0.22 0 1.4 -0.24 0 0.85" size="0.05" rgba="{shirt}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0.22 0 1.4 0.24 0 0.85" size="0.05" rgba="{shirt}" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0 0 1.65" size="0.13" rgba="{COL['skin']}" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0 -0.03 1.70" size="0.125" rgba="{COL['hair']}" contype="0" conaffinity="0"/>
    </body>''')
    # robot: base on x, y slides and a yaw hinge; tray on top; bowls with slosh masses
    bowls = []
    for b in range(n_tray):
        px, py = TRAY_SLOTS[b]
        bowls.append(f'''
      <body name="bowl{b}" pos="{px} {py} {TRAY_Z + 0.03}">
        <geom name="bowlg{b}" type="cylinder" size="{BOWL_R + 0.01} 0.035" rgba="{COL['bowl']}" contype="0" conaffinity="0" mass="0.4"/>
        <body name="soup{b}" pos="0 0 0.03">
          <joint name="sx{b}" type="slide" axis="1 0 0" stiffness="{SLOSH_MASS * SLOSH_OMEGA ** 2:.3f}" damping="{2 * SLOSH_ZETA * SLOSH_MASS * SLOSH_OMEGA:.4f}" range="-0.05 0.05" limited="true"/>
          <joint name="sy{b}" type="slide" axis="0 1 0" stiffness="{SLOSH_MASS * SLOSH_OMEGA ** 2:.3f}" damping="{2 * SLOSH_ZETA * SLOSH_MASS * SLOSH_OMEGA:.4f}" range="-0.05 0.05" limited="true"/>
          <geom name="soupg{b}" type="sphere" size="0.05" rgba="{COL['soup']}" contype="0" conaffinity="0" mass="{SLOSH_MASS}"/>
        </body>
      </body>''')
    robot = f'''
    <body name="robot" pos="{COUNTER[0] + 0.6} {COUNTER[1]} 0">
      <joint name="rx" type="slide" axis="1 0 0" damping="5"/>
      <joint name="ry" type="slide" axis="0 1 0" damping="5"/>
      <joint name="rz" type="hinge" axis="0 0 1" damping="2"/>
      <geom type="cylinder" pos="0 0 0.12" size="{ROBOT_R} 0.1" rgba="{COL['robot_dark']}" mass="30" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 0.5" size="0.17 0.2 0.3" rgba="{COL['robot']}" mass="8" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.235" size="{ROBOT_R + 0.005} 0.015" rgba="{COL['antenna']}" mass="0" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 {TRAY_Z - 0.01}" size="0.30 0.012" rgba="{COL['robot_dark']}" mass="1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.05 0 1.25" size="0.15 0.17 0.13" rgba="{COL['robot_head']}" mass="2" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0.2 0.07 1.27" size="0.035" rgba="{COL['eye']}" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0.2 -0.07 1.27" size="0.035" rgba="{COL['eye']}" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0.05 0 1.38 0.05 0 1.5" size="0.012" rgba="{COL['robot_dark']}" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0.05 0 1.52" size="0.03" rgba="{COL['antenna']}" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 {TRAY_Z - 0.2}" size="0.03 0.03 0.2" rgba="{COL['robot_dark']}" contype="0" conaffinity="0"/>
      {''.join(bowls)}
    </body>'''
    return f'''<mujoco model="ramen_serving">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1920" offheight="1080"/><quality shadowsize="4096"/>
    <headlight ambient="0.33 0.33 0.33" diffuse="0.3 0.3 0.3" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="flat" rgb1="{COL['sky']}" rgb2="{COL['sky']}" width="32" height="32"/>
    <texture name="tiles" type="2d" builtin="checker" rgb1="{COL['floor1']}" rgb2="{COL['floor2']}" width="256" height="256"/>
    <material name="floor" texture="tiles" texrepeat="15 7" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light directional="true" pos="2 -3 8" dir="-0.25 0.35 -1" diffuse="0.5 0.5 0.47" specular="0.1 0.1 0.1"/>
    <light directional="true" pos="-2 3 8" dir="0.2 -0.3 -1" diffuse="0.2 0.2 0.2" castshadow="false"/>
    <geom type="plane" size="{W + 0.1} {H + 0.1} 0.1" material="floor"/>
    <geom type="box" pos="0 0 -0.06" size="30 30 0.05" rgba="{COL['sky']} 1"/>
    <camera name="top" pos="0 0 16" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <camera name="angle" pos="0.05 -8.5 8.15" xyaxes="1 0 0 0 0.69 0.72" fovy="39"/>
    {''.join(g)}
    {robot}
  </worldbody>
  <actuator>
    <velocity name="vx" joint="rx" kv="400" forcerange="-200 200"/>
    <velocity name="vy" joint="ry" kv="400" forcerange="-200 200"/>
    <position name="yaw" joint="rz" kp="300" kv="40"/>
  </actuator>
</mujoco>'''


if __name__ == '__main__':
    import mujoco
    from PIL import Image
    print(len(NODES), 'lane nodes', len(EDGES), 'aisle pieces')
    m = mujoco.MjModel.from_xml_string(model_xml(guests=[4, 4, 3, 4, 4, 3, 0, 0, 4, 4, 0, 0], n_standing=3))
    d = mujoco.MjData(m)
    for k, e in enumerate([5, 20, 30]):
        (x0, y0), (x1, y1) = NODES[EDGES[e][0]], NODES[EDGES[e][1]]
        d.mocap_pos[k] = [(x0 + x1) / 2, (y0 + y1) / 2, 0]
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 1080, 1920)
    for cam in ['top', 'angle']:
        r.update_scene(d, cam)
        Image.fromarray(r.render()).save(f'_shop_{cam}.png')
    print('saved')
