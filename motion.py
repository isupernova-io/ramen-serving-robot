"""Drive the robot in MuJoCo and measure what physics gives back: how long each move takes."""
import math

import mujoco
import numpy as np

import shop

DS = 0.01          # path resample step (m)
FILLET = 0.35      # corner rounding radius (m)


def dense(pts):
    """Polyline with rounded corners, resampled every DS metres. Returns xy (N,2) and curvature (N,)."""
    pts = [np.array(p, float) for p in pts]
    if len(pts) == 1:
        return np.array([pts[0]]), np.zeros(1)
    seg = [pts[0]]
    curv_marks = []
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        u = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        v = (c - b) / (np.linalg.norm(c - b) + 1e-9)
        th = math.acos(max(-1, min(1, float(u @ v))))
        if th < 1e-3:
            continue
        d = min(FILLET * math.tan(th / 2), 0.45 * np.linalg.norm(b - a), 0.45 * np.linalg.norm(c - b))
        r = d / math.tan(th / 2)
        p1, p2 = b - u * d, b + v * d
        seg.append(p1)
        # arc from p1 to p2
        n = max(2, int(r * th / DS))
        sgn = np.sign(u[0] * v[1] - u[1] * v[0])
        nrm = np.array([-u[1], u[0]]) * sgn
        center = p1 + nrm * r
        a0 = math.atan2(p1[1] - center[1], p1[0] - center[0])
        for k in range(1, n + 1):
            ang = a0 + sgn * th * k / n
            seg.append(center + r * np.array([math.cos(ang), math.sin(ang)]))
            curv_marks.append((len(seg) - 1, 1 / r))
        seg.append(p2)
    seg.append(pts[-1])
    # resample by arc length
    seg = np.array(seg)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    total = d[-1]
    s = np.arange(0, total + 1e-9, DS)
    if s[-1] < total:
        s = np.r_[s, total]
    xy = np.c_[np.interp(s, d, seg[:, 0]), np.interp(s, d, seg[:, 1])]
    # curvature from heading change
    hd = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
    kappa = np.abs(np.gradient(hd)) / DS
    kappa = np.convolve(kappa, np.ones(5) / 5, mode='same')
    return xy, kappa


def profile(xy, kappa, vmax, amax):
    """Speed along the path: capped by vmax, by lateral acceleration on curves, and by amax to start and stop."""
    n = len(xy)
    vlim = np.minimum(vmax, np.sqrt(amax / np.maximum(kappa, 1e-6)))
    v = vlim.copy()
    v[0] = v[-1] = 0.0
    for i in range(1, n):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * amax * DS))
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * amax * DS))
    return v


class Sim:
    """One MuJoCo model reused for many drives."""

    def __init__(self, n_tray=4, guests=None, n_standing=0, n_walkers=0):
        self.m = mujoco.MjModel.from_xml_string(shop.model_xml(n_tray=n_tray, guests=guests, n_standing=n_standing,
                                                               n_walkers=n_walkers))
        self.d = mujoco.MjData(self.m)
        self.jx = self.m.joint('rx').qposadr[0]
        self.jy = self.m.joint('ry').qposadr[0]
        self.jz = self.m.joint('rz').qposadr[0]
        self.slosh = [(self.m.joint(f'sx{b}').qposadr[0], self.m.joint(f'sy{b}').qposadr[0]) for b in range(n_tray)]
        self.bowl_geom = [self.m.geom(f'bowlg{b}').id for b in range(n_tray)]
        self.soup_geom = [self.m.geom(f'soupg{b}').id for b in range(n_tray)]
        self.base = np.array(self.m.body('robot').pos[:2])

    def place(self, xy, yaw=0.0):
        self.d.qpos[self.jx] = xy[0] - self.base[0]
        self.d.qpos[self.jy] = xy[1] - self.base[1]
        self.d.qpos[self.jz] = yaw
        self.d.qvel[:] = 0
        for sx, sy in self.slosh:
            self.d.qpos[sx] = self.d.qpos[sy] = 0
        mujoco.mj_forward(self.m, self.d)

    def pos(self):
        return self.base + np.array([self.d.qpos[self.jx], self.d.qpos[self.jy]])

    def show_bowls(self, n):
        for b in range(len(self.bowl_geom)):
            a = 1.0 if b < n else 0.0
            self.m.geom_rgba[self.bowl_geom[b], 3] = a
            self.m.geom_rgba[self.soup_geom[b], 3] = a

    def _run(self, ctrl_fn, until_fn, n_bowls, on_frame, frame_dt, state):
        """Step physics with ctrl_fn(t) until until_fn(t). Tracks slosh peak and frames in state."""
        m, d = self.m, self.d
        h = m.opt.timestep
        t = 0.0
        while True:
            ctrl_fn(t)
            mujoco.mj_step(m, d)
            t += h
            state['clock'] += h
            for b in range(n_bowls):
                sx, sy = self.slosh[b]
                state['peak'] = max(state['peak'], math.hypot(d.qpos[sx], d.qpos[sy]))
            if on_frame and state['clock'] >= state['next_frame']:
                on_frame(state['clock'])
                state['next_frame'] += frame_dt
            if until_fn(t):
                return t

    def turn(self, yaw_goal, n_bowls, state, on_frame=None, frame_dt=1 / 30, wmax=1.2, alpha=2.0):
        """Rotate in place (a serving robot turns before it drives) with a smooth yaw profile."""
        y0 = self.d.qpos[self.jz]
        dy = (yaw_goal - y0 + math.pi) % (2 * math.pi) - math.pi
        if abs(dy) < 0.02:
            return 0.0
        # trapezoid on yaw angle
        tacc = wmax / alpha
        if abs(dy) < wmax * tacc:
            tacc = math.sqrt(abs(dy) / alpha); wpk = alpha * tacc; tcruise = 0.0
        else:
            wpk = wmax; tcruise = (abs(dy) - wmax * tacc) / wmax
        T = 2 * tacc + tcruise
        sgn = math.copysign(1, dy)
        here = self.pos().copy()

        def ang(t):
            t = min(t, T)
            if t < tacc:
                a = 0.5 * alpha * t * t
            elif t < tacc + tcruise:
                a = 0.5 * alpha * tacc ** 2 + wpk * (t - tacc)
            else:
                tr = T - t
                a = abs(dy) - 0.5 * alpha * tr * tr
            return y0 + sgn * a

        def ctrl(t):
            self.d.ctrl[0], self.d.ctrl[1] = 2.0 * (here - self.pos())
            self.d.ctrl[2] = ang(t)
        return self._run(ctrl, lambda t: t > T + 0.15, n_bowls, on_frame, frame_dt, state)

    def wait(self, seconds, n_bowls, state, on_frame=None, frame_dt=1 / 30):
        here, yaw = self.pos().copy(), self.d.qpos[self.jz]

        def ctrl(t):
            self.d.ctrl[0], self.d.ctrl[1] = 2.0 * (here - self.pos())
            self.d.ctrl[2] = yaw
        return self._run(ctrl, lambda t: t >= seconds, n_bowls, on_frame, frame_dt, state)

    def new_state(self):
        return {'peak': 0.0, 'clock': 0.0, 'next_frame': 0.0}

    def go(self, path, vmax, amax, n_bowls, state=None, on_frame=None, frame_dt=1 / 30):
        """Turn toward the path, then drive it. Returns (seconds, slosh peak) for this leg."""
        state = state or self.new_state()
        p0 = state['peak']; state['peak'] = 0.0
        t = 0.0
        if len(path) >= 2:
            xy, _ = dense(path)
            k = min(len(xy) - 1, 20)
            hd = math.atan2(xy[k][1] - xy[0][1], xy[k][0] - xy[0][0])
            t += self.turn(hd, n_bowls, state, on_frame, frame_dt)
            t += self.drive(path, vmax, amax, n_bowls, state, on_frame, frame_dt)
        peak = state['peak']; state['peak'] = max(p0, peak)
        return t, peak

    def drive(self, path, vmax, amax, n_bowls, state, on_frame=None, frame_dt=1 / 30, settle=0.4):
        """Follow path. Returns (time to arrive, max slosh offset over carried bowls)."""
        xy, kappa = dense(path)
        v = profile(xy, kappa, vmax, amax)
        dt_seg = DS / np.maximum((v[1:] + v[:-1]) / 2, 1e-3)
        t_ref = np.r_[0, np.cumsum(dt_seg)]
        heading = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
        yaw0 = self.d.qpos[self.jz]
        heading = heading - heading[0] + yaw0 + ((heading[0] - yaw0 + math.pi) % (2 * math.pi) - math.pi)
        T = t_ref[-1]

        def ctrl(t):
            tt = min(t, T)
            k = int(np.searchsorted(t_ref, tt))
            k = min(max(k, 1), len(xy) - 1)
            w = (tt - t_ref[k - 1]) / max(t_ref[k] - t_ref[k - 1], 1e-9)
            target = xy[k - 1] * (1 - w) + xy[k] * w
            vref = v[k - 1] * (1 - w) + v[k] * w
            tang = xy[k] - xy[k - 1]
            tang = tang / (np.linalg.norm(tang) + 1e-9)
            cmd = vref * tang + 2.0 * (target - self.pos())
            if t > T:
                cmd = 2.0 * (xy[-1] - self.pos())
            self.d.ctrl[0], self.d.ctrl[1] = cmd
            self.d.ctrl[2] = heading[k - 1] * (1 - w) + heading[k] * w

        def done(t):
            return (t > T + settle and np.linalg.norm(self.pos() - xy[-1]) < 0.03) or t > T + 10
        return self._run(ctrl, done, n_bowls, on_frame, frame_dt, state)
