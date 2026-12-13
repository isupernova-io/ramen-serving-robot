"""Step 4: play one lunch with real physics in MuJoCo and render it as a video.

Every move is driven in the physics engine (not the world model). The group walks in from the door and sits down;
children standing in the aisles appear where the Monte Carlo crowd data put them; the robot stops, says "excuse me"
(this week: "for your safety, please take a seat!"), waits, or takes another aisle. The robot greets the group at the
door; this week it also makes the announcements in planner.TALK.
"""
import math
import os
import sys

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import motion
import planner as P
import shop

FRAME_DT = 0.4        # seconds of shop time per video frame (30 fps -> 12x speed while the robot moves)
SKIP = 8              # while the robot only waits at the counter, keep every 8th frame (96x)
W, H = 1280, 720
N_STAND = max(P.STANDING)
N_WALK = 30          # most guests in a group
WALK_SPEED, WALK_GAP = 1.1, 0.7   # m/s, and seconds between guests coming in at the door
DOOR = (shop.SHOP_W / 2 - 0.4, 0.0)
# colour for each dish on the menu (Buldak, Shin ramyun, tteok-mandu, tonkotsu)
DISH_RGB = [(0.95, 0.42, 0.08), (0.70, 0.10, 0.10), (0.95, 0.82, 0.35), (0.62, 0.48, 0.32)]
INK, RED, LINE = (32, 41, 58), (226, 83, 59), (214, 206, 192)


class PhysicsLegs:
    """Same drive() call as planner.Legs, but the robot drives in MuJoCo; poses are recorded for the video."""

    def __init__(self, sim, base):
        self.sim, self.base = sim, base
        self.state = sim.new_state()
        self.frames = []          # (clock, qpos)
        self.compare = []         # (world model seconds, physics seconds) for every move

    def _rec(self, clock):
        self.frames.append((clock, self.sim.d.qpos.copy()))

    def drive(self, a, b, turn, bowls, t=None):
        gap = t - self.state['clock'] if t is not None else 0
        if gap > 0:                                   # standing still (loading, serving, asking)
            self.sim.wait(gap, bowls, self.state, self._rec, FRAME_DT)
        pred = self.base.drive(a, b, turn, bowls)
        self.sim.show_bowls(bowls)
        s, _ = self.sim.go([shop.NODES[a], shop.NODES[b]], shop.SPEED, shop.ACCEL, bowls,
                           self.state, self._rec, FRAME_DT)
        self.compare.append((pred, s))
        return s


def font(size):
    for f in ['arialbd.ttf', 'arial.ttf', 'DejaVuSans-Bold.ttf']:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def box(d, xy, r=14):
    d.rounded_rectangle(xy, r, fill=(255, 255, 255, 235), outline=LINE, width=2)


class Replay:
    """One lunch with one robot setting, driven in MuJoCo. draw(clock) gives the picture at any shop time."""

    def __init__(self, lunch, plan, title, camera='angle'):
        self.lunch, self.title, self.camera = lunch, title, camera
        self.guests = len(lunch.seat)
        counts = [int(np.sum(lunch.seat == i)) for i in range(len(shop.TABLES))]
        self.sim = sim = motion.Sim(n_tray=4, guests=counts, n_standing=N_STAND, n_walkers=N_WALK)
        sim.place(P.DOOR_STOP, math.pi)            # the robot greets the group at the door
        legs = PhysicsLegs(sim, P.Legs())
        log = []
        self.m = P.simulate(plan, lunch, legs, log=log)
        self.compare = np.array(legs.compare)
        tail = log.pop()
        self.served, self.ready, self.pickup, eps = tail['served'], tail['ready'], tail['pickup'], tail['eps']
        self.episodes = [ep for lst in eps.values() for ep in lst]
        self.ep_edge = {ep[3]: e for e, lst in eps.items() for ep in lst}
        self.asks = [mv for tr in log for mv in tr['moves'] if mv[0] == 'ask']
        self.trips = [(tr['t0'], tr['bowls']) for tr in log]
        self.frames = legs.frames
        self.clocks = np.array([c for c, _ in self.frames])
        self.first = min(t0 - P.LOAD_S * len(b) for t0, b in self.trips if b)
        self.ask_word = '"take a seat"' if 'sit' in lunch.talk else '"excuse me"'
        self.done_t = float(np.max(self.served))

        model = sim.m
        self.r = mujoco.Renderer(model, H, W)
        self.served_geoms, slot = {}, {i: 0 for i in range(len(shop.TABLES))}
        for g in np.argsort(lunch.order_t, kind='stable'):
            tb = int(lunch.seat[g])
            self.served_geoms[g] = model.geom(f'served{tb}_{slot[tb]}').id
            slot[tb] += 1
        self.ready_geoms = [model.geom(f'ready{k}').id for k in range(6)]
        self.stand_ids = [model.body(f'stand{k}').mocapid[0] for k in range(N_STAND)]
        self.table_wood = [float(v) for v in shop.COL['table'].split()]
        # the group walks in: door -> down the middle aisle -> up the aisle beside the table -> chair
        names = [model.geom(k).name for k in range(model.ngeom)]
        self.walk_ids, self.walk_path, self.seated_geoms = [], [], []
        slot = {i: 0 for i in range(len(shop.TABLES))}
        seats = [(-1, -0.22), (-1, 0.22), (1, -0.22), (1, 0.22)]
        for rank, g in enumerate(np.argsort(lunch.order_t, kind='stable')):
            tb = int(lunch.seat[g]); s_ = slot[tb]; slot[tb] += 1
            tx, ty = shop.TABLES[tb]
            side, dx = seats[s_]
            cy = ty + side * (shop.TABLE_HALF + 0.25)
            lane = tx + 1.0
            pts = [DOOR, (lane, 0.0), (lane, cy), (tx + dx, cy)]
            t = rank * WALK_GAP
            path = [(t, pts[0])]
            for p0, p1 in zip(pts, pts[1:]):
                t += math.dist(p0, p1) / WALK_SPEED
                path.append((t, p1))
            self.walk_path.append(path)
            self.seated_geoms.append([k for k, nm in enumerate(names) if nm.startswith(f'sg{tb}_{s_}_')])
            if rank < N_WALK:
                body = model.body(f'walk{rank}')
                self.walk_ids.append(body.mocapid[0])
                shirt = [float(v) for v in shop.SHIRTS[(3 * tb + s_) % len(shop.SHIRTS)].split()]
                for k in range(body.geomadr[0] + 2, body.geomadr[0] + 5):
                    model.geom_rgba[k] = shirt
        self.seated_rgba = {k: model.geom_rgba[k].copy() for ks in self.seated_geoms for k in ks}
        self.walk_end = max(p[-1][0] for p in self.walk_path)

    def qpos(self, clock):
        k = max(0, int(np.searchsorted(self.clocks, clock, side='right')) - 1)
        return self.frames[k][1]

    def asking(self, clock):
        return [a for a in self.asks if a[4] <= clock < a[4] + a[5]]

    def moving(self, clock, dt):
        a, b = self.qpos(clock - dt), self.qpos(clock)
        sim = self.sim
        return math.dist((a[sim.jx], a[sim.jy]), (b[sim.jx], b[sim.jy])) > 0.002 or bool(self.asking(clock))

    def draw(self, clock, speed=None, counters=True):
        sim, model, data, lunch = self.sim, self.sim.m, self.sim.d, self.lunch
        served, ready, pickup, guests = self.served, self.ready, self.pickup, self.guests
        data.qpos[:] = self.qpos(clock)
        onboard = [g for t0, bowls in self.trips if t0 <= clock for g in bowls if pickup[g] == t0 and served[g] > clock]
        sim.show_bowls(len(onboard))
        for s_, g in enumerate(onboard[:4]):
            model.geom_rgba[sim.soup_geom[s_], :3] = DISH_RGB[lunch.dish[g]]
        for g, gid in self.served_geoms.items():
            model.geom_rgba[gid] = [*DISH_RGB[lunch.dish[g]], 1.0 if served[g] <= clock else 0.0]
        on_counter = sorted((g for g in range(guests) if ready[g] <= clock and not pickup[g] <= clock),
                            key=lambda g: ready[g])
        for j, gid in enumerate(self.ready_geoms):
            col = DISH_RGB[lunch.dish[on_counter[j]]] if j < len(on_counter) else (1, 1, 1)
            model.geom_rgba[gid] = [*col, 1.0 if j < len(on_counter) else 0.0]
        for i in range(len(shop.TABLES)):
            mine = np.where(lunch.seat == i)[0]
            done = len(mine) and all(served[g] <= clock for g in mine)
            model.geom_rgba[model.geom(f'table{i}').id] = [0.24, 0.61, 0.42, 1] if done else self.table_wood
        # standing guests (one figure per person, in the middle of their aisle piece)
        for mid in self.stand_ids:
            data.mocap_pos[mid] = [0, 0, -5]
        for t0, t1, _, kk, who in self.episodes:
            if t0 <= clock < t1 and who < N_STAND:
                (x0, y0), (x1, y1) = (shop.NODES[n] for n in shop.EDGES[self.ep_edge[kk]])
                data.mocap_pos[self.stand_ids[who]] = [(x0 + x1) / 2, (y0 + y1) / 2, 0]
        for j, path in enumerate(self.walk_path):
            arrived = clock >= path[-1][0]
            for k in self.seated_geoms[j]:
                model.geom_rgba[k] = self.seated_rgba[k] if arrived else [0, 0, 0, 0]
            if j < len(self.walk_ids):
                pos = [0, 0, -5]
                if path[0][0] <= clock < path[-1][0]:
                    for (t0, p0), (t1, p1) in zip(path, path[1:]):
                        if t0 <= clock < t1:
                            a = (clock - t0) / (t1 - t0)
                            pos = [p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]), 0]
                            break
                data.mocap_pos[self.walk_ids[j]] = pos
        mujoco.mj_forward(model, data)
        self.r.update_scene(data, self.camera)
        img = Image.fromarray(self.r.render())
        d = ImageDraw.Draw(img, 'RGBA')
        f_big, f_mid, f_small = font(34), font(24), font(20)
        n_served = int(np.sum(served <= clock))
        n_ordered = int(np.sum(lunch.order_t <= clock))
        n_asks = sum(1 for a in self.asks if a[4] <= clock)
        n_det = sum(1 for a in self.asks if a[4] + a[5] <= clock and a[6])
        box(d, [20, 18, 600, 132])
        d.text((38, 28), f'12:00 + {int(clock // 60):02d}:{int(clock % 60):02d}', fill=INK, font=f_big)
        d.text((38, 80), f'ordered {n_ordered}   served {n_served} / {guests}   on tray {len(onboard)}', fill=INK, font=f_mid)
        tw = int(d.textlength(self.title, font=f_mid))
        box(d, [W - tw - 56, 18, W - 20, 70])
        d.text((W - tw - 38, 28), self.title, fill=RED, font=f_mid)
        box(d, [W - 640, 80, W - 20, 124])
        x = W - 625
        for (name, *_), rgb in zip(P.MENU, DISH_RGB):
            d.ellipse([x, 93, x + 18, 111], fill=tuple(int(v * 255) for v in rgb), outline=(120, 110, 100))
            label = name.split()[0]
            d.text((x + 24, 89), label, fill=INK, font=f_small)
            x += 34 + int(d.textlength(label, font=f_small)) + 16
        if counters:
            box(d, [20, H - 62, 520, H - 22], 10)
            d.text((36, H - 56), f'{self.ask_word} {n_asks} times   other aisle {n_det} times', fill=INK, font=f_small)
        asking = self.asking(clock)
        talk = lunch.talk
        if asking:
            a = asking[0]
            msg = (P.TALK['sit'] if 'sit' in talk else 'Excuse me!') + \
                ('   (taking another aisle)' if a[6] and clock > a[4] + a[5] - 2.5 else '')
            tw = int(d.textlength(msg, font=f_mid))
            box(d, [W // 2 - tw // 2 - 20, 150, W // 2 + tw // 2 + 20, 196], 12)
            d.text((W // 2 - tw // 2, 158), msg, fill=RED, font=f_mid)
        elif ('front' in talk and clock < P.GREET_S) or ('seats' in talk and lunch.serve_t <= clock < lunch.serve_t + 8):
            msg = P.TALK['front'] if clock < P.GREET_S else P.TALK['seats']
            tw = int(d.textlength(msg, font=f_mid))
            box(d, [W // 2 - tw // 2 - 20, 150, W // 2 + tw // 2 + 20, 196], 12)
            d.text((W // 2 - tw // 2, 158), msg, fill=(61, 123, 214), font=f_mid)
        elif clock >= self.done_t:
            msg = f'All {guests} served'
            tw = int(d.textlength(msg, font=f_mid))
            box(d, [W // 2 - tw // 2 - 20, 150, W // 2 + tw // 2 + 20, 196], 12)
            d.text((W // 2 - tw // 2, 158), msg, fill=(62, 156, 107), font=f_mid)
        if speed is not None:
            box(d, [W - 150, H - 62, W - 20, H - 22], 10)
            d.text((W - 134, H - 56), f'{speed:.0f}x', fill=INK, font=f_mid)
        return img


SLOW = 1 / 3         # 4x while the group walks in


def _clock_steps(replays, start, end):
    """Shop times to show: every FRAME_DT while any robot moves, SKIP times faster while all of them wait,
    and 3 times slower while guests walk in."""
    clock, k = start, 0
    while clock <= end:
        slow = any(clock < rp.walk_end + 2 for rp in replays)
        if slow:
            yield clock, SLOW
            clock += FRAME_DT * SLOW
            continue
        busy = any(rp.moving(clock, FRAME_DT) for rp in replays if clock <= rp.done_t + 1)
        if busy or k % SKIP == 0:
            yield clock, (1 if busy else SKIP)
        clock += FRAME_DT
        k += 1


def run(lunch, plan, title, out, camera='angle'):
    """Replay one lunch (a planner.Lunch) with one robot setting. Returns (metrics, compare array, frames)."""
    rp = Replay(lunch, plan, title, camera)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    writer = imageio.get_writer(out, fps=30, codec='libx264', quality=8, macro_block_size=8)
    n = 0
    for clock, fast in _clock_steps([rp], rp.first - 6.0, rp.done_t + 4.0):
        writer.append_data(np.asarray(rp.draw(clock, FRAME_DT * 30 * fast)))
        n += 1
    writer.close()
    return rp.m, rp.compare, n


def run_side_by_side(panels, out, camera='angle', head='Same group, same seats: human fixed rules vs AI World Model'):
    """Same group, same orders, same clock: one panel per (lunch, robot setting, title).
    Starts when the group walks in. Returns a list of (metrics, compare array) and the number of frames."""
    reps = [Replay(lunch, plan, title, camera) for lunch, plan, title in panels]
    lunch = panels[0][0]
    start = 0.0
    end = max(rp.done_t for rp in reps) + 6.0
    pw, ph = 960, 540                                   # each panel; canvas is 1920 x 1080
    CW, CH = pw * len(reps), 1080
    top = 230
    f_head, f_sub, f_num, f_pct = font(44), font(28), font(40), font(34)
    GREEN_T, GREY_T = (62, 156, 107), (120, 128, 140)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    writer = imageio.get_writer(out, fps=30, codec='libx264', quality=8, macro_block_size=8)
    def frame(clock, fast):
        canvas = Image.new('RGB', (CW, CH), (246, 242, 235))
        d = ImageDraw.Draw(canvas)
        d.text(((CW - d.textlength(head, font=f_head)) // 2, 80), head, fill=INK, font=f_head)
        sub = f'{len(lunch.seat)} guests from a tour bus, {lunch.standing} children up and about   |   {FRAME_DT * 30 * fast:.0f}x'
        d.text(((CW - d.textlength(sub, font=f_sub)) // 2, 148), sub, fill=INK, font=f_sub)
        counts, avgs = [], []
        for rp in reps:                                 # serving time = bowl ready at the counter -> on the table
            done = rp.served <= clock
            counts.append(int(np.sum(done)))
            avgs.append(float(np.mean(rp.served[done] - rp.ready[done])) if done.any() else None)
        for j, rp in enumerate(reps):
            canvas.paste(rp.draw(clock, counters=False).resize((pw, ph), Image.LANCZOS), (j * pw, top))
            x0, y0 = j * pw, top + ph + 34
            line = f'serving time: {avgs[j]:.0f} s per bowl' if avgs[j] is not None else 'serving time: -'
            d.text((x0 + (pw - d.textlength(line, font=f_num)) // 2, y0), line, fill=INK, font=f_num)
            n_asks = sum(1 for a in rp.asks if a[4] <= clock)
            n_det = sum(1 for a in rp.asks if a[4] + a[5] <= clock and a[6])
            small = f'served {counts[j]} / {len(lunch.seat)} bowls   |   {rp.ask_word} {n_asks}   |   other aisle {n_det}'
            d.text((x0 + (pw - d.textlength(small, font=f_sub)) // 2, y0 + 120), small, fill=INK, font=f_sub)
            if j == 0:
                pct, col = 'efficiency: baseline', GREY_T
            elif min(counts[0], counts[j]) >= 3:
                cut = 1 - avgs[j] / avgs[0]
                done_all = all(c == len(lunch.seat) for c in counts)
                if abs(cut) < 0.005:
                    pct, col = 'efficiency: same as fixed rules', GREY_T
                elif cut > 0:
                    pct, col = f'efficiency: {cut:.0%} less serving time', GREEN_T
                else:
                    pct, col = f'efficiency: {-cut:.0%} more serving time', RED
                if done_all:
                    pct = 'all served: ' + pct.split(': ')[1] + ' per bowl'
            else:
                pct = ''
            if pct:
                d.text((x0 + (pw - d.textlength(pct, font=f_pct)) // 2, y0 + 62), pct, fill=col, font=f_pct)
        d.line([(pw, top), (pw, top + ph)], fill=(246, 242, 235), width=6)
        return np.asarray(canvas)

    n = 0
    for clock, fast in _clock_steps(reps, start, end):
        writer.append_data(frame(clock, fast))
        n += 1
        if n % 300 == 0:
            print(f'  rendered {n} frames (shop time {int(clock // 60)}:{int(clock % 60):02d})', flush=True)
    last = frame(end, 1)                                # hold the final result for 3 seconds
    for _ in range(90):
        writer.append_data(last)
        n += 1
    writer.close()
    return [(rp.m, rp.compare) for rp in reps], n


if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 10_020
    res, n = run_side_by_side([(P.last_week_lunch(30, seed, 6), P.BASELINES['Old robot setting'], 'Last week: Human fixed rules'),
                               (P.last_week_lunch(30, seed, 6), (4, 15, 0, 'shortest'), 'AI World Model (Monte Carlo)')],
                              'outputs/replay_compare.mp4')
    for m, cmp_ in res:
        print({k: round(v, 1) for k, v in m.items()})
        print(f'world model vs physics: {np.mean(np.abs(cmp_[:, 0] - cmp_[:, 1])):.2f} s per move')
    print(n, 'frames')
