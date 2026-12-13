"""Step 3: find the best robot setting for each shop condition with Monte Carlo simulation.

A tour bus arrives in the snow: a group sits down at once. Each table gives one order from a 4-dish menu.
The score is the robot's own time: from the moment a bowl is ready at the counter until it is on the table.

What slows the robot down in a real shop:
  * children standing in the aisles: the robot says "excuse me" and waits (at least 5 s, at most 10 s),
    then takes another aisle if the guest has not moved
  * where guests sit: the route to each table, with 90-degree turns, decides the trip time

This week the robot can also ask (see TALK): guests cannot be forced, but they can be asked.

For each condition (group size, how guests fill the seats, how many guests stand in the aisles)
we try every robot setting on many random lunches and keep the one with the best average score.
"""
import heapq
import itertools
import math
import time
from multiprocessing import Pool

import numpy as np

import shop
from world_model import WorldModel

# ---- Shop rules (assumptions, stated once) ----
BASKETS = 8              # bowls the kitchen can cook at once
# menu on a busy day, the 4 best sellers: (name, cook seconds, give or take, share of orders)
# typical cook times: Buldak 5-6 min, Shin ramyun 4-4.5 min, tteok-mandu 6-7 min, tonkotsu 6-10 min
MENU = [('Buldak fried noodles', 360.0, 20.0, 1 / 4),
        ('Shin ramyun', 300.0, 15.0, 1 / 4),
        ('Tteok-mandu ramen', 420.0, 20.0, 1 / 4),
        ('Tonkotsu ramen', 480.0, 40.0, 1 / 4)]
ORDER_WINDOW = (45.0, 240.0)   # tables order in this window (after everyone has walked in), one order per table, in the order they sat down
LOAD_S = 4.0             # staff puts one bowl on the tray (always the same)
HANDOVER_S = 5.0         # guest takes one bowl off the tray (always the same)
STOP_S = 3.0             # robot arrives and stops at a table
COLD_AFTER_S = 120.0     # a bowl ready longer than this before pickup counts as cooled (reported only)

# ---- Children standing in the aisles ----
ASK_MIN_S = 5.0          # after "excuse me" the robot waits at least this long (sensor check)
ASK_MAX_S = 10.0         # if the aisle is still blocked after this, the robot takes another aisle
REACT_MEAN_S, REACT_SD_S = 10.0, 3.0   # how long a guest takes to step aside after being asked
IGNORE_P = 0.3           # share of standing guests busy with photos or talk who do not notice the robot
STAND_S = (30.0, 120.0)  # a standing guest stays in one spot this long (unless asked to move)
SIT_S = (10.0, 40.0)     # then sits down for a short while before standing up again

# ---- The robot's announcements (this week). Guests cannot be forced, only asked. ----
TALK = {
    'front': 'Please take the front seats first. Your food comes faster!',    # at the door, as the group walks in
    'seats': 'For your safety, children, please take your seats.',            # when serving starts
    'sit':   'For your safety, please take a seat!',                         # on a blocked aisle, instead of "excuse me"
}
ALL_TALK = ('front', 'seats', 'sit')
# Assumptions (a request was never measured, so they are stated here and nowhere else):
#   'front': every group follows it: the front tables (nearest the kitchen counter) fill first.
#   'seats': each standing child follows it with this chance (half of them on average). A child who follows
#            sits down within REACT_MEAN_S and stays seated for the rest of the lunch.
#   'sit':   the robot waits and detours exactly as with "excuse me", and children react just as fast
#            (IGNORE_P still do not notice). The children who follow the 'seats' announcement are also the ones
#            who follow this request: they sit down and stay seated. The others step aside as before.
FOLLOW_SEATS = 0.5
DOOR_STOP = (shop.LANE_X[-1], shop.ROW_Y[1])     # the robot waits here, by the door, while the group walks in
GREET_S = 40.0           # then drives to the kitchen counter (long before the first bowl is ready)

# ---- Robot settings Monte Carlo chooses from (every combination is tried) ----
LOAD_CHOICES = [1, 2, 3, 4]                  # bowls per trip at most
WAIT_CHOICES = [0, 15, 30, 45, 60]           # s: wait at the counter for one more bowl
HOLD_CHOICES = [0, 60, 120, 180]         # s: hold a table's ready bowls for the rest of its order
ROUTE_CHOICES = ['shortest', 'quiet']        # quiet = prefer the aisles along the walls
SETTINGS = list(itertools.product(LOAD_CHOICES, WAIT_CHOICES, HOLD_CHOICES, ROUTE_CHOICES))

# ---- Shop conditions ----
SEATINGS = ['window first', 'kitchen first', 'random']
STANDING = [0, 2, 4, 6, 8]


def heading_of(a, b):
    (x0, y0), (x1, y1) = shop.NODES[a], shop.NODES[b]
    return math.atan2(y1 - y0, x1 - x0)


def turn_deg(h0, h1):
    d = abs((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)
    return int(round(math.degrees(d) / 90.0)) * 90


class Legs:
    """Move times from the world model, and routes on the aisle lanes."""

    def __init__(self):
        self.wm = WorldModel()
        coords = shop.NODES
        lengths = sorted({round(abs(a[0] - b[0]) + abs(a[1] - b[1]), 2) for a in coords for b in coords
                          if (abs(a[0] - b[0]) < 1e-9) != (abs(a[1] - b[1]) < 1e-9)} | {0.4})
        keys = [(L, t, b) for L in lengths for t in (0, 90, 180) for b in range(5)]
        self.table = dict(zip(keys, self.wm.predict(np.array(keys, float))))
        self.adj = {k: [] for k in range(len(coords))}
        for e, (a, b) in enumerate(shop.EDGES):
            L = math.dist(coords[a], coords[b])
            self.adj[a].append((b, e, L))
            self.adj[b].append((a, e, L))
        # cost of a 90-degree turn plus the extra stop and start, in seconds (for choosing routes)
        self.turn_cost = self.move(2.0, 90, 0) - 2.0 / shop.SPEED
        self._route, self._trip = {}, {}

    def move(self, L, turn, bowls):
        """Seconds for one straight run of length L after turning `turn` degrees."""
        key = (round(L, 2), turn, bowls)
        if key not in self.table:
            self.table[key] = float(self.wm.predict([key])[0])
        return self.table[key]

    def drive(self, a, b, turn, bowls, t=None):
        """Drive straight from node a to node b (the physics replay offers the same call)."""
        return self.move(math.dist(shop.NODES[a], shop.NODES[b]), turn, bowls)

    def route(self, a, b, mode, banned=frozenset(), heading=None):
        """Quickest node path from a to b on the lanes (turns cost time). None if b cannot be reached."""
        key = (a, b, mode, banned, None if heading is None else round(heading, 2))
        if key in self._route:
            return self._route[key]
        h0 = None if heading is None else round(heading, 2)
        best = {(a, h0): 0.0}
        q = [(0.0, 0, a, h0, (a,))]
        out, n = None, 0
        while q:
            c, _, u, h, path = heapq.heappop(q)
            if u == b:
                out = list(path)
                break
            if c > best.get((u, h), 1e18):
                continue
            for v, e, L in self.adj[u]:
                if e in banned or (mode == 'old' and 0 < shop.busy(e) < 1):   # old setting: no wall aisles
                    continue
                hv = round(heading_of(u, v), 2)
                w = L / shop.SPEED
                if mode == 'quiet':
                    w *= 1.0 + 0.8 * shop.busy(e)
                if h is not None:
                    w += self.turn_cost * turn_deg(h, hv) / 90
                nc = c + w
                if nc < best.get((v, hv), 1e18):
                    best[(v, hv)] = nc
                    n += 1
                    heapq.heappush(q, (nc, n, v, hv, path + (v,)))
        self._route[key] = out
        return out

    def path_cost(self, nodes):
        c, h = 0.0, None
        for u, v in zip(nodes, nodes[1:]):
            hv = heading_of(u, v)
            c += math.dist(shop.NODES[u], shop.NODES[v]) / shop.SPEED
            if h is not None:
                c += self.turn_cost * turn_deg(h, hv) / 90
            h = hv
        return c

    def trip(self, tables, mode):
        """Shortest order to visit these tables (and which side to stop at), from the counter and back."""
        key = (frozenset(tables), mode)
        if key not in self._trip:
            pick = shop.NODE[shop.PICK]
            best, best_c = None, 1e18
            for order in itertools.permutations(tables):
                for sides in itertools.product(*[shop.stops(i) for i in order]):
                    pts = (pick,) + sides + (pick,)
                    c = sum(self.path_cost(self.route(u, v, 'old' if mode == 'old' else 'shortest'))
                            for u, v in zip(pts, pts[1:]) if u != v)
                    if c < best_c:
                        best, best_c = list(zip(order, sides)), c
            self._trip[key] = best
        return self._trip[key]


class Lunch:
    """One random lunch: who sits where, what each table orders and when, cook times, standing guests."""

    def __init__(self, guests, rng, seating='random', standing=0, talk=()):
        self.talk = frozenset(talk)
        if 'front' in self.talk:             # assumption: every group follows "front seats first"
            seating = 'kitchen first'
        cap = shop.SEATS_PER_TABLE
        far = np.array([math.dist(xy, shop.COUNTER) for xy in shop.TABLES]) + rng.uniform(0, 0.01, len(shop.TABLES))
        tables = {'window first': np.argsort(-far), 'kitchen first': np.argsort(far),
                  'random': rng.permutation(len(shop.TABLES))}[seating]
        self.seat = []                       # table index for each guest
        left = guests
        for t in tables:
            k = min(cap, left)
            if k == 0:
                break
            if left - k == 1 and k == cap:   # do not leave one guest alone at a table
                k = cap - 1
            self.seat += [int(t)] * k
            left -= k
        self.seat = np.array(self.seat)
        used = list(dict.fromkeys(self.seat.tolist()))
        when = dict(zip(used, np.sort(rng.uniform(*ORDER_WINDOW, len(used)))))   # first seated, first to order
        self.order_t = np.array([when[t] for t in self.seat])                   # one order per table
        self.dish = rng.choice(len(MENU), guests, p=[m[3] for m in MENU])
        self.z = rng.standard_normal(guests * 2).clip(-2.5, 2.5)
        # guests standing in the aisles: (aisle piece, from, until, how long they take to step aside)
        near = {e for e, (a, b) in enumerate(shop.EDGES) for i in used for s in shop.stops(i) if s in (a, b)}
        w = np.array([shop.busy(e) * (2.0 if e in near else 1.0) for e in range(len(shop.EDGES))])
        w /= w.sum()
        self.episodes = []
        for who in range(standing):
            t = rng.uniform(60, 120)                 # children get up once everyone has sat down
            while t < 3000:
                dur = rng.uniform(*STAND_S)
                e = int(rng.choice(len(w), p=w))
                react = (np.inf if rng.random() < IGNORE_P
                         else float(np.clip(rng.normal(REACT_MEAN_S, REACT_SD_S), 3, 25)))
                self.episodes.append((e, t, t + dur, react, who))
                t += dur + rng.uniform(*SIT_S)
        self.guests, self.seating, self.standing = guests, seating, standing
        # drawn last, so the group, orders, cook times and children stay the same with or without announcements
        self.listens = rng.random(standing) < FOLLOW_SEATS
        self.ready = None
        self.serve_t = float(self.kitchen().min())       # serving starts: the first bowl is ready
        if 'seats' in self.talk:                         # listeners sit down and stay seated
            eps = []
            for e, t0, t1, react, who in self.episodes:
                if self.listens[who] and t1 > self.serve_t + REACT_MEAN_S:
                    if t0 >= self.serve_t + REACT_MEAN_S:
                        continue
                    t1 = self.serve_t + REACT_MEAN_S
                eps.append((e, t0, t1, react, who))
            self.episodes = eps

    def kitchen(self):
        """When each bowl is ready at the counter: tickets cooked in order on BASKETS baskets,
        and for the same dish the table that ordered first gets the first bowl that comes out."""
        if self.ready is None:
            order_t, dish = self.order_t, self.dish
            burner = [0.0] * BASKETS
            ready = np.full(len(self.seat), np.inf)
            for k, g in enumerate(np.argsort(order_t, kind='stable')):
                b = int(np.argmin(burner))
                burner[b] = max(burner[b], order_t[g]) + self.cook_time(g, k)
                ready[g] = burner[b]
            for d in range(len(MENU)):
                gs = np.where(dish == d)[0]
                ready[gs[np.argsort(order_t[gs], kind='stable')]] = np.sort(ready[gs])
            self.ready = ready
        return self.ready

    def cook_time(self, g, k):
        _, mean, sd, _ = MENU[self.dish[g]]
        return mean + sd * self.z[k % len(self.z)]


def simulate(plan, lunch, legs, log=None):
    """Event simulation of one lunch with one robot setting. Returns metrics (seconds)."""
    max_load, wait_more, hold, mode = plan
    n = len(lunch.seat)
    seat, dish, order_t = lunch.seat, lunch.dish, lunch.order_t
    base = getattr(legs, 'base', legs)       # routes always come from the world-model side

    ready = lunch.kitchen().copy()
    ask_sit = 'sit' in lunch.talk

    # standing guests on each aisle piece (their until-time changes when the robot asks them to move)
    eps, by_child = {}, {}
    for k, (e, t0, t1, react, who) in enumerate(lunch.episodes):
        ep = [t0, t1, react, k, who]
        eps.setdefault(e, []).append(ep)
        by_child.setdefault(who, []).append(ep)

    def blocker(e, when):
        for ep in eps.get(e, ()):
            if ep[0] <= when < ep[1]:
                return ep
        return None

    served = np.full(n, np.nan)
    pickup = np.full(n, np.nan)
    waiting = set(range(n))
    visits = np.zeros(len(shop.TABLES), int)
    st = {'t': GREET_S, 'pos': shop.NODE[DOOR_STOP], 'heading': math.pi,
          'asks': 0, 'detours': 0, 'ask_s': 0.0, 'dist': 0.0, 'seated': 0}
    cold = 0

    def blocked(g, load):
        """Rule: a bowl may not go out while an earlier order of the same dish is still waiting."""
        return any(dish[h] == dish[g] and order_t[h] < order_t[g] and h not in load for h in waiting)

    def choose_load(t):
        tables = {}
        for g in waiting:
            tables.setdefault(int(seat[g]), []).append(g)
        units = []
        for k, gs in tables.items():
            rdy = [g for g in gs if ready[g] <= t]
            if rdy and (len(rdy) == len(gs) or t - min(ready[g] for g in rdy) >= hold):
                units.append(sorted(rdy, key=lambda g: order_t[g]))
        units.sort(key=lambda u: order_t[u[0]])
        load = []
        if mode == 'old':                      # old setting: one order (table) per trip, in the order received
            units = units[:1]
        for u in units:
            space = max_load - len(load)
            if space <= 0:
                break
            if len(u) <= space and not any(blocked(g, load + u) for g in u):
                load += u
            elif not load:                     # tray empty and the table does not fit: take what fits
                for g in u:
                    if len(load) < max_load and not blocked(g, load + [g]):
                        load.append(g)
        return load

    def next_event(t):
        ev = [ready[g] for g in waiting if ready[g] > t]
        for k in set(int(seat[g]) for g in waiting):
            rdy = [ready[g] for g in waiting if seat[g] == k and ready[g] <= t]
            if rdy and min(rdy) + hold > t:
                ev.append(min(rdy) + hold)
        return min(ev) if ev else None

    def travel(goal, bowls, trip, how=None):
        """Drive to goal along the lanes; stop for standing guests, ask, wait, or detour."""
        how = how or mode
        banned = set()
        while st['pos'] != goal:
            nodes = base.route(st['pos'], goal, how, frozenset(banned), st['heading'])
            if nodes is None:                  # every way is blocked: try again with all aisles open
                banned.clear()
                continue
            run = [nodes[0], nodes[1]]         # the first straight run of the route
            h = heading_of(nodes[0], nodes[1])
            for v in nodes[2:]:
                if abs(heading_of(run[-1], v) - h) < 1e-6:
                    run.append(v)
                else:
                    break
            turn = turn_deg(st['heading'], h)
            turn_s = base.move(0.4, turn, bowls) - base.move(0.4, 0, bowls)
            stop_at, ep_hit, e_hit = run[-1], None, None
            for u, v in zip(run, run[1:]):
                e = next(e for w, e, _ in base.adj[u] if w == v)
                d0 = math.dist(shop.NODES[run[0]], shop.NODES[u])
                ep = blocker(e, st['t'] + turn_s + d0 / shop.SPEED)
                if ep is not None:
                    stop_at, ep_hit, e_hit = u, ep, e
                    break
            if stop_at != st['pos']:
                s = legs.drive(st['pos'], stop_at, turn, bowls, st['t'])
                trip['moves'].append(('drive', st['pos'], stop_at, bowls, st['t'], s))
                st['dist'] += math.dist(shop.NODES[st['pos']], shop.NODES[stop_at])
                st['t'] += s
                st['pos'], st['heading'] = stop_at, h
            if ep_hit is not None:
                # "Excuse me" (or "please take a seat"): the guest steps aside after their reaction time
                # (or leaves anyway)
                st['asks'] += 1
                leave = min(ep_hit[1], st['t'] + ep_hit[2])
                need = leave - st['t']
                ep_hit[1] = leave
                if ask_sit and lunch.listens[ep_hit[4]] and np.isfinite(ep_hit[2]):
                    for later in by_child[ep_hit[4]]:   # the child sits down and does not stand up again
                        if later[0] >= leave:
                            later[1] = later[0]
                    st['seated'] += 1
                if need <= ASK_MAX_S or how == 'old':    # old setting never takes another aisle
                    w, detour = max(ASK_MIN_S, need), False
                else:
                    w, detour = ASK_MAX_S, True
                    banned.add(e_hit)
                    st['detours'] += 1
                trip['moves'].append(('ask', st['pos'], e_hit, ep_hit[3], st['t'], w, detour))
                st['t'] += w
                st['ask_s'] += w

    # the robot greets the group at the door, then drives to the kitchen counter
    first = {'t0': st['t'], 'bowls': [], 'moves': []}
    travel(shop.NODE[shop.PICK], 0, first, 'shortest')   # not a serving trip: any robot takes the shortest way
    if log is not None:
        log.append(first)

    while waiting:
        load = choose_load(st['t'])
        if not load:
            st['t'] = next_event(st['t'])
            continue
        deadline = st['t'] + wait_more
        while len(load) < max_load:            # wait a little for one more bowl
            nt = next_event(st['t'])
            if nt is None or nt > deadline:
                break
            st['t'] = nt
            load = choose_load(st['t'])
        st['t'] += LOAD_S * len(load)
        for g in load:
            pickup[g] = st['t']
            if st['t'] - ready[g] > COLD_AFTER_S:
                cold += 1
        stops = base.trip(set(int(seat[g]) for g in load), mode)   # shortest route, best side of each table
        onboard = list(load)
        trip = {'t0': st['t'], 'bowls': [int(g) for g in load], 'moves': []}
        for table, node in stops:
            visits[table] += 1
            travel(node, len(onboard), trip)
            st['t'] += STOP_S
            for g in [g for g in onboard if seat[g] == table]:
                st['t'] += HANDOVER_S
                served[g] = st['t']
                onboard.remove(g)
                waiting.discard(g)
        travel(shop.NODE[shop.PICK], 0, trip)
        if log is not None:
            log.append(trip)
    robot = served - ready
    used = visits > 0
    if log is not None:
        log.append({'served': served.copy(), 'ready': ready.copy(), 'pickup': pickup.copy(), 'eps': eps})
    return {'avg_robot': float(np.mean(robot)), 'max_robot': float(np.max(robot)), 'total_robot': float(np.sum(robot)),
            'avg_wait': float(np.mean(served - order_t)), 'last': float(np.max(served)),
            'split': float(np.sum(visits[used] - 1)), 'together': float(np.mean(visits[used] == 1)),
            'cold': cold, 'asks': st['asks'], 'ask_s': st['ask_s'], 'detours': st['detours'], 'dist': st['dist'],
            'seated': st['seated'], 'stand_s': float(sum(t1 - t0 for lst in eps.values() for t0, t1, *_ in lst))}


def score(m):
    """Serving time score, lower is better: the robot's average time per bowl (ready -> on the table)
    plus half of its slowest bowl, so no table is left far behind."""
    return m['avg_robot'] + 0.5 * m['max_robot']


def describe(plan):
    max_load, wait_more, hold, mode = plan
    return (f'up to {max_load} bowl(s), wait up to {wait_more:.0f}s for more, '
            f'hold a table up to {hold:.0f}s, {mode} route')


def evaluate(plan, lunches, legs):
    ms = [simulate(plan, L, legs) for L in lunches]
    agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    agg['score'] = float(np.mean([score(m) for m in ms]))
    return agg


def last_week_lunch(guests, seed, standing, talk=()):
    """One lunch as it happened last week: the group fills the window side first.
    Same seed = same group, orders, cook times and children, so any robot setting can replay it.
    With talk (see TALK) the same group meets the robot's announcements this week."""
    return Lunch(guests, np.random.default_rng(seed), 'window first', standing, talk)


def last_week_lunches(n, guests=(20, 30), standing=(0, 8), start=10_000, talk=()):
    """n lunches like last week's (window side first); group size and standing children drawn at random."""
    out = []
    for k in range(n):
        rng = np.random.default_rng(start + k + 900_000)
        g = int(rng.integers(guests[0], guests[1] + 1))
        sd = int(rng.integers(standing[0], standing[1] + 1))
        out.append(last_week_lunch(g, start + k, sd, talk))
    return out


def make_lunches(guests, n, seating='any', standing=(0, 8), start=10_000, talk=()):
    """n random lunches. Each of guests, seating and standing can be fixed, or a range / 'any' to draw
    a new value every lunch. Lunch k always uses seed start+k, so every setting meets the same lunches."""
    out = []
    for k in range(n):
        rng = np.random.default_rng(start + k)
        g = int(rng.integers(guests[0], guests[1] + 1)) if isinstance(guests, tuple) else guests
        se = SEATINGS[int(rng.integers(len(SEATINGS)))] if seating == 'any' else seating
        sd = int(rng.integers(standing[0], standing[1] + 1)) if isinstance(standing, tuple) else standing
        out.append(Lunch(g, rng, se, sd, talk))
    return out


BASELINES = {
    # last week's robot: one order per trip in the order received, nearest table first,
    # one route down the middle aisle, and it waits for standing guests to move
    'Old robot setting': (4, 0, 0, 'old'),
}

_legs, _lunches = None, None


def _init(lunch_args=None):
    global _legs, _lunches
    _legs = Legs()
    _lunches = make_lunches(*lunch_args) if lunch_args else None


def _eval_on(args):
    plan, n = args
    return evaluate(plan, _lunches[:n], _legs)


def search(group, n_screen=60, n_final=400, workers=6, talk=()):
    """Monte Carlo: try every robot setting on random lunches (group size, seating and standing guests
    all drawn at random), then the 8 best on more lunches. Returns the best setting and its numbers.
    With talk, every lunch has the robot's announcements (see TALK)."""
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=((group, n_final, 'any', (0, 8), 10_000, tuple(talk)),)) as p:
        screen = p.map(_eval_on, [(s, n_screen) for s in SETTINGS])
        order = np.argsort([m['score'] for m in screen])
        top = [SETTINGS[i] for i in order[:8]]
        final = p.map(_eval_on, [(s, n_final) for s in top])
        base = p.map(_eval_on, [(s, n_final) for s in BASELINES.values()])
    ranked = sorted(zip(final, top), key=lambda r: r[0]['score'])
    return {'best': ranked[0][1], 'best_metrics': ranked[0][0], 'top': ranked,
            'screen': sorted(((m['score'], s) for m, s in zip(screen, SETTINGS)), key=lambda r: r[0]),
            'baselines': dict(zip(BASELINES, base)), 'seconds': time.time() - t0}


def _cell(args):
    plan, group, seating, standing, n = args
    return evaluate(plan, make_lunches(group, n, seating, standing), _legs)


def cost_map(plans, group, n=150, workers=6):
    """Average numbers for each plan in each condition: seating (rows) x standing guests (columns)."""
    jobs = [(p, group, se, sd, n) for p in plans for se in SEATINGS for sd in STANDING]
    with Pool(workers, initializer=_init) as pool:
        res = pool.map(_cell, jobs)
    out, k = [], 0
    for _ in plans:
        grid = [[None] * len(STANDING) for _ in SEATINGS]
        for i in range(len(SEATINGS)):
            for j in range(len(STANDING)):
                grid[i][j] = res[k]
                k += 1
        out.append(grid)
    return out


def _size(args):
    plan, g, n = args
    return evaluate(plan, make_lunches(g, n), _legs)


def by_group(plans, sizes, n=100, workers=6):
    """Average numbers of each plan for each group size (seating and standing guests drawn at random)."""
    with Pool(workers, initializer=_init) as pool:
        res = pool.map(_size, [(p, g, n) for p in plans for g in sizes])
    return [res[i * len(sizes):(i + 1) * len(sizes)] for i in range(len(plans))]


def _last_week(args):
    plan, n, talk = args
    return evaluate(plan, last_week_lunches(n, talk=talk), Legs())


def compare_last_week(plans, n=400, workers=4, talks=None):
    """Evaluate robot settings on the same n last-week lunches, on several CPU cores.
    talks: for each plan, which announcements the robot makes (default: none, as last week)."""
    talks = talks or [()] * len(plans)
    with Pool(min(workers, len(plans))) as p:
        return p.map(_last_week, [(plan, n, tuple(t)) for plan, t in zip(plans, talks)])


def crowd_data(standing, n=500, guests=(20, 30), horizon=1800.0):
    """Monte Carlo crowd data: for each aisle piece, the share of lunch time someone stands on it."""
    occ = np.zeros(len(shop.EDGES))
    for L in make_lunches(guests, n, 'any', standing, start=50_000):
        for e, t0, t1, _, _ in L.episodes:
            occ[e] += max(0.0, min(t1, horizon) - min(t0, horizon))
    return occ / (n * horizon)


if __name__ == '__main__':
    r = search((20, 30), n_screen=40, n_final=200)
    print(f"{r['seconds']:.0f}s best:", describe(r['best']))
    for name, m in list(r['baselines'].items()) + [('Monte Carlo pick', r['best_metrics'])]:
        print(f"{name:20s} robot {m['avg_robot']:.0f}s/bowl, total {m['total_robot'] / 60:.0f} min, "
              f"slowest {m['max_robot']:.0f}s, together {m['together']:.0%}, asks {m['asks']:.1f}, score {m['score']:.0f}")
