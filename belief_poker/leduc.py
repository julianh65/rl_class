"""Exact two-player Leduc poker at the rank level, plus exact analysis tools.

Pure Python (no numpy) so it can be tested anywhere.

Conventions
- Cards: 0=J, 1=Q, 2=K (two copies each). Public card is None before the flop.
- Actions: 0=fold, 1=check/call, 2=bet/raise. Raise size 2 in round 1, 4 in round 2,
  at most two bets/raises per round. Player 0 acts first in each round.
- Infoset key: (seat, card, public, r1, r2) where r1/r2 are tuples of actions.
  There are 288 keys (144 per seat).
- A policy is a dict key -> {action: prob} over that key's legal actions.
- value0(p0, p1) is player 0's expected chips. both_seats(learner, opp) averages
  the learner's chips over both seats (the evaluation used everywhere).
"""
import math

RANKS = "JQK"
RAISE_SIZE = {1: 2, 2: 4}
FOLD, CALL, RAISE = 0, 1, 2


class Node:
    __slots__ = ("idx", "kind", "player", "children", "probs", "ret0", "cards",
                 "public", "r1", "r2", "legal", "key", "depth")


def facing_bet(hist):
    out = False
    for a in hist:
        if a == RAISE:
            out = True
        elif a == CALL:
            out = False
    return out


def legal_actions(hist):
    acts = [FOLD] if facing_bet(hist) else []
    acts.append(CALL)
    if sum(1 for a in hist if a == RAISE) < 2:
        acts.append(RAISE)
    return acts


def round_over(hist):
    if not hist:
        return False
    if hist[-1] == FOLD:
        return True
    if hist[-1] == CALL:
        if len(hist) >= 2 and hist[-2] == RAISE:
            return True
        return len(hist) == 2 and hist[0] == CALL
    return False


def contributions(r1, r2):
    c = [1, 1]
    for rnd, hist in ((1, r1), (2, r2)):
        for i, a in enumerate(hist):
            if a == RAISE:
                c[i % 2] = max(c) + RAISE_SIZE[rnd]
            elif a == CALL:
                c[i % 2] = max(c)
    return c


def showdown_winner(cards, public):
    a, b = cards
    if a == public and b != public:
        return 0
    if b == public and a != public:
        return 1
    return 0 if a > b else (1 if b > a else -1)


class Game:
    """The full rank-level game tree with chance probabilities."""

    def __init__(self):
        self.nodes = []
        self.root = self._new("chance", 0)
        self.root.children, self.root.probs = [], []
        for c0 in range(3):
            for c1 in range(3):
                self.root.children.append(self._make((c0, c1), None, (), (), 1))
                self.root.probs.append((2 / 6) * ((1 if c0 == c1 else 2) / 5))
        self.decisions = [n for n in self.nodes if n.kind == "decision"]
        self.infosets = {}
        for n in self.decisions:
            self.infosets.setdefault(n.key, []).append(n)
        self.keys = sorted(self.infosets, key=lambda k: (k[0], len(k[3]) + len(k[4]), str(k)))
        self.legal = {k: v[0].legal for k, v in self.infosets.items()}
        self.max_depth = max(n.depth for n in self.nodes)
        self.by_depth = [[] for _ in range(self.max_depth + 1)]
        for n in self.nodes:
            self.by_depth[n.depth].append(n)
        self.bottom_up = [n for d in range(self.max_depth, -1, -1) for n in self.by_depth[d]]
        self.top_down = [n for d in range(self.max_depth + 1) for n in self.by_depth[d]]

    def _new(self, kind, depth):
        n = Node()
        n.idx = len(self.nodes)
        n.kind, n.depth = kind, depth
        n.player = n.key = n.legal = n.ret0 = n.cards = n.public = None
        n.r1 = n.r2 = ()
        self.nodes.append(n)
        return n

    def _make(self, cards, public, r1, r2, depth):
        rnd = 1 if public is None else 2
        hist = r1 if rnd == 1 else r2
        contrib = contributions(r1, r2)
        if hist and hist[-1] == FOLD:
            n = self._new("terminal", depth)
            folder = (len(hist) - 1) % 2
            n.ret0 = -contrib[0] if folder == 0 else contrib[1]
        elif round_over(hist) and rnd == 1:
            n = self._new("chance", depth)
            n.children, n.probs = [], []
            for pub in range(3):
                left = 2 - (cards[0] == pub) - (cards[1] == pub)
                if left:
                    n.children.append(self._make(cards, pub, r1, (), depth + 1))
                    n.probs.append(left / 4)
        elif round_over(hist):
            n = self._new("terminal", depth)
            w = showdown_winner(cards, public)
            n.ret0 = 0 if w < 0 else (contrib[1] if w == 0 else -contrib[0])
        else:
            n = self._new("decision", depth)
            n.player = len(hist) % 2
            n.legal = legal_actions(hist)
            n.key = (n.player, cards[n.player], public, r1, r2)
            n.children = {}
            for a in n.legal:
                if rnd == 1:
                    n.children[a] = self._make(cards, public, r1 + (a,), r2, depth + 1)
                else:
                    n.children[a] = self._make(cards, public, r1, r2 + (a,), depth + 1)
        n.cards, n.public, n.r1, n.r2 = cards, public, r1, r2
        return n


GAME = Game()
KEYS = GAME.keys
LEGAL = GAME.legal


# ---------------------------------------------------------------- policies
def tabulate(fn):
    pol = {}
    for key, legal in LEGAL.items():
        probs = fn(key, legal)
        s = sum(max(0.0, probs.get(a, 0.0)) for a in legal)
        pol[key] = {a: (max(0.0, probs.get(a, 0.0)) / s if s > 0 else 1 / len(legal)) for a in legal}
    return pol


def mix(p, q, w):
    return {k: {a: (1 - w) * p[k][a] + w * q[k][a] for a in LEGAL[k]} for k in LEGAL}


UNIFORM = tabulate(lambda key, legal: {a: 1.0 for a in legal})
ALWAYS_RAISE = tabulate(lambda key, legal: {RAISE: 1.0} if RAISE in legal else {CALL: 1.0})
ALWAYS_CALL = tabulate(lambda key, legal: {CALL: 1.0})


def deterministic(choice):
    return {k: {a: (1.0 if a == choice[k] else 0.0) for a in LEGAL[k]} for k in LEGAL}


# ---------------------------------------------------------------- exact values
def value0(pol0, pol1):
    val = [0.0] * len(GAME.nodes)
    for n in GAME.bottom_up:
        if n.kind == "terminal":
            val[n.idx] = n.ret0
        elif n.kind == "chance":
            val[n.idx] = sum(p * val[c.idx] for p, c in zip(n.probs, n.children))
        else:
            pol = (pol0, pol1)[n.player][n.key]
            val[n.idx] = sum(pol[a] * val[c.idx] for a, c in n.children.items())
    return val[GAME.root.idx]


def both_seats(learner, opp):
    return (value0(learner, opp) - value0(opp, learner)) / 2


def reach_excluding(seat, opp):
    """Chance x opponent reach probability of every node (seat's own actions excluded)."""
    reach = [0.0] * len(GAME.nodes)
    reach[GAME.root.idx] = 1.0
    for n in GAME.top_down:
        r = reach[n.idx]
        if n.kind == "chance":
            for p, c in zip(n.probs, n.children):
                reach[c.idx] = r * p
        elif n.kind == "decision":
            for a, c in n.children.items():
                reach[c.idx] = r * (1.0 if n.player == seat else opp[n.key][a])
    return reach


def reach_full(seat, learner, opp):
    """Reach probability of every node when `learner` sits in `seat` against `opp`."""
    reach = [0.0] * len(GAME.nodes)
    reach[GAME.root.idx] = 1.0
    for n in GAME.top_down:
        r = reach[n.idx]
        if n.kind == "chance":
            for p, c in zip(n.probs, n.children):
                reach[c.idx] = r * p
        elif n.kind == "decision":
            pol = learner if n.player == seat else opp
            for a, c in n.children.items():
                reach[c.idx] = r * pol[n.key][a]
    return reach


def infoset_weights(learner, opp):
    """Probability that the learner reaches each of its infosets (averaged over seats, so
    the weights over all 288 keys sum to the expected number of learner decisions per hand)."""
    w = {}
    for seat in (0, 1):
        reach = reach_full(seat, learner, opp)
        for key, nodes in GAME.infosets.items():
            if key[0] == seat:
                w[key] = 0.5 * sum(reach[n.idx] for n in nodes)
    return w


def best_response(seat, opp, coarse=None):
    """Exact best response for `seat` against `opp`.

    coarse(key) optionally merges infosets (e.g. hiding the learner's own card).
    Returns (value, choice: key -> action, q: key -> {action: conditional value}).
    """
    reach = reach_excluding(seat, opp)
    sign = 1 if seat == 0 else -1
    val = [0.0] * len(GAME.nodes)
    groups = {}
    for n in GAME.decisions:
        if n.player == seat:
            groups.setdefault((n.depth, coarse(n.key) if coarse else n.key), []).append(n)
    by_depth = {}
    for (d, _), nodes in groups.items():
        by_depth.setdefault(d, []).append(nodes)
    choice, q_out = {}, {}
    for d in range(GAME.max_depth, -1, -1):
        for n in GAME.by_depth[d]:
            if n.kind == "terminal":
                val[n.idx] = sign * n.ret0
            elif n.kind == "chance":
                val[n.idx] = sum(p * val[c.idx] for p, c in zip(n.probs, n.children))
            elif n.player != seat:
                val[n.idx] = sum(opp[n.key][a] * val[c.idx] for a, c in n.children.items())
        for nodes in by_depth.get(d, []):
            legal = nodes[0].legal
            total = sum(reach[n.idx] for n in nodes)
            q = {a: sum(reach[n.idx] * val[n.children[a].idx] for n in nodes) for a in legal}
            best = max(legal, key=lambda a: q[a])
            for n in nodes:
                choice[n.key] = best
                q_out[n.key] = {a: (q[a] / total if total > 0 else 0.0) for a in legal}
                val[n.idx] = val[n.children[best].idx]
    return val[GAME.root.idx], choice, q_out


def card_q_values(opp):
    """key -> {opp_card: {action: value}}: the learner's value of each action at each node of
    its infoset (opponent card known), assuming best-response play afterwards."""
    out = {}
    for seat in (0, 1):
        sign = 1 if seat == 0 else -1
        val = [0.0] * len(GAME.nodes)
        _, choice, _ = best_response(seat, opp)
        for n in GAME.bottom_up:
            if n.kind == "terminal":
                val[n.idx] = sign * n.ret0
            elif n.kind == "chance":
                val[n.idx] = sum(p * val[c.idx] for p, c in zip(n.probs, n.children))
            elif n.player != seat:
                val[n.idx] = sum(opp[n.key][a] * val[c.idx] for a, c in n.children.items())
            else:
                val[n.idx] = val[n.children[choice[n.key]].idx]
        for key, nodes in GAME.infosets.items():
            if key[0] == seat:
                out[key] = {n.cards[1 - seat]: {a: val[c.idx] for a, c in n.children.items()} for n in nodes}
    return out


def br_policy(opp, coarse=None):
    """Best response for both seats. Returns (average value, deterministic policy, q-values)."""
    choice, q, total = {}, {}, 0.0
    for seat in (0, 1):
        v, c, qq = best_response(seat, opp, coarse)
        total += v
        choice.update(c)
        q.update(qq)
    return total / 2, deterministic(choice), q


def exploitability(pol):
    """OpenSpiel-style exploitability: mean best-response value against `pol`."""
    return (best_response(0, pol)[0] + best_response(1, pol)[0]) / 2


def posteriors(opp):
    """Exact posterior over the opponent's card at every learner infoset: key -> [pJ, pQ, pK]."""
    out = {}
    for seat in (0, 1):
        reach = reach_excluding(seat, opp)
        for key, nodes in GAME.infosets.items():
            if key[0] != seat:
                continue
            w = [0.0, 0.0, 0.0]
            for n in nodes:
                w[n.cards[1 - seat]] += reach[n.idx]
            s = sum(w)
            out[key] = [x / s for x in w] if s > 0 else [1 / 3] * 3
    return out


def hide_card(key):
    return (key[0], key[2], key[3], key[4])


def project_out_card(pol):
    """Average a policy over the learner's private card within otherwise identical situations."""
    groups = {}
    for key in LEGAL:
        groups.setdefault(hide_card(key), []).append(key)
    out = {}
    for keys in groups.values():
        legal = LEGAL[keys[0]]
        avg = {a: sum(pol[k][a] for k in keys) / len(keys) for a in legal}
        for k in keys:
            out[k] = dict(avg)
    return out


def cfr_plus(iters=1500):
    """Approximate Nash equilibrium by CFR+ (alternating updates, linear averaging).

    Regrets are summed over every node of an information set during a traversal and
    floored at zero once the traversal ends, so the strategy is fixed within a traversal."""
    regret = {k: {a: 0.0 for a in LEGAL[k]} for k in LEGAL}
    avg = {k: {a: 0.0 for a in LEGAL[k]} for k in LEGAL}

    def strat(k):
        r = regret[k]
        s = sum(r.values())
        return {a: r[a] / s for a in r} if s > 0 else {a: 1 / len(r) for a in r}

    def walk(n, p0, p1, pc, t, upd, delta):
        if n.kind == "terminal":
            return n.ret0
        if n.kind == "chance":
            return sum(p * walk(c, p0, p1, pc * p, t, upd, delta) for p, c in zip(n.probs, n.children))
        s = strat(n.key)
        util, node_v = {}, 0.0
        for a, c in n.children.items():
            util[a] = (walk(c, p0 * s[a], p1, pc, t, upd, delta) if n.player == 0
                       else walk(c, p0, p1 * s[a], pc, t, upd, delta))
            node_v += s[a] * util[a]
        if n.player == upd:
            me, other = (p0, p1) if upd == 0 else (p1, p0)
            sign = 1 if upd == 0 else -1
            d = delta.setdefault(n.key, {a: 0.0 for a in util})
            for a in util:
                d[a] += other * pc * sign * (util[a] - node_v)
                avg[n.key][a] += t * me * s[a]
        return node_v

    for t in range(1, iters + 1):
        for upd in (0, 1):
            delta = {}
            walk(GAME.root, 1.0, 1.0, 1.0, t, upd, delta)
            for k, d in delta.items():
                for a in d:
                    regret[k][a] = max(0.0, regret[k][a] + d[a])
    pol = {}
    for k in LEGAL:
        s = sum(avg[k].values())
        pol[k] = {a: (avg[k][a] / s if s > 0 else 1 / len(LEGAL[k])) for a in LEGAL[k]}
    return pol


# ---------------------------------------------------------------- sampled hands
class HandBatch:
    """Play many independent hands; the caller supplies every learner action.

    opps[i] is hand i's opponent policy, seats[i] the learner's seat. advance()
    returns [(hand, node)] waiting for learner actions; apply() takes one action per
    pending entry. Each hand keeps a transcript of events for logging.
    """

    def __init__(self, opps, seats, rng):
        self.opps, self.seats, self.rng = list(opps), list(seats), rng
        self.n = len(self.opps)
        self.nodes = [GAME.root] * self.n
        self.returns = [None] * self.n
        self.events = [[] for _ in range(self.n)]
        self.pending = None

    @property
    def done(self):
        return all(r is not None for r in self.returns)

    def _settle(self, h):
        node = self.nodes[h]
        if node.kind == "terminal":
            self.returns[h] = node.ret0 if self.seats[h] == 0 else -node.ret0
            self.events[h].append(("end", self.returns[h]))
            return True
        return False

    def advance(self):
        if self.pending is not None:
            return list(self.pending)
        pending = []
        for h in range(self.n):
            if self.returns[h] is not None:
                continue
            while not self._settle(h):
                node = self.nodes[h]
                if node.kind == "chance":
                    i = self.rng.choices(range(len(node.probs)), weights=node.probs)[0]
                    child = node.children[i]
                    if node is GAME.root:
                        self.events[h].append(("deal", child.cards))
                    else:
                        self.events[h].append(("public", child.public))
                    self.nodes[h] = child
                elif node.player == self.seats[h]:
                    pending.append((h, node))
                    break
                else:
                    probs = self.opps[h][node.key]
                    acts = list(probs)
                    a = self.rng.choices(acts, weights=[probs[x] for x in acts])[0]
                    self.events[h].append(("opp", node.key, a))
                    self.nodes[h] = node.children[a]
        self.pending = pending or None
        return pending

    def swap_opponent_card(self, i, card):
        """Counterfactual: from pending decision i onward the opponent holds `card` (same history).
        The hand continues from the node of the same infoset where the opponent holds that card;
        the opponent's later actions and any public card are drawn consistently with it."""
        h, node = self.pending[i]
        seat = self.seats[h]
        for n in GAME.infosets[node.key]:
            if n.cards[1 - seat] == card:
                self.pending[i] = (h, n)
                self.nodes[h] = n
                self.events[h].append(("swap", card))
                return n
        raise ValueError(f"opponent cannot hold {card} at {node.key}")

    def apply(self, actions, notes=None):
        assert self.pending is not None and len(actions) == len(self.pending)
        for i, ((h, node), a) in enumerate(zip(self.pending, actions)):
            assert a in node.legal, (a, node.key)
            self.events[h].append(("me", node.key, a, notes[i] if notes else None))
            self.nodes[h] = node.children[a]
            self._settle(h)
        self.pending = None


# ---------------------------------------------------------------- text helpers
def action_word(key, action):
    hist = key[3] if key[2] is None else key[4]
    if action == FOLD:
        return "fold"
    if action == CALL:
        return "call" if facing_bet(hist) else "check"
    return "raise" if facing_bet(hist) else "bet"


def history_words(hist, seat):
    """Describe one round's betting from the perspective of `seat`."""
    words, out = [], False
    for i, a in enumerate(hist):
        actor = "you" if i % 2 == seat else "opponent"
        if a == RAISE:
            verb = "raised" if out else "bet"
            out = True
        elif a == CALL:
            verb = "called" if out else "checked"
            out = False
        else:
            verb = "folded"
        words.append(f"{actor} {verb}")
    return ", ".join(words)


def round_belief(p, total=10, cap=9):
    """Round a distribution to integer weights (largest remainder), each at most `cap`."""
    raw = [x * total for x in p]
    base = [int(math.floor(x)) for x in raw]
    rest = total - sum(base)
    order = sorted(range(len(p)), key=lambda i: -(raw[i] - base[i]))
    for i in order[:rest]:
        base[i] += 1
    return [min(cap, b) for b in base]


def belief_from_digits(d, smooth=0.2):
    s = sum(d) + smooth * len(d)
    return [(x + smooth) / s for x in d]


def counterfactual_belief(key, post, rng):
    """Belief-use training: pick a belief to write into the response and an opponent card drawn
    from it. The belief is the exact posterior `post` mixed (weight ~ U(0,1)) with a Dirichlet(1)
    draw over the cards the opponent can hold here, rounded like a stated belief. Returns
    (digits, card); the card is drawn from the digits, so the stated odds are the true odds."""
    seat = key[0]
    feasible = sorted({n.cards[1 - seat] for n in GAME.infosets[key]})
    g = {c: rng.gammavariate(1.0, 1.0) for c in feasible}
    s = sum(g.values())
    lam = rng.random()
    b = [(1 - lam) * post[c] + lam * g[c] / s if c in g else 0.0 for c in range(3)]
    digits = round_belief(b)
    card = rng.choices(range(3), weights=digits)[0]
    return digits, card
