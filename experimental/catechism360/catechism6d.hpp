// JARVIS-X Omega3. Shared state, scheduling and online updates for the 6D tutor.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tutor {
using I = std::int32_t;
using U = std::uint64_t;
using Bytes = std::vector<std::uint8_t>;
using Coord6 = std::array<I, 6>;
constexpr int F = 5, H = 4, N = 12;
constexpr I MAX_TICKS = 100000;
constexpr std::size_t STATE_BYTES = 412;

inline void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

inline I clamp(I value, I lo = 0, I hi = 999) {
    return std::clamp(value, lo, hi);
}

// Signed division truncates towards zero, including negative gradients.
inline I mul(I a, I b) { return I(std::int64_t(a) * b / 1000); }

struct Card {
    const char* topic;
    I x, y, z;
    int pre;
    const char *question, *answer, *alt, *note;
};

inline constexpr std::array<Card, N> cards{{
    {"faith", 150, 80, 150, -1,
     "What is catechism?",
     "systematic instruction through questions and answers",
     "instruction by questions and answers",
     "A method of structured teaching, recall and correction."},
    {"faith", 150, 220, 250, 0,
     "What is a kingdom?",
     "a domain governed by a king",
     "a realm governed by a king",
     "Distinguish the ruler, authority and realm."},
    {"faith", 150, 380, 350, 1,
     "What is meant by the Kingdom of God?",
     "the reign of god",
     "god's reign",
     "A broad Christian formulation; traditions elaborate it differently."},
    {"faith", 150, 540, 450, 2,
     "What does the Lord's Prayer ask concerning God's kingdom?",
     "thy kingdom come",
     "your kingdom come",
     "Matthew 6:10; a petition for God's reign."},
    {"faith", 150, 700, 550, 3,
     "What is the second great commandment in Christian teaching?",
     "love your neighbour as yourself",
     "love your neighbor as yourself",
     "Matthew 22:39; the command concerns love of neighbour."},
    {"faith", 150, 860, 650, 4,
     "What is the relationship between hearing and doing in James 1:22?",
     "be doers of the word and not hearers only",
     "be doers of the word",
     "The passage calls for putting teaching into practice."},
    {"compute", 850, 80, 150, -1,
     "What is a reversible encoding?",
     "an encoding with an exact inverse",
     "an encoding that can be exactly decoded",
     "The inverse reconstructs the original represented state."},
    {"compute", 850, 220, 250, 6,
     "What does D(E(X)) equal for a lossless codec?",
     "x",
     "the original input",
     "An exact inverse recovers the original bytes."},
    {"compute", 850, 380, 350, 7,
     "What is a Morton code?",
     "an interleaving of coordinate bits",
     "interleaved coordinate bits",
     "It identifies integer coordinates; not every code is valid in a bounded domain."},
    {"compute", 850, 540, 450, 8,
     "What is the size of a 1000 by 1000 by 1000 lattice?",
     "1000000000",
     "one billion",
     "Multiply the three side lengths; logical capacity is not allocated RAM."},
    {"compute", 850, 700, 550, 9,
     "What is verification by deterministic replay?",
     "repeating a computation and comparing results",
     "replay and compare",
     "Reproducibility tests operational consistency, not truth of external evidence."},
    {"compute", 850, 860, 650, 10,
     "What should happen when a candidate fails a transactional verification gate?",
     "rollback",
     "reject the candidate",
     "Preserve the verified parent state rather than committing the invalid candidate."},
}};

inline std::string normalize(std::string_view input) {
    std::string out;
    bool separator = false;
    for (char c : input) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'') {
            if (separator && !out.empty()) out += ' ';
            out += c;
            separator = false;
        } else {
            separator = true;
        }
    }
    return out;
}

inline bool grade(int id, std::string_view answer) {
    const auto text = normalize(answer);
    return text == normalize(cards[id].answer) || text == normalize(cards[id].alt);
}

inline U morton6(const Coord6& point) {
    U code = 0;
    for (int j = 0; j < 6; ++j) {
        require(point[j] >= 0 && point[j] < 1000, "invalid 6D coordinate");
        for (int b = 0; b < 10; ++b) code |= U((point[j] >> b) & 1) << (6 * b + j);
    }
    return code;
}

inline Coord6 unmorton6(U code) {
    require((code >> 60) == 0, "6D address width");
    Coord6 point{};
    for (int j = 0; j < 6; ++j) {
        for (int b = 0; b < 10; ++b) point[j] |= I((code >> (6 * b + j)) & 1) << b;
        require(point[j] < 1000, "invalid 6D address");
    }
    return point;
}

struct Policy {
    I lr = 100, pred = 1000, age = 1000;
};

struct Learner {
    I mastery = 100, recall = 500, error = 500, seen = 0, correct = 0, last = 0;
};

using Features = std::array<I, F>;
struct Net {
    std::array<Features, H> w{{
        {400, 200, -150, 250, -200}, {200, 100, 300, 150, -100},
        {100, 400, -100, 200, -250}, {250, 100, 100, 100, -150}
    }};
    std::array<I, H> b{100, 150, 50, 150}, v{300, 250, 200, 150};
    I o = 250;
};

struct State {
    I tick = 0;
    Net net;
    std::array<Learner, N> q;
};

inline Coord6 coord(const State& s, int id) {
    const auto& c = cards[id];
    const auto& q = s.q[id];
    return {c.x, c.y, c.z, q.mastery, q.recall, q.error};
}

inline Features features(const State& s, int id) {
    const auto& c = cards[id];
    const auto& q = s.q[id];
    I previous = c.pre < 0 ? 999 : s.q[c.pre].mastery;
    return {q.mastery, q.seen ? q.correct * 999 / q.seen : 500,
            clamp((s.tick - q.last) * 75), previous, c.z};
}

struct Activation {
    std::array<I, H> hidden{}, raw{};
    I prediction = 0;
};

inline Activation infer(const Net& net, const Features& x) {
    Activation a;
    I y = net.o;
    for (int j = 0; j < H; ++j) {
        I z = net.b[j];
        for (int k = 0; k < F; ++k) z += mul(net.w[j][k], x[k]);
        a.raw[j] = z;
        a.hidden[j] = clamp(z);
        y += mul(net.v[j], a.hidden[j]);
    }
    a.prediction = clamp(y, 1, 998);
    return a;
}

inline int choose(const State& s, const Policy& p, std::string_view topic = "all") {
    int selected = -1;
    I best = -1;
    for (int i = 0; i < N; ++i) {
        const auto& c = cards[i];
        const auto& q = s.q[i];
        if (topic != "all" && topic != c.topic) continue;
        if (c.pre >= 0 && s.q[c.pre].mastery < 500) continue;
        I pred = infer(s.net, features(s, i)).prediction;
        I priority = 2 * (999 - q.mastery) + mul(p.pred, 999 - pred)
                   + mul(p.age, clamp((s.tick - q.last) * 70)) + q.error / 2
                   + (q.seen == 0 ? 400 : 0);
        if (priority > best) {
            best = priority;
            selected = i;
        }
    }
    require(selected >= 0, "no eligible card");
    return selected;
}

// The simulator and the quiz use exactly the same integer learner transition.
// The observed answer is supplied by the caller. Return the pre-update prediction.
inline I observe(State& s, int id, bool correct, I rate) {
    require(id >= 0 && id < N && s.tick < MAX_TICKS, "learner step bounds");
    auto& net = s.net;
    auto x = features(s, id);
    auto a = infer(net, x);
    I delta = (correct ? 999 : 0) - a.prediction;
    net.o = clamp(net.o + mul(rate, delta), -2000, 2000);
    for (int j = 0; j < H; ++j) {
        I old = net.v[j];
        net.v[j] = clamp(old + mul(mul(rate, delta), a.hidden[j]), -2000, 2000);
        if (a.raw[j] <= 0 || a.raw[j] >= 999) continue;
        I gradient = mul(rate, mul(delta, old));
        net.b[j] = clamp(net.b[j] + gradient, -2000, 2000);
        for (int k = 0; k < F; ++k)
            net.w[j][k] = clamp(net.w[j][k] + mul(gradient, x[k]), -2000, 2000);
    }
    auto& q = s.q[id];
    q.last = ++s.tick;
    ++q.seen;
    if (correct) ++q.correct;
    q.mastery = clamp(q.mastery + (correct ? (999 - q.mastery) * 35 / 100
                                           : -(q.mastery * 20 / 100)));
    q.error = (3 * q.error + std::abs(delta)) / 4;
    q.recall = infer(net, features(s, id)).prediction;
    return a.prediction;
}

inline void invariant(const State& s) {
    require(s.tick >= 0 && s.tick <= MAX_TICKS, "tick bound");
    auto weight = [](I x) { require(x >= -2000 && x <= 2000, "weight bound"); };
    for (const auto& row : s.net.w) for (I x : row) weight(x);
    for (I x : s.net.b) weight(x);
    for (I x : s.net.v) weight(x);
    weight(s.net.o);
    I visits = 0;
    for (int i = 0; i < N; ++i) {
        const auto& q = s.q[i];
        require(q.correct >= 0 && q.correct <= q.seen && q.seen <= s.tick &&
                q.last >= q.seen && q.last <= s.tick && (q.seen == 0) == (q.last == 0),
                "history bounds");
        auto point = coord(s, i);
        require(unmorton6(morton6(point)) == point, "Morton6 round trip");
        visits += q.seen;
    }
    require(visits == s.tick, "visit ledger");
}
}  // namespace tutor
