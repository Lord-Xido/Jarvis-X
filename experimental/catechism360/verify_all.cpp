// Independent replay of the complete policy grid. No shared model or codec code.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using V = std::array<int, 5>;
using H = std::array<int, 4>;
struct Item {
    int mastery = 100, seen = 0, hit = 0, last = 0, error = 500;
};
struct Score {
    int retain = 0, loss = 0, correct = 0;
    int objective() const { return 2 * (60 * 999 - retain) + loss; }
};

int bound(int n, int lo = 0, int hi = 999) { return n < lo ? lo : n > hi ? hi : n; }
int prod(int a, int b) { return int(std::int64_t(a) * b / 1000); }
std::uint32_t rand32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

struct Model {
    std::array<V, 4> w{{
        {400, 200, -150, 250, -200}, {200, 100, 300, 150, -100},
        {100, 400, -100, 200, -250}, {250, 100, 100, 100, -150}
    }};
    H bias{100, 150, 50, 150}, out{300, 250, 200, 150};
    int intercept = 250;

    int eval(const V& x, H* hidden = nullptr, H* raw = nullptr) const {
        H r{}, h{};
        int y = intercept;
        for (int j = 0; j < 4; ++j) {
            r[j] = bias[j];
            for (int k = 0; k < 5; ++k) r[j] += prod(w[j][k], x[k]);
            h[j] = bound(r[j]);
            y += prod(out[j], h[j]);
        }
        if (hidden) *hidden = h;
        if (raw) *raw = r;
        return bound(y, 1, 998);
    }

    void update(const V& x, const H& h, const H& r, int err, int rate) {
        auto prior = out;
        intercept = bound(intercept + prod(rate, err), -2000, 2000);
        for (int j = 0; j < 4; ++j) {
            out[j] = bound(out[j] + prod(prod(rate, err), h[j]), -2000, 2000);
            int grad = r[j] > 0 && r[j] < 999 ? prod(rate, prod(err, prior[j])) : 0;
            bias[j] = bound(bias[j] + grad, -2000, 2000);
            for (int k = 0; k < 5; ++k)
                w[j][k] = bound(w[j][k] + prod(grad, x[k]), -2000, 2000);
        }
    }
};

Score evaluate(int lr, int prediction_weight, int age_weight) {
    Score totals;
    for (unsigned lane = 0; lane < 60; ++lane) {
        std::uint32_t seed = 1234567u + lane * 7919u;
        int ability = 180 + rand32(seed + 1) % 420;
        int gain = 150 + rand32(seed + 2) % 300;
        int forget = 2 + rand32(seed + 3) % 13;
        std::array<int, 12> memory{};
        std::array<Item, 12> table{};
        Model model;
        int loss = 0;
        for (int j = 0; j < 12; ++j) {
            int noise = int(rand32(seed + 100 + j) % 101) - 50;
            memory[j] = bound(ability - (150 + 100 * (j % 6)) / 3 + noise, 40);
        }
        for (int t = 0; t < 72; ++t) {
            for (int& m : memory) m = std::max(40, m - forget);
            int selected = -1, best = -1;
            V chosen{};
            for (int j = 0; j < 12; ++j) {
                const auto& a = table[j];
                int previous = j % 6 ? table[j - 1].mastery : 999;
                if (previous < 500) continue;
                V x{a.mastery, a.seen ? a.hit * 999 / a.seen : 500,
                    bound((t - a.last) * 75), previous, 150 + 100 * (j % 6)};
                int score = 2 * (999 - a.mastery) + prod(prediction_weight, 999 - model.eval(x))
                          + prod(age_weight, bound((t - a.last) * 70)) + a.error / 2
                          + (!a.seen ? 400 : 0);
                if (score > best) {
                    best = score;
                    selected = j;
                    chosen = x;
                }
            }
            if (selected < 0) throw std::runtime_error("no card");
            int j = selected;
            H h, r;
            int prediction = model.eval(chosen, &h, &r);
            int draw = rand32(seed + 10000u + t * 131u + j * 17u) % 1000;
            int ok = draw < memory[j];
            int err = 999 * ok - prediction;
            loss += err * err / 999;
            totals.correct += ok;
            memory[j] += (999 - memory[j]) * gain / 1000;
            model.update(chosen, h, r, err, lr);
            auto& a = table[j];
            a.mastery = bound(a.mastery + (ok ? (999 - a.mastery) * 35 / 100
                                               : -(a.mastery * 20 / 100)));
            a.error = (3 * a.error + std::abs(err)) / 4;
            ++a.seen;
            a.hit += ok;
            a.last = t + 1;
        }
        int sum = 0;
        for (int m : memory) sum += m;
        totals.retain += sum / 12;
        totals.loss += loss / 72;
    }
    return totals;
}

void check_trace() {
    std::ifstream file("optimizer_trace.csv");
    std::string row;
    if (!std::getline(file, row) ||
        row != "cursor,lr,pred,age,objective,retention,brier,correct,parent_objective,"
               "accepted,best_objective")
        throw std::runtime_error("missing or invalid ledger header");
    int best = evaluate(100, 1000, 1000).objective();
    int accepted = 0;
    for (int i = 0; i < 1000; ++i) {
        int lr = 25 + 25 * (i / 100), pred = 250 * ((i / 10) % 10), age = 250 * (i % 10);
        auto v = evaluate(lr, pred, age);
        int score = v.objective();
        std::ostringstream expected;
        expected << i << ',' << lr << ',' << pred << ',' << age << ',' << score << ','
                 << v.retain << ',' << v.loss << ',' << v.correct << ',' << best << ','
                 << int(score < best) << ',' << std::min(score, best);
        if (!std::getline(file, row) || row != expected.str())
            throw std::runtime_error("independent score mismatch at " + std::to_string(i));
        if (score < best) {
            best = score;
            ++accepted;
        }
    }
    if (std::getline(file, row) || !file.eof()) throw std::runtime_error("ledger length");
    std::cout << "PASS independent replay of 1000 policies and 4320000 learner transitions, "
              << accepted << " accepted, final objective " << best << '\n';
}
}  // namespace

int main() {
    try {
        check_trace();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
