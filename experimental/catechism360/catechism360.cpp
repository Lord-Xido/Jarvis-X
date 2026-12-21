// JARVIS-X Omega3, 360D catechistic ANN optimizer v2.
#include "snapshot.hpp"
#include <chrono>
#include <numeric>
#include <utility>

namespace tutor {
constexpr int LANES = 60, STEPS = 72, COUNT = 1000, DIM = 6 * LANES;
constexpr std::uint32_t TRAIN = 1234567u, HOLDOUT = 85234567u;
using Coord = std::array<I, DIM>;
using Address = std::array<std::uint8_t, DIM * 10 / 8>;
constexpr std::size_t EVAL_BYTES = 36 + LANES * (76 + STATE_BYTES) + Address{}.size();

struct Lane {
    State s;
    std::array<I, N> memory{};
    I ability = 0, gain = 0, forget = 0, retention = 0, pred = 0, brier = 0, correct = 0;
};

struct Evaluation {
    Policy policy;
    std::vector<Lane> lanes;
    I objective = 0, retention = 0, brier = 0, correct = 0;
};

std::uint32_t mix(std::uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

Address encode360(const Coord& point) {
    Address address{};
    for (int j = 0; j < DIM; ++j) {
        require(point[j] >= 0 && point[j] < 1000, "360D coordinate");
        for (int b = 0; b < 10; ++b) {
            int k = b * DIM + j;
            if ((point[j] >> b) & 1) address[k / 8] |= std::uint8_t(1u << (k % 8));
        }
    }
    return address;
}

Coord decode360(const Address& address) {
    Coord point{};
    for (int j = 0; j < DIM; ++j) {
        for (int b = 0; b < 10; ++b) {
            int k = b * DIM + j;
            point[j] |= I((address[k / 8] >> (k % 8)) & 1u) << b;
        }
        require(point[j] < 1000, "360D hole");
    }
    return point;
}

Coord coordinates(const Evaluation& e) {
    require(e.lanes.size() == LANES, "360D lane count");
    Coord a{};
    for (int j = 0; j < LANES; ++j) {
        const auto& l = e.lanes[j];
        // Validate before multiplying a field supplied by a snapshot.
        require(l.forget >= 2 && l.forget <= 14, "forgetting rate");
        const Coord6 values{l.ability, l.gain, l.forget * 50, l.retention, l.pred, l.brier};
        std::copy(values.begin(), values.end(), a.begin() + 6 * j);
    }
    return a;
}

I mean_memory(const Lane& l) {
    return std::accumulate(l.memory.begin(), l.memory.end(), I(0)) / N;
}

Lane simulate(Policy policy, std::uint32_t seed) {
    Lane l;
    l.ability = 180 + mix(seed + 1) % 420;
    l.gain = 150 + mix(seed + 2) % 300;
    l.forget = 2 + mix(seed + 3) % 13;
    for (int i = 0; i < N; ++i)
        l.memory[i] = clamp(l.ability - cards[i].z / 3 + I(mix(seed + 100 + i) % 101) - 50, 40);
    I sum_prediction = 0, sum_brier = 0;
    for (int t = 0; t < STEPS; ++t) {
        for (auto& m : l.memory) m = std::max<I>(40, m - l.forget);
        int i = choose(l.s, policy);
        bool correct = I(mix(seed + 10000u + t * 131u + i * 17u) % 1000) < l.memory[i];
        I prediction = observe(l.s, i, correct, policy.lr);
        I d = (correct ? 999 : 0) - prediction;
        sum_prediction += prediction;
        sum_brier += d * d / 999;
        if (correct) ++l.correct;
        // Exposure strengthens simulated memory even when a correction was needed.
        l.memory[i] += (999 - l.memory[i]) * l.gain / 1000;
    }
    l.retention = mean_memory(l);
    l.pred = sum_prediction / STEPS;
    l.brier = sum_brier / STEPS;
    return l;
}

Evaluation evaluate(Policy policy, int count = LANES, std::uint32_t seed = TRAIN) {
    Evaluation e;
    e.policy = policy;
    e.lanes.reserve(count);
    for (int j = 0; j < count; ++j) {
        auto l = simulate(policy, seed + j * 7919u);
        e.retention += l.retention;
        e.brier += l.brier;
        e.correct += l.correct;
        e.lanes.push_back(l);
    }
    e.objective = 2 * (count * 999 - e.retention) + e.brier;
    return e;
}

Bytes pack(const Evaluation& e) {
    Bytes bytes;
    bytes.reserve(EVAL_BYTES);
    for (I v : {360, e.policy.lr, e.policy.pred, e.policy.age, e.objective, e.retention,
                e.brier, e.correct, I(e.lanes.size())}) put(bytes, v);
    for (const auto& l : e.lanes) {
        for (I v : {l.ability, l.gain, l.forget, l.retention, l.pred, l.brier, l.correct})
            put(bytes, v);
        for (I m : l.memory) put(bytes, m);
        append_state(bytes, l.s);
    }
    if (e.lanes.size() == LANES) {
        auto address = encode360(coordinates(e));
        bytes.insert(bytes.end(), address.begin(), address.end());
    }
    return bytes;
}

Evaluation unpack(const Bytes& bytes) {
    Reader r{bytes};
    require(r.get() == 360, "evaluation version");
    Evaluation e;
    e.policy = {r.get(), r.get(), r.get()};
    const auto& p = e.policy;
    require(p.lr >= 25 && p.lr <= 250 && p.lr % 25 == 0 &&
            p.pred >= 0 && p.pred <= 2250 && p.pred % 250 == 0 &&
            p.age >= 0 && p.age <= 2250 && p.age % 250 == 0, "policy outside grid");
    e.objective = r.get();
    e.retention = r.get();
    e.brier = r.get();
    e.correct = r.get();
    I count = r.get();
    require(count == LANES || count == 20, "evaluation lane count");
    I retention = 0, brier = 0, correct = 0;
    for (I j = 0; j < count; ++j) {
        Lane l;
        l.ability = r.get();
        l.gain = r.get();
        l.forget = r.get();
        require(l.ability >= 180 && l.ability <= 599 && l.gain >= 150 && l.gain <= 449 &&
                l.forget >= 2 && l.forget <= 14, "scenario bounds");
        l.retention = r.get();
        l.pred = r.get();
        l.brier = r.get();
        l.correct = r.get();
        for (auto& m : l.memory) {
            m = r.get();
            require(m >= 40 && m <= 999, "memory bound");
        }
        l.s = read_state(r);
        require(l.s.tick == STEPS && l.retention == mean_memory(l) && l.pred >= 1 &&
                l.pred <= 998 && l.brier >= 0 && l.brier <= 999, "lane metrics");
        I hits = 0;
        for (const auto& q : l.s.q) hits += q.correct;
        require(hits == l.correct, "correct ledger");
        retention += l.retention;
        brier += l.brier;
        correct += l.correct;
        e.lanes.push_back(l);
    }
    require(retention == e.retention && brier == e.brier && correct == e.correct &&
            e.objective == 2 * (count * 999 - retention) + brier, "aggregates");
    if (count == LANES) {
        Address address{};
        require(r.at + address.size() == bytes.size(), "address length");
        std::copy_n(bytes.begin() + r.at, address.size(), address.begin());
        r.at += address.size();
        require(decode360(address) == coordinates(e), "embedded 360D address");
    }
    require(r.at == bytes.size(), "evaluation length");
    return e;
}

Evaluation restore(const Evaluation& candidate, bool inject_fault = false) {
    auto bytes = pack(candidate);
    auto cube = lift(bytes);
    if (inject_fault) cube[0] ^= 1;
    auto decoded = unlift(cube, bytes.size());
    require(decoded == bytes, "candidate lift mismatch");
    auto result = unpack(decoded);
    require(pack(result) == bytes, "evaluation replay mismatch");
    return result;
}

struct Optimizer {
    I cursor = 0, accepted = 0;
    Evaluation winner;
};

Bytes checkpoint(const Optimizer& o) {
    Bytes bytes;
    put(bytes, o.cursor);
    put(bytes, o.accepted);
    auto winner = pack(o.winner);
    bytes.insert(bytes.end(), winner.begin(), winner.end());
    return bytes;
}

bool optimizer_step(Optimizer& o, std::ostream* log = nullptr, bool fault = false) {
    if (o.cursor == COUNT) return false;
    require(o.cursor >= 0 && o.cursor < COUNT, "proposal cursor");
    Policy p{25 + 25 * (o.cursor / 100), 250 * ((o.cursor / 10) % 10), 250 * (o.cursor % 10)};
    auto candidate = restore(evaluate(p), fault);
    I prior = o.winner.objective;
    bool accept = candidate.objective < prior;
    if (log) {
        *log << o.cursor << ',' << p.lr << ',' << p.pred << ',' << p.age << ','
             << candidate.objective << ',' << candidate.retention << ',' << candidate.brier
             << ',' << candidate.correct << ',' << prior << ',' << accept << ','
             << std::min(prior, candidate.objective) << '\n';
    }
    if (accept) {
        o.winner = std::move(candidate);
        ++o.accepted;
    }
    ++o.cursor;
    return true;
}

void write_eval(const std::string& name, const Evaluation& e) {
    auto bytes = pack(e);
    write_binary(name + ".bin", bytes);
    write_binary(name + ".3d.bin", lift(bytes));
}

void report(std::ostream& f, const char* key, const Evaluation& e) {
    f << '"' << key << "\":{\"lr\":" << e.policy.lr
      << ",\"prediction_weight\":" << e.policy.pred << ",\"age_weight\":" << e.policy.age
      << ",\"objective\":" << e.objective << ",\"retention_sum\":" << e.retention
      << ",\"brier_sum\":" << e.brier << ",\"correct\":" << e.correct
      << ",\"lanes\":" << e.lanes.size() << '}';
}

template<typename Test>
void expect_error(Test test, const char* message) {
    try {
        test();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error(message);
}

void geometry_tests() {
    for (int j = 0; j < DIM; ++j) {
        Coord point{};
        point[j] = 999;
        require(decode360(encode360(point)) == point, "axis boundary");
    }
    for (int t = 0; t < 100; ++t) {
        Coord point{};
        for (int j = 0; j < DIM; ++j) point[j] = mix(t * DIM + j) % 1000;
        require(decode360(encode360(point)) == point, "random address");
    }
    Coord corner{};
    corner.fill(999);
    require(decode360(encode360(corner)) == corner, "corner");
    corner[0] = 1000;
    expect_error([&] { encode360(corner); }, "accepted coordinate 1000");
    Address invalid{};
    invalid.fill(255);
    expect_error([&] { decode360(invalid); }, "accepted address hole");
    auto padded = lift(Bytes{7});
    padded.back() = 1;
    expect_error([&] { unlift(padded, 1); }, "accepted corrupt tile padding");
}

int run() {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    geometry_tests();
    const auto baseline = restore(evaluate({}));
    Optimizer o{0, 0, baseline};
    auto trace = output("optimizer_trace.csv");
    trace << "cursor,lr,pred,age,objective,retention,brier,correct,parent_objective,"
             "accepted,best_objective\n";
    for (int i = 0; i < COUNT; ++i) require(optimizer_step(o, &trace), "search stopped");
    trace.close();
    auto terminal = checkpoint(o);
    require(unlift(lift(terminal), terminal.size()) == terminal, "terminal lift");
    for (int i = 0; i < 1000; ++i)
        require(!optimizer_step(o) && checkpoint(o) == terminal, "terminal mutation");

    auto test_base = restore(evaluate({}, 20, HOLDOUT));
    auto test_winner = restore(evaluate(o.winner.policy, 20, HOLDOUT));
    write_eval("baseline", baseline);
    write_eval("winner", o.winner);
    write_eval("test_baseline", test_base);
    write_eval("test_winner", test_winner);
    write_binary("terminal.bin", terminal);
    write_binary("terminal.3d.bin", lift(terminal));
    auto point = coordinates(o.winner);
    auto address = encode360(point);
    write_binary("morton360.bin", Bytes(address.begin(), address.end()));
    auto csv = output("coordinates360.csv");
    csv << "lane,ability,gain,forget_scaled,retention,predicted_recall,brier\n";
    for (int j = 0; j < LANES; ++j) {
        csv << j;
        for (int k = 0; k < 6; ++k) csv << ',' << point[6 * j + k];
        csv << '\n';
    }
    csv.close();
    auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
    auto r = output("native_report.json");
    r << "{\"dimensions\":360,\"triples\":120,\"address_bytes\":450,\"candidate_evaluations\":"
      << COUNT << ",\"accepted\":" << o.accepted << ",\"rejected_or_tied\":" << COUNT - o.accepted
      << ",\"optimization_learner_cycles\":" << COUNT * LANES * STEPS
      << ",\"terminal_noop_checks\":1000,\"target\":\"1000^1000 = 10^3000\","
         "\"symbolic_tail\":\"10^3000 - 1000 absorbing optimizer calls\",\"milliseconds\":"
      << millis.count() << ',';
    report(r, "baseline", baseline);
    r << ',';
    report(r, "winner", o.winner);
    r << ',';
    report(r, "test_baseline", test_base);
    r << ',';
    report(r, "test_winner", test_winner);
    r << "}\n";
    r.close();
    std::cout << "Grid objective " << baseline.objective << " -> " << o.winner.objective
              << ", accepted " << o.accepted << ", holdout " << test_base.objective
              << " -> " << test_winner.objective << '\n';
    return 0;
}

I answer_step(State& state, int id, bool correct, I rate, bool fault = false) {
    State candidate = state;
    I prediction = observe(candidate, id, correct, rate);
    invariant(candidate);
    auto raw = serialize(candidate);
    auto cube = lift(raw);
    if (fault) cube[0] ^= 1;
    auto decoded = unlift(cube, raw.size());
    require(decoded == raw, "quiz candidate lift");
    State restored = deserialize(decoded);
    require(serialize(restored) == raw, "quiz restore");
    state = restored;
    return prediction;
}

int selftest() {
    geometry_tests();
    for (int j = 0; j < 6; ++j) {
        for (int k = 0; k < 1000; ++k) {
            Coord6 a{};
            a[j] = k;
            require(unmorton6(morton6(a)) == a, "6D axis test");
        }
    }
    std::uint32_t rng = 123;
    for (int t = 0; t < 10000; ++t) {
        Coord6 a{};
        for (I& v : a) {
            rng = rng * 1664525u + 1013904223u;
            v = rng % 1000;
        }
        require(unmorton6(morton6(a)) == a, "random 6D address");
    }
    expect_error([] { unmorton6(U(1) << 60); }, "accepted 61-bit address");
    State s;
    auto parent = serialize(s);
    expect_error([&] { answer_step(s, 0, true, 100, true); }, "accepted corrupt learner");
    require(serialize(s) == parent, "learner rollback");
    require(grade(0, "  Systematic instruction through questions and answers!  ")
            && !grade(0, "wrong"), "grading");
    require(choose(s, {}, "faith") == 0 && choose(s, {}, "compute") == 6, "prerequisites");
    answer_step(s, 0, true, 100);
    require(s.q[0].mastery == 414 && choose(s, {}, "faith") == 0, "first commit");
    answer_step(s, 0, true, 100);
    require(s.q[0].mastery >= 500 && choose(s, {}, "faith") == 1, "unlock");
    State a, b;
    for (int t = 0; t < 1000; ++t) {
        int i = choose(a, {}), j = choose(b, {});
        require(i == j, "schedule");
        answer_step(a, i, t % 5 != 0, 100);
        answer_step(b, j, t % 5 != 0, 100);
    }
    require(serialize(a) == serialize(b), "deterministic replay");

    // Candidate 2 would improve the baseline. Force an error before its commit,
    // then repeat the identical step and check that a valid candidate commits.
    Optimizer test{2, 0, restore(evaluate({}))};
    auto before = checkpoint(test);
    expect_error([&] { optimizer_step(test, nullptr, true); }, "accepted corrupt optimizer");
    require(checkpoint(test) == before, "optimizer rollback");
    require(optimizer_step(test) && test.accepted == 1 && test.cursor == 3, "retry");
    std::cout << "PASS 6D and 360D geometry, grading, rollback, retry and learner replay\n";
    return 0;
}

int parse_steps(std::string_view s) {
    int n = 0;
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, n);
    require(result.ec == std::errc{} && result.ptr == end && n > 0 && n <= MAX_TICKS,
            "steps must be a decimal integer from 1 to 100000");
    return n;
}

int session(int argc, char** argv, bool base) {
    std::string_view mode = argc > 1 ? argv[1] : "--demo";
    if (base && mode == "--selftest" && argc == 2) return selftest();
    bool demo = base && mode == "--demo";
    require(argc <= 6 && (demo || mode == "--quiz"), "invalid arguments, see --help");
    int steps = argc > 2 ? parse_steps(argv[2]) : 32;
    std::string_view topic = argc > 3 ? argv[3] : "all";
    require(topic == "all" || topic == "faith" || topic == "compute", "unknown topic");
    State s;
    Policy policy;
    std::string prefix;
    std::ofstream trace;
    if (base) {
        prefix = argc > 4 ? argv[4] : "catechism";
        if (argc > 5) s = deserialize(read_exact(argv[5], STATE_BYTES));
        require(s.tick <= MAX_TICKS - steps, "total tick limit");
        trace = output(prefix + ".csv");
        trace << "tick,id,correct,prediction,mastery,recall,error,address\n";
    } else {
        prefix = argc > 5 ? argv[5] : "optimized_session";
        auto bytes = read_exact(argc > 4 ? argv[4] : "winner.bin", EVAL_BYTES);
        auto profile = unpack(bytes);
        policy = profile.policy;
        require(pack(evaluate(policy)) == bytes, "profile replay failed");
        std::cout << "Verified policy (scale 1000) " << policy.lr << ' ' << policy.pred
                  << ' ' << policy.age << '\n';
    }
    for (int t = 0; t < steps; ++t) {
        int i = choose(s, policy, topic);
        const auto& card = cards[i];
        std::cout << "Q" << s.tick + 1 << " [" << card.topic << "] " << card.question << '\n';
        std::string answer;
        if (demo) {
            answer = s.tick % 5 == 0 ? "I do not know" : card.answer;
            std::cout << "Simulated answer: " << answer << '\n';
        } else {
            std::cout << "Answer: " << std::flush;
            if (!std::getline(std::cin, answer) || answer == ":quit") break;
        }
        bool ok = grade(i, answer);
        I pre = answer_step(s, i, ok, policy.lr);
        auto& q = s.q[i];
        auto address = morton6(coord(s, i));
        std::cout << (ok ? "Correct: " : "Correction: ") << card.answer << ". " << card.note
                  << "\nMastery " << q.mastery << "/999, recall " << q.recall
                  << "/999, residual " << q.error << "/999, address 0x" << std::hex
                  << address << std::dec << '\n';
        if (base) trace << s.tick << ',' << i << ',' << ok << ',' << pre << ',' << q.mastery
                        << ',' << q.recall << ',' << q.error << ',' << address << '\n';
    }
    if (base) trace.close();
    auto raw = serialize(s);
    write_binary(prefix + ".state.bin", raw);
    write_binary(prefix + (base ? ".omega3.bin" : ".3d.bin"), lift(raw));
    std::cout << "Committed " << s.tick << " cycles\n";
    return 0;
}
}  // namespace tutor

int main(int argc, char** argv) {
    try {
        if (argc == 1) return tutor::run();
        std::string_view mode(argv[1]);
        if (mode == "--base") return tutor::session(argc - 1, argv + 1, true);
        if (mode == "--quiz") return tutor::session(argc, argv, false);
        if (mode == "--help" && argc == 2) {
            std::cout << "No arguments: evaluate the grid in the working directory.\n"
                         "--quiz [steps] [all|faith|compute] [profile.bin] [prefix]\n"
                         "--base --demo|--quiz [steps] [all|faith|compute] [prefix] [state.bin]\n"
                         "--base --selftest\n";
            return 0;
        }
        throw std::runtime_error("invalid arguments, see --help");
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
