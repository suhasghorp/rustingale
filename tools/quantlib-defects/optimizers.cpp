// Particle swarm, firefly, random walks, quadrature over several dimensions.
#include <ql/qldefines.hpp>
#include <ql/experimental/math/fireflyalgorithm.hpp>
#include <ql/experimental/math/particleswarmoptimization.hpp>
#include <ql/experimental/math/multidimintegrator.hpp>
#include <ql/experimental/math/multidimquadrature.hpp>
#include <ql/experimental/math/polarstudenttrng.hpp>
#include <ql/experimental/math/zigguratrng.hpp>
#include <ql/math/integrals/trapezoidintegral.hpp>
#include <ql/math/integrals/simpsonintegral.hpp>
#include <iomanip>
#include <iostream>
#include <set>
using namespace QuantLib;

struct F : CostFunction {
    std::function<Real(const Array&)> f;
    F(std::function<Real(const Array&)> f) : f(std::move(f)) {}
    Real value(const Array& x) const override { return f(x); }
    Array values(const Array& x) const override { return Array(1, f(x)); }
};
Real rosenbrock(const Array& x) {
    Real r = 0;
    for (Size i = 0; i + 1 < x.size(); i++) { Real t = x[i+1]-x[i]*x[i]; r += (x[i]-1)*(x[i]-1)+100*t*t; }
    return r;
}
void print(const char* s, const std::vector<Real>& v) { std::cout << s; for (Real x : v) std::cout << " " << x; std::cout << std::endl; }

// topologies on fixed personal bests: which particle does each one follow?
template <class T> struct Open : T {
    using T::T;
    void run(std::vector<Array>& pbx, Array& pbf, std::vector<Array>& gbx, Array& gbf) {
        this->pBX_ = &pbx; this->pBF_ = &pbf; this->gBX_ = &gbx; this->gBF_ = &gbf; this->findSocialBest();
    }
};
template <class T> void topology(const char* s, Open<T>& t, const std::vector<Real>& f) {
    Size M = f.size(); std::vector<Array> pbx, gbx(M, Array(1, -1.0)); Array pbf(f.begin(), f.end()), gbf(M, -1.0);
    for (Size i = 0; i < M; i++) pbx.emplace_back(1, Real(i));
    t.setSize(M); t.run(pbx, pbf, gbx, gbf);
    std::cout << s << " follows:"; for (auto& x : gbx) std::cout << " " << x[0];
    std::cout << "; value:"; for (Real x : gbf) std::cout << " " << x; std::cout << std::endl;
}
template <class I> struct OpenI : I {
    using I::I;
    std::vector<Real> run(Size M, const std::vector<Real>& best, Size maxIt) {
        std::vector<Array> v(M, Array(1, 1.0)); Array pbf(M, 0.0); this->V_ = &v; this->pBF_ = &pbf;
        this->setSize(M, 1, 1.0, EndCriteria(maxIt, 2, 1e-8, 1e-8, 1e-8)); std::vector<Real> r;
        for (Real b : best) { pbf = Array(M, b); v = std::vector<Array>(M, Array(1, 1.0)); this->setValues(); r.push_back(v[0][0]); }
        return r;
    }
};
struct Still : FireflyAlgorithm::RandomWalk { void walkImpl(Array& x) override { x *= 0.0; } };
struct Probe : FireflyAlgorithm::Intensity {
    Size calls = 0; Real intensityImpl(Real, Real, Real) override { ++calls; return 0.1; }
};
struct Steps : DecreasingGaussianWalk {
    using DecreasingGaussianWalk::DecreasingGaussianWalk;
    void walkImpl(Array& x) override { DecreasingGaussianWalk::walkImpl(x); seen.push_back(delta_); }
    std::vector<Real> seen;
};
// firefly with the population readable
struct Fire : FireflyAlgorithm {
    using FireflyAlgorithm::FireflyAlgorithm;
    void consistent(Problem& p) {
        Size bad = 0; for (auto& v : values_) bad += std::abs(p.value(x_[v.second]) - v.first) > 1e-12;
        std::cout << "  fireflies whose value is not that of their position: " << bad << " of " << values_.size() << std::endl;
    }
};
// a topology without the faults of QuantLib's: all follow the best
struct Best : ParticleSwarmOptimization::Topology {
    void setSize(Size) override {}
    void findSocialBest() override {
        Size b = std::min_element(pBF_->begin(), pBF_->end()) - pBF_->begin();
        for (Size i = 0; i < gBX_->size(); i++) { (*gBX_)[i] = (*pBX_)[b]; (*gBF_)[i] = (*pBF_)[b]; }
    }
};
int main() {
    std::cout << std::setprecision(15);
    { // quadrature
        auto f = [](const std::vector<Real>& x) { Real p = 1; for (Real i : x) p *= std::exp(-i*i)*std::cos(i); return p; };
        std::function<Real(const std::vector<Real>&)> s = f;
        std::function<std::vector<Real>(const std::vector<Real>&)> v = [&](const std::vector<Real>& x) { return std::vector<Real>{f(x), 2*f(x)}; };
        for (Size d = 1; d <= 4; ++d) {
            GaussianQuadMultidimIntegrator q(d, 9);
            std::cout << "quadrature dimension " << d << ": " << q(s); print(", as vector:", q.integrate<std::vector<Real>>(v));
        }
        GaussianQuadMultidimIntegrator q(2, 8, 0.3); std::cout << "quadrature mu 0.3: " << q(s) << std::endl;
        GaussianQuadMultidimIntegrator q3(3, 3); print("quadrature order 3, as vector:", q3.integrate<std::vector<Real>>(v));
        std::cout << "quadrature order 3: " << q3(s) << std::endl;
        std::function<Real(const std::vector<Real>&)> g = [](const std::vector<Real>& x) { return x[0]*x[0] + x[1]*std::exp(x[2]); };
        std::vector<ext::shared_ptr<Integrator>> in{ext::make_shared<TrapezoidIntegral<Default>>(1e-3, 20), ext::make_shared<SimpsonIntegral>(1e-5, 20), ext::make_shared<TrapezoidIntegral<MidPoint>>(1e-4, 20)};
        std::cout << "grid: " << MultidimIntegral(in)(g, {0., 1., -1.}, {1., 3., 0.5}) << std::endl;
    }
    { // random numbers
        PolarStudentTRng<MersenneTwisterUniformRng> t(4.0, 42); ZigguratRng z(42);
        std::vector<Real> a, b; for (int i = 0; i < 6; i++) { a.push_back(t.next().value); b.push_back(z.next().value); }
        print("student:", a); print("ziggurat:", b);
        Real m2 = 0, m4 = 0, tail = 0; for (int i = 0; i < 4000000; i++) { Real x = z.next().value; m2 += x*x; m4 += x*x*x*x; tail += std::abs(x) > 3.442619855899; }
        std::cout << "ziggurat moments " << m2/4e6 << " " << m4/4e6 << " tail " << tail/4e6 << std::endl;
        for (Size d : {2, 3, 5}) {
            IsotropicRandomWalk<std::uniform_real_distribution<>, std::mt19937> w(std::mt19937(7), std::uniform_real_distribution<>(1.0, std::nextafter(1.0, 2.0)), d, Array(), 11);
            Array x(d), s2(d, 0.0); for (int i = 0; i < 1000000; i++) { w.nextReal(x.begin()); s2 += x*x; }
            std::cout << "mean squared components on a sphere, dimension " << d << ":"; for (Real y : s2) std::cout << " " << y/1e6; std::cout << std::endl;
        }
        // the same seed for the radius and the direction, as FireflyAlgorithm does: share of directions seen with a large radius
        IsotropicRandomWalk<LevyFlightDistribution, std::mt19937> w(std::mt19937(7), LevyFlightDistribution(1.0, 1.5), 3, Array(), 7);
        Array x(3); Real up = 0, right = 0, n = 0, all = 0;
        for (int i = 0; i < 1000000; i++) { w.nextReal(x.begin()); Real r = Norm2(x); all += x[1] > 0; if (r > 4) { n++; up += x[1] > 0.0; right += x[2] > 0; } }
        std::cout << "radius above 4, dimension 3: " << n << ", of which with x1 > 0: " << up/n << ", x2 > 0: " << right/n << " (all: " << all/1e6 << ")" << std::endl;
    }
    { // topologies
        std::vector<Real> f{5, 3, 8, 1, 9, 7, 2, 6};
        Open<GlobalTopology> g; topology("global", g, f);
        Open<KNeighbors> k1(1), k2(2); topology("1 neighbour", k1, f); topology("2 neighbours", k2, f);
        Open<ClubsTopology> c(3, 3, 3, 1, 100, 42); topology("3 clubs, all in each", c, f);
        Open<ClubsTopology> c2(1, 1, 1, 1, 100, 42); topology("1 club", c2, f);
    }
    { // inertia
        OpenI<AdaptiveInertia> a(0.1, 2.0, 5, 2); print("adaptive, improving:", a.run(2, {5, 4, 3, 2, 1}, 10));
        OpenI<AdaptiveInertia> b(0.1, 2.0, 5, 2); print("adaptive, not improving:", b.run(2, {5, 5, 5, 5, 5, 5, 5, 5, 5}, 10));
        OpenI<DecreasingInertia> d(0.5); print("decreasing over 4:", d.run(2, {5, 5, 5, 5}, 4));
    }
    { // phi below 4
        NonhomogeneousBoundaryConstraint c(Array(2, -1.0), Array(2, 4.0)); F f(rosenbrock);
        Problem p(f, c, Array(2, 0.0));
        ParticleSwarmOptimization pso(20, ext::make_shared<KNeighbors>(2), ext::make_shared<TrivialInertia>(), 1.5, 1.5, 42ul);
        pso.minimize(p, EndCriteria(500, 100, 1e-8, 1e-8, 1e-8)); std::cout << "pso, phi 3: " << p.currentValue() << " " << p.functionValue() << std::endl;
    }
    { // swarms that follow the best particle
        NonhomogeneousBoundaryConstraint c(Array(3, -1.0), Array(3, 4.0)); F f(rosenbrock); Array x(3, 0.0);
        std::vector<ext::shared_ptr<ParticleSwarmOptimization::Inertia>> in{ext::make_shared<TrivialInertia>(), ext::make_shared<SimpleRandomInertia>(0.4, 7), ext::make_shared<LevyFlightInertia>(1.5, 1000, 7)};
        for (auto& i : in) {
            Problem p(f, c, x); ParticleSwarmOptimization pso(15, ext::make_shared<Best>(), i, 2.05, 2.05, 42ul);
            auto e = pso.minimize(p, EndCriteria(40, 39, 1e-8, 1e-8, 1e-8)); std::cout << "swarm of 15: " << p.currentValue() << " " << p.functionValue() << " " << e << " " << p.functionEvaluation() << std::endl;
        }
        Problem p(f, c, x); ParticleSwarmOptimization pso(15, ext::make_shared<Best>(), in[0], 0.6, 1.4, 1.3, 42ul);
        auto e = pso.minimize(p, EndCriteria(1000, 5, 1e-8, 1e-8, 1e-8)); std::cout << "swarm of 15, inertia 0.6: " << p.currentValue() << " " << p.functionValue() << " " << e << " " << p.functionEvaluation() << std::endl;
    }
    { // firefly
        NonhomogeneousBoundaryConstraint c(Array(3, -1.0), Array(3, 4.0)); F f(rosenbrock); EndCriteria ec(3, 2, 1e-8, 1e-8, 1e-8);
        for (Size de : {0, 5, 20}) {
            Problem p(f, c, Array(3, 0.0)); auto in = ext::make_shared<Probe>();
            Fire a(20, in, ext::make_shared<Still>(), de, 1.0, 0.5, 42); a.minimize(p, EndCriteria(3, 2, 1e-8, 1e-8, 1e-8));
            std::cout << "firefly, " << de << " by differential evolution: attractions " << in->calls << std::endl; a.consistent(p);
        }
        Problem p(f, c, Array(3, 0.0)); auto w = ext::make_shared<Steps>(1.0, 0.9, 42);
        FireflyAlgorithm a(4, ext::make_shared<ExponentialIntensity>(1., .1, 1.), w, 0, 1.0, 0.5, 42); a.minimize(p, EndCriteria(5, 4, 1e-8, 1e-8, 1e-8));
        print("decreasing walk, 4 fireflies:", w->seen);
        for (Size de : {0, 20, 50}) for (Size it : {2000}) {
            Real avg = 0; for (unsigned s = 1; s <= 20; s++) { Problem q(f, c, Array(3, 0.0));
                FireflyAlgorithm b(50, ext::make_shared<ExponentialIntensity>(1., .1, 1.), ext::make_shared<GaussianWalk>(0.1, 0.9, s), de, 0.6, 0.5, s); b.minimize(q, EndCriteria(it, it-1, 1e-8, 1e-8, 1e-8)); avg += q.functionValue()/20; }
            std::cout << "rosenbrock 3d, 50 fireflies, " << de << " de: " << avg << std::endl;
        }
    }
}
