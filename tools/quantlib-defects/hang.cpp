// The firefly algorithm with one firefly moving by differential evolution never ends.
#include <ql/qldefines.hpp>
#include <ql/experimental/math/fireflyalgorithm.hpp>
#include <iostream>
using namespace QuantLib;
struct F : CostFunction { Real value(const Array& x) const override { return DotProduct(x, x); } Array values(const Array& x) const override { return x; } };
int main() {
    F f; NonhomogeneousBoundaryConstraint c(Array(2, -1.0), Array(2, 1.0));
    for (Size de : {3, 1}) { std::cout << de << " fireflies by differential evolution: " << std::flush;
        Problem p(f, c, Array(2, 0.5)); FireflyAlgorithm a(10, ext::make_shared<ExponentialIntensity>(1., .1, 1.), ext::make_shared<GaussianWalk>(0.1, 0.9, 42), de, 1.0, 0.5, 42);
        a.minimize(p, EndCriteria(10, 5, 1e-8, 1e-8, 1e-8)); std::cout << "done" << std::endl; }
}
