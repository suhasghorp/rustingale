// How far rounding noise moves the least-squares regression on each basis.
#include <ql/qldefines.hpp>
#include <ql/models/marketmodels/all.hpp>
#include <ql/models/marketmodels/products/singleproductcomposite.hpp>
#include <ql/models/marketmodels/evolvers/all.hpp>
#include <ql/models/marketmodels/callability/all.hpp>
#include <ql/models/marketmodels/products/all.hpp>
#include <ql/models/marketmodels/products/multistep/all.hpp>
#include <ql/models/marketmodels/products/onestep/all.hpp>
#include <ql/models/marketmodels/products/pathwise/all.hpp>
#include <ql/models/marketmodels/models/all.hpp>
#include <ql/models/marketmodels/correlations/all.hpp>
#include <ql/models/marketmodels/browniangenerators/all.hpp>
#include <ql/models/marketmodels/evolvers/lognormalfwdrateiballand.hpp>
#include <ql/models/marketmodels/evolvers/lognormalfwdrateballand.hpp>
#include <ql/models/marketmodels/evolvers/lognormalfwdrateipc.hpp>
#include <ql/models/marketmodels/evolvers/lognormalfwdratepc.hpp>
#include <ql/models/marketmodels/evolvers/lognormalfwdrateeuler.hpp>
#include <ql/models/marketmodels/callability/bermudanswaptionexercisevalue.hpp>
#include <ql/models/marketmodels/callability/swapforwardbasissystem.hpp>
#include <ql/models/marketmodels/pathwiseaccountingengine.hpp>
#include <ql/models/marketmodels/marketmodeldifferences.hpp>
#include <ql/models/marketmodels/accountingengine.hpp>
#include <ql/models/marketmodels/utilities.hpp>
#include <ql/methods/montecarlo/genericlsregression.hpp>
#include <ql/math/statistics/sequencestatistics.hpp>
#include <ql/instruments/payoffs.hpp>
#include <iostream>
#include <iomanip>
#include <numeric>
using namespace QuantLib;
const Size N = 6;
std::vector<Time> rt, pt; std::vector<Real> acc(N, 0.5); std::vector<Rate> fw;
ext::shared_ptr<MarketModel> model(const EvolutionDescription& e, Real vol = 0.2, std::vector<Rate> f = fw) {
    return ext::make_shared<FlatVol>(std::vector<Volatility>(N, vol),
        ext::make_shared<ExponentialForwardCorrelation>(rt, 0.5, 0.2, 1.0), e, e.numberOfSteps() < N ? N : 3, f, std::vector<Spread>(N, 0.01));
}
SobolBrownianGeneratorFactory sobol(SobolBrownianGenerator::Diagonal, 42);
void show(const std::string& s, const std::vector<Real>& v) {
    std::cout << s << ":"; for (Real x : v) std::cout << " " << x << ","; std::cout << std::endl;
}
void price(const std::string& s, const Clone<MarketModelMultiProduct>& p, Size paths = 1023) {
    const EvolutionDescription& e = p->evolution();
    auto ev = ext::make_shared<LogNormalFwdRatePc>(model(e), sobol, moneyMarketMeasure(e));
    AccountingEngine a(ev, p, 0.95);
    SequenceStatisticsInc st(p->numberOfProducts());
    a.multiplePathValues(st, paths);
    show(s, st.mean());
}
template <class F> void attempt(const std::string& s, F f) {
    try { f(); } catch (std::exception& e) { std::cout << s << " fails: " << e.what() << std::endl; }
}
#include <ql/math/matrixutilities/svd.hpp>
#include <random>
int main() {
    std::cout << std::setprecision(12);
    for (Size i = 0; i <= N; ++i) rt.push_back(0.5 * (i + 1));
    for (Size i = 0; i < N; ++i) fw.push_back(0.04 + 0.002 * i);
    std::vector<Time> ex(rt.begin(), rt.end() - 1);
    EvolutionDescription evo(rt, ex);
    std::vector<ext::shared_ptr<Payoff>> pay(N, ext::make_shared<PlainVanillaPayoff>(Option::Call, 0.045));
    BermudanSwaptionExerciseValue v(rt, pay); NothingExerciseValue control(rt); MultiStepNothing nothing(evo, 1, N);
    for (int b = 0; b < 2; ++b) {
        Clone<MarketModelBasisSystem> basis = b ? Clone<MarketModelBasisSystem>(SwapForwardBasisSystem(rt, ex)) : Clone<MarketModelBasisSystem>(SwapBasisSystem(rt, ex));
        LogNormalFwdRatePc ev(model(evo), sobol, moneyMarketMeasure(evo));
        std::vector<std::vector<NodeData>> data; std::vector<std::vector<Real>> coeff;
        collectNodeData(ev, nothing, *basis, v, control, 4095, data);
        for (int k = 0; k < 6; ++k) {
            auto d = data; std::mt19937 g(k); std::uniform_real_distribution<> u(-1e-15, 1e-15);
            if (k) for (auto& s : d) for (auto& n : s) for (auto& x : n.values) x *= 1 + u(g);
            std::cout << b << " " << genericLongstaffSchwartzRegression(d, coeff) * 0.95 << " last coefficient of exercise 2: " << coeff[1].back() << std::endl;
        }
    }
}
