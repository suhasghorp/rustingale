// Market-model products: values, and the faults in the composites and the TARN.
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
int main() {
    std::cout << std::setprecision(15);
    for (Size i = 0; i <= N; ++i) rt.push_back(0.5 * (i + 1));
    pt.assign(rt.begin() + 1, rt.end());
    for (Size i = 0; i < N; ++i) fw.push_back(0.04 + 0.002 * i);
    std::vector<Time> ex(rt.begin(), rt.end() - 1);

    MultiStepRatchet ratchet(rt, acc, pt, 0.9, 1.1, 0.001, 0.0005, 0.041, true);
    price("ratchet", ratchet);
    price("ratchet receiver", MultiStepRatchet(rt, acc, pt, 0.9, 1.1, 0.001, 0.0005, 0.041, false));
    std::vector<Real> strikes(N, 0.12), mult(N, 2.0), spr(N, 0.001);
    MultiStepTarn tarn(rt, acc, acc, pt, pt, 0.05, strikes, mult, spr);
    price("tarn", tarn);
    MultiStepTarn tarnBig(rt, acc, acc, pt, pt, 0.5, strikes, mult, spr);
    price("tarn, large target", tarnBig);
    std::vector<Time> early(rt.begin(), rt.end() - 1);
    price("tarn, floating paid at fixing", MultiStepTarn(rt, acc, acc, pt, early, 0.05, strikes, mult, spr));
    price("one-step coinitial", OneStepCoinitialSwaps(rt, acc, acc, pt, 0.04));
    price("one-step coterminal", OneStepCoterminalSwaps(rt, acc, acc, pt, 0.04));

    MultiStepSwap payer(rt, acc, acc, pt, 0.045, true), receiver(rt, acc, acc, pt, 0.045, false);
    SwapRateTrigger trigger(rt, std::vector<Rate>(N, 0.047), ex);
    EvolutionDescription evo(rt, ex);
    Matrix amounts(1, N); for (Size i = 0; i < N; ++i) amounts[0][i] = 0.01 * (i + 1);
    MarketModelCashRebate rebate(evo, ex, amounts, 1);
    CallSpecifiedMultiProduct called(receiver, trigger);
    CallSpecifiedMultiProduct calledRebate(receiver, trigger, rebate);
    price("called swap", called);
    price("called swap with rebate", calledRebate);
    price("rebate alone", rebate);

    { MultiProductComposite c; c.add(calledRebate); c.add(receiver); c.finalize(); price("composite: called with rebate, receiver", c); }
    { MultiProductComposite c; c.add(tarn); c.add(receiver); c.finalize(); price("composite: tarn, receiver", c); }
    { // the second product is finished first, at a time the first does not evolve at
            std::vector<Time> one(1, 0.25); Matrix a(1, 1, 0.02);
      MarketModelCashRebate early(EvolutionDescription(rt, one), one, a, 1);
      MultiProductComposite c; c.add(receiver); c.add(early); c.finalize(); price("composite: receiver, cash at 0.25", c);
      price("receiver", receiver); }
    { SingleProductComposite c; c.add(receiver, 2.0); c.subtract(ratchet, 0.5); c.finalize(); price("single: 2 receiver - ratchet/2", c); }
    { SingleProductComposite c; c.add(OneStepForwards(rt, acc, pt, std::vector<Rate>(N, 0.04))); c.finalize();
      std::cout << "single of " << N << " forwards: at most " << c.maxNumberOfCashFlowsPerProductPerStep() << " flow a step\n"; }

    // Bermudan swaption
    std::vector<ext::shared_ptr<Payoff>> pay(N, ext::make_shared<PlainVanillaPayoff>(Option::Call, 0.045));
    BermudanSwaptionExerciseValue value(rt, pay);
    price("first exercise of the Bermudan", ExerciseAdapter(value));
    for (int b = 0; b < 2; ++b) {
        Clone<MarketModelBasisSystem> basis = b ? Clone<MarketModelBasisSystem>(SwapForwardBasisSystem(rt, ex)) : Clone<MarketModelBasisSystem>(SwapBasisSystem(rt, ex));
        NothingExerciseValue control(rt);
        MultiStepNothing nothing(evo, 1, N);
        auto num = moneyMarketMeasure(evo);
        LogNormalFwdRatePc ev(model(evo), sobol, num);
        std::vector<std::vector<NodeData>> data; std::vector<std::vector<Real>> coeff;
        Clone<MarketModelBasisSystem> b1 = basis;
        BermudanSwaptionExerciseValue v1(value);
        collectNodeData(ev, nothing, *b1, v1, control, 4095, data);
        Real bound = genericLongstaffSchwartzRegression(data, coeff);
        std::cout << (b ? "swap-forward" : "swap") << " basis: " << bound * 0.95 << "; functions";
        for (Size n : basis->numberOfFunctions()) std::cout << " " << n;
        std::cout << "; coefficients"; for (auto& c : coeff) std::cout << " " << c.size(); std::cout << std::endl;
        LongstaffSchwartzExerciseStrategy ls(basis, coeff, evo, num, value, control);
        price("Bermudan", CallSpecifiedMultiProduct(nothing, ls, ExerciseAdapter(value)));
    }
    attempt("swap-forward basis with two rate times", [] {
        std::vector<Time> two = {0.5, 1.0}, one = {0.5};
        SwapForwardBasisSystem s(two, one); LMMCurveState cs(two); cs.setOnForwardRates({0.04});
        std::vector<Real> r; s.reset(); s.nextStep(cs); s.values(cs, r); show("values", r); });

    // evolvers on forwards and caplets
    {
        std::vector<ext::shared_ptr<Payoff>> caps(N, ext::make_shared<PlainVanillaPayoff>(Option::Call, 0.045));
        for (Real vol : {0.2, 0.8}) for (int k = 0; k < 4; ++k) {
            MultiProductComposite c; c.add(MultiStepForwards(rt, acc, pt, fw)); c.add(MultiStepOptionlets(rt, acc, pt, caps)); c.finalize();
            auto m = model(c.evolution(), vol); auto num = terminalMeasure(c.evolution());
            ext::shared_ptr<MarketModelEvolver> ev;
            if (k == 0) ev = ext::make_shared<LogNormalFwdRatePc>(m, sobol, num);
            if (k == 1) ev = ext::make_shared<LogNormalFwdRateIpc>(m, sobol, num);
            if (k == 2) ev = ext::make_shared<LogNormalFwdRateBalland>(m, sobol, num);
            if (k == 3) ev = ext::make_shared<LogNormalFwdRateiBalland>(m, sobol, num);
            AccountingEngine a(ev, c, 0.8); SequenceStatisticsInc st(2 * N); a.multiplePathValues(st, vol < 0.5 ? 1023 : 262143);
            const char* names[] = {"Pc", "Ipc", "Balland", "iBalland"};
            show(std::string(names[k]) + (vol < 0.5 ? "" : ", volatility 80%"), st.mean());
        }
    }

    // pathwise
    attempt("pathwise swap with one strike", [&] { MarketModelPathwiseSwap s(rt, acc, std::vector<Rate>(1, 0.045)); });
    {
        MarketModelPathwiseSwap s(rt, std::vector<Real>(1, 0.5), std::vector<Rate>(N, 0.045), -1.0);
        MarketModelPathwiseCashRebate r(evo, ex, amounts, 1);
        std::vector<Clone<MarketModelPathwiseMultiProduct>> ps = {s, CallSpecifiedPathwiseMultiProduct(s, trigger),
            CallSpecifiedPathwiseMultiProduct(s, trigger, Clone<MarketModelPathwiseMultiProduct>(r))};
        const char* names[] = {"pathwise swap", "pathwise called swap", "pathwise called swap with rebate"};
        for (Size k = 0; k < 3; ++k) {
            auto m = model(evo);
            auto ev = ext::make_shared<LogNormalFwdRateEuler>(m, sobol, moneyMarketMeasure(evo));
            PathwiseAccountingEngine a(ev, ps[k], m, 0.95);
            SequenceStatisticsInc st(N + 1); a.multiplePathValues(st, 1023);
            show(names[k], st.mean());
        }
    }

    // differences between models
    {
        auto m1 = model(evo, 0.25), m2 = model(evo, 0.2);
        show("rateVolDifferences", rateVolDifferences(*m1, *m2));
        show("rateInstVolDifferences 5", rateInstVolDifferences(*m1, *m2, 5));
        show("rateInstVolDifferences 1", rateInstVolDifferences(*m1, *m2, 1));
        std::vector<Time> half; for (Size i = 1; i <= 2 * N; ++i) half.push_back(0.25 * i);
        EvolutionDescription fine(rt, half);
        show("rateVolDifferences, two steps a period", rateVolDifferences(*model(fine, 0.25), *model(fine, 0.2)));
        std::vector<Time> coarse = {1.5, 3.0};
        EvolutionDescription two(rt, coarse);
        attempt("rateInstVolDifferences, two steps, rate 5", [&] { show("two steps, rate 5", rateInstVolDifferences(*model(two, 0.25), *model(two, 0.2), 5)); });
    }

    // a strategy that also looks at the rates between two steps of the product
    {
        std::vector<Time> mid = {0.75, 1.5};
        SwapRateTrigger never(rt, std::vector<Rate>(2, 1.0), mid);
        price("never called, exercises between the fixings", CallSpecifiedMultiProduct(receiver, never));
    }
    // Balland's schemes: one step, then several without displacement
    for (int k = 0; k < 2; ++k) {
        OneStepForwards f(rt, acc, pt, fw);
        auto flat = ext::make_shared<FlatVol>(std::vector<Volatility>(N, 0.2), ext::make_shared<ExponentialForwardCorrelation>(rt, 0.5, 0.2, 1.0), f.evolution(), N, fw, std::vector<Spread>(N, 0.0));
        auto num = terminalMeasure(f.evolution());
        ext::shared_ptr<MarketModelEvolver> ev;
        if (k == 0) ev = ext::make_shared<LogNormalFwdRateBalland>(flat, sobol, num);
        else ev = ext::make_shared<LogNormalFwdRateiBalland>(flat, sobol, num);
        AccountingEngine a(ev, f, 0.8); SequenceStatisticsInc st(N); a.multiplePathValues(st, 1023);
        show(k ? "iBalland, one step" : "Balland, one step", st.mean());
    }
    for (int k = 0; k < 3; ++k) {
        std::vector<Time> T, P; std::vector<Rate> F; for (Size i = 0; i <= N; ++i) T.push_back(2.0 * (i + 1)); P.assign(T.begin() + 1, T.end());
        for (Size i = 0; i < N; ++i) F.push_back(0.06 + 0.002 * i);
        MultiStepForwards f(T, std::vector<Real>(N, 2.0), P, F);
        auto flat = ext::make_shared<FlatVol>(std::vector<Volatility>(N, 0.4), ext::make_shared<ExponentialForwardCorrelation>(T, 0.5, 0.2, 1.0), f.evolution(), N, F, std::vector<Spread>(N, 0.0));
        auto num = terminalMeasure(f.evolution());
        ext::shared_ptr<MarketModelEvolver> ev;
        if (k == 0) ev = ext::make_shared<LogNormalFwdRateBalland>(flat, sobol, num);
        if (k == 1) ev = ext::make_shared<LogNormalFwdRateiBalland>(flat, sobol, num);
        if (k == 2) ev = ext::make_shared<LogNormalFwdRatePc>(flat, sobol, num);
        AccountingEngine a(ev, f, 0.8); SequenceStatisticsInc st(N); a.multiplePathValues(st, 65535);
        show(k == 2 ? "forwards worth 0, Pc" : k ? "forwards worth 0, iBalland" : "forwards worth 0, Balland", st.mean());
        show("  standard errors", st.errorEstimate());
    }
}
