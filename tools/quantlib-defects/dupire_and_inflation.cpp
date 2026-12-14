// Values for FdmDupire1dOp, Glued1dMesher, the generic inflation indexes and
// YoYOptionletHelper (ql/experimental/{finitedifferences,inflation}).
#include <ql/quantlib.hpp>
#include <ql/experimental/finitedifferences/fdmdupire1dop.hpp>
#include <ql/experimental/finitedifferences/glued1dmesher.hpp>
#include <ql/experimental/inflation/genericindexes.hpp>
#include <ql/experimental/inflation/yoyoptionlethelpers.hpp>
#include <ql/experimental/inflation/piecewiseyoyoptionletvolatility.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
template <class F> void tryit(const char* n, F f) {
    try { f(); } catch (std::exception& e) { std::cout << n << " throws: " << e.what() << "\n"; }
}
int main() {
    std::cout << std::setprecision(15);
    // mesher
    Uniform1dMesher left(0.0, 0.03, 31), right(0.03, 0.10, 36), far(0.04, 0.10, 4);
    Glued1dMesher g(left, right), h(left, far);
    std::cout << "glued " << g.size() << " " << g.dplus(30) << " " << g.dminus(31) << " " << g.location(31)
              << " ; gap " << h.size() << " " << h.dplus(30) << " " << h.location(31) << "\n";
    tryit("overlap", [&] { Glued1dMesher(right, left); });
    // Dupire: call prices by strike, forward 0.03, normal vol 0.005*(1+10k)
    auto m1 = ext::make_shared<Glued1dMesher>(left, right);
    auto mesher = ext::make_shared<FdmMesherComposite>(ext::shared_ptr<Fdm1dMesher>(m1));
    Array k = mesher->locations(0), vol(k.size()), u(k.size());
    for (Size i = 0; i < k.size(); ++i) { vol[i] = 0.005 * (1 + 10 * k[i]); u[i] = std::max(0.03 - k[i], 0.0); }
    auto op = ext::make_shared<FdmDupire1dOp>(mesher, vol);
    Array a = op->apply(u), mx = op->apply_mixed(u), s = op->solve_splitting(0, u, -0.1);
    std::cout << "apply " << a[29] << " " << a[30] << " " << a[31] << " mixed " << mx[10] << " solve " << s[30] << " " << s[31] << "\n";
    for (auto& d : {std::make_pair("Douglas", FdmSchemeDesc::Douglas()), std::make_pair("ImplicitEuler", FdmSchemeDesc::ImplicitEuler()),
                    std::make_pair("CraigSneyd", FdmSchemeDesc::CraigSneyd()), std::make_pair("Hundsdorfer", FdmSchemeDesc::Hundsdorfer())}) {
        FdmBackwardSolver solver(op, FdmBoundaryConditionSet(), ext::shared_ptr<FdmStepConditionComposite>(), d.second);
        Array r(u);
        solver.rollback(r, 2.0, 0.0, 100, 0);
        std::cout << d.first << " " << r[20] << " " << r[30] << " " << r[40] << "\n";
    }
    // inflation
    Date today(15, May, 2023);
    Settings::instance().evaluationDate() = today;
    Calendar cal = TARGET();
    DayCounter dc = Actual365Fixed();
    Handle<YieldTermStructure> nominal(ext::make_shared<FlatForward>(today, 0.04, dc));
    Period lag(3, Months);
    Date base(1, February, 2023);
    std::vector<Date> dates{base, Date(1, February, 2028), Date(1, February, 2040)};
    std::vector<Rate> rates{0.02, 0.025, 0.03};
    Handle<YoYInflationTermStructure> yoy(ext::make_shared<InterpolatedYoYInflationCurve<Linear>>(today, dates, rates, Monthly, dc));
    GenericCPI cpi(Monthly, false, lag, EURCurrency());
    auto index = ext::make_shared<YYGenericCPI>(Monthly, false, lag, EURCurrency(), yoy);
    std::cout << cpi.name() << " | " << index->name() << " | " << index->region().code() << " ratio " << index->ratio() << "\n";
    std::vector<Volatility> vols{0.008, 0.009, 0.0095};
    std::vector<Natural> ns{2, 5, 10};
    for (auto type : {YoYInflationCapFloor::Cap, YoYInflationCapFloor::Floor})
        for (int f = 0; f < 3; ++f) {
            double v = f == 2 ? 0.01 : f == 1 ? 0.01 : 0.4;
            Handle<YoYOptionletVolatilitySurface> surf(ext::make_shared<ConstantYoYOptionletVolatility>(v, 0, cal, ModifiedFollowing, dc, lag, Monthly, false, -1.0, 3.0));
            ext::shared_ptr<YoYInflationCapFloorEngine> e;
            if (f == 0) e = ext::make_shared<YoYInflationBlackCapFloorEngine>(index, surf, nominal);
            if (f == 1) e = ext::make_shared<YoYInflationUnitDisplacedBlackCapFloorEngine>(index, surf, nominal);
            if (f == 2) e = ext::make_shared<YoYInflationBachelierCapFloorEngine>(index, surf, nominal);
            for (Size n : {2, 5}) {
                YoYOptionletHelper hp(Handle<Quote>(ext::make_shared<SimpleQuote>(1.0)), 10000.0, type, lag, dc, cal, 0, index, CPI::Flat, 0.025, n, e);
                hp.setTermStructure(const_cast<YoYOptionletVolatilitySurface*>(surf.currentLink().get()));
                std::cout << (type == YoYInflationCapFloor::Cap ? "cap " : "floor ") << f << " n=" << n << " " << hp.impliedQuote()
                          << " " << hp.earliestDate() << " " << hp.latestDate() << " pillar " << hp.pillarDate() << "\n";
            }
        }
    // bootstrap on prices
    tryit("bootstrap", [&] {
        ext::shared_ptr<YoYInflationCapFloorEngine> e = ext::make_shared<YoYInflationBachelierCapFloorEngine>(index, Handle<YoYOptionletVolatilitySurface>(), nominal);
        std::vector<ext::shared_ptr<BootstrapHelper<YoYOptionletVolatilitySurface>>> hs;
        Real prices[] = {110.0, 330.0, 800.0};
        for (int i = 0; i < 3; ++i)
            hs.push_back(ext::make_shared<YoYOptionletHelper>(Handle<Quote>(ext::make_shared<SimpleQuote>(prices[i])), 10000.0,
                         YoYInflationCapFloor::Cap, lag, dc, cal, 0, index, CPI::Flat, 0.025, ns[i], e));
        PiecewiseYoYOptionletVolatilityCurve<Linear> c(0, cal, ModifiedFollowing, dc, lag, Monthly, false, 0.0249, 0.0251, 0.008, hs);
        c.enableExtrapolation();
        std::cout << "vol(2y) " << c.volatility(Period(2, Years), 0.025, Period(0, Days)) << "\n";
        c.baseLevel();
        for (auto& x : hs) std::cout << "reprice " << x->impliedQuote() << "\n";
        for (Date d : {Date(1, March, 2023), Date(15, May, 2024), Date(15, February, 2025), Date(15, February, 2028), Date(15, February, 2033)})
            std::cout << d << " " << c.volatility(d, 0.025, Period(0, Days)) << "\n";
    });
}
