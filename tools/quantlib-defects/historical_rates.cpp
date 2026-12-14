// Statistics of historical rates, and of the forwards bootstrapped from them.
#include <ql/models/marketmodels/historicalratesanalysis.hpp>
#include <ql/models/marketmodels/historicalforwardratesanalysis.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace QuantLib;
void report(const SequenceStatistics& s, const std::vector<Date>& skipped, const std::vector<Date>& failed) {
    std::cout << "samples " << s.samples() << ", skipped " << skipped.size() << ", failed " << failed.size() << "\nmean";
    for (Real x : s.mean()) std::cout << " " << x << ",";
    std::cout << "\ndeviation"; for (Real x : s.standardDeviation()) std::cout << " " << x << ",";
    Matrix c = s.correlation(); std::cout << "\ncorrelation"; for (Size i = 0; i < c.rows(); ++i) for (Size j = 0; j < i; ++j) std::cout << " " << c[i][j] << ",";
    std::cout << std::endl;
}
int main() {
    std::cout << std::setprecision(15);
    Date start(1, January, 2024), end(30, June, 2024);
    Settings::instance().evaluationDate() = Date(31, December, 2024);
    auto e3 = ext::make_shared<Euribor>(3 * Months), e6 = ext::make_shared<Euribor>(6 * Months);
    auto s2 = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years), s5 = ext::make_shared<EuriborSwapIsdaFixA>(5 * Years);
    std::vector<ext::shared_ptr<InterestRateIndex>> all = {e3, e6, s2, s5};
    Calendar cal = e3->fixingCalendar();
    int n = 0;
    for (Date d = start; d <= end; ++d) {
        if (!cal.isBusinessDay(d)) continue;
        ++n;
        for (Size i = 0; i < all.size(); ++i) {
            if (n == 26 && i == 2) continue;   // a missing fixing
            all[i]->addFixing(d, 0.03 + 0.002 * i + 0.003 * std::sin(0.1 * n + i) + 0.0001 * ((n * 7 + i * 3) % 11));
        }
    }
    HistoricalRatesAnalysis h(ext::make_shared<SequenceStatistics>(), start, end, 1 * Weeks, all);
    report(*h.stats(), h.skippedDates(), {});
    for (auto& d : h.skippedDates()) std::cout << "skipped " << d << std::endl;
    auto st = ext::make_shared<SequenceStatistics>();
    HistoricalForwardRatesAnalysisImpl<Discount, LogLinear> f(st, start, end, 1 * Weeks, e6, 1 * Months, 4 * Years,
        {e3, e6}, {s2, s5}, Actual365Fixed(), 1e-12);
    report(*st, f.skippedDates(), f.failedDates());
    std::cout << f.fixingPeriods().size() << " periods, the last " << f.fixingPeriods().back() << std::endl;
    auto st2 = ext::make_shared<SequenceStatistics>();
    HistoricalForwardRatesAnalysisImpl<Discount, LogLinear> g(st2, start, end, 1 * Weeks, e6, 1 * Months, 6 * Years,
        {e3, e6}, {s2, s5}, Actual365Fixed(), 1e-12);
    std::cout << "horizon beyond the curve: samples " << st2->samples() << ", skipped " << g.skippedDates().size() << ", failed " << g.failedDates().size() << std::endl;
}
