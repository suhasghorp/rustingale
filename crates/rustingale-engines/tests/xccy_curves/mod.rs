//! The discount curves of the constant-notional cross-currency C++ tests
//! (identical in `constnotionalcrosscurrencyswap.cpp`,
//! `constnotionalcrosscurrencybasisswap.cpp` and
//! `constnotionalcrosscurrencyfixedvsfloatingswap.cpp`), as of 11 September
//! 2018, Actual/365 (Fixed), log-linear in the discount factors.

#![allow(dead_code, reason = "each test file uses some of the curves")]

use std::sync::Arc;

use rustingale_termstructures::yields::{DiscountCurve, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month};

fn curve(points: &[(i32, Month, i32, f64)]) -> Arc<dyn YieldTermStructure> {
    let (dates, dfs) = points
        .iter()
        .map(|&(d, m, y, df)| (Date::new(d, m, y).unwrap(), df))
        .unzip();
    Arc::new(DiscountCurve::new(dates, dfs, DayCounter::new(Actual365Fixed::new())).unwrap())
}

/// The USD discount curve.
pub fn usd_discount() -> Arc<dyn YieldTermStructure> {
    curve(&[
        (11, Month::September, 2018, 1.0),
        (14, Month::September, 2018, 0.99994666951096),
        (20, Month::September, 2018, 0.999627719221066),
        (27, Month::September, 2018, 0.999254084816959),
        (4, Month::October, 2018, 0.998837020905631),
        (15, Month::October, 2018, 0.998176132423265),
        (13, Month::November, 2018, 0.99644587210048),
        (13, Month::December, 2018, 0.994644668243218),
        (14, Month::January, 2019, 0.992596634984033),
        (13, Month::February, 2019, 0.990636503861861),
        (13, Month::March, 2019, 0.988809127958345),
        (13, Month::June, 2019, 0.982417991680868),
        (13, Month::September, 2019, 0.975723193871552),
        (13, Month::March, 2020, 0.96219213956104),
        (14, Month::September, 2020, 0.948588232418325),
        (13, Month::September, 2021, 0.92279636773464),
        (13, Month::September, 2022, 0.898345201557914),
        (13, Month::September, 2023, 0.874715322269088),
        (15, Month::September, 2025, 0.828658611114833),
        (13, Month::September, 2028, 0.763030152740947),
        (13, Month::September, 2030, 0.722238847877756),
        (13, Month::September, 2033, 0.664460629674362),
        (13, Month::September, 2038, 0.580288693473926),
        (14, Month::September, 2043, 0.510857007600479),
        (14, Month::September, 2048, 0.44941525649436),
        (13, Month::September, 2058, 0.352389176933952),
        (13, Month::September, 2068, 0.28183300653329),
    ])
}

/// The USD 3M projection curve.
pub fn usd_projection() -> Arc<dyn YieldTermStructure> {
    curve(&[
        (11, Month::September, 2018, 1.0),
        (13, Month::December, 2018, 0.994134145990132),
        (19, Month::December, 2018, 0.993695776146116),
        (20, Month::March, 2019, 0.987047992958673),
        (19, Month::June, 2019, 0.980016364694049),
        (18, Month::September, 2019, 0.972708376777628),
        (18, Month::December, 2019, 0.965277162951128),
        (18, Month::March, 2020, 0.957799302363697),
        (14, Month::September, 2020, 0.943264331984248),
        (13, Month::September, 2021, 0.914816470778467),
        (13, Month::September, 2022, 0.88764714641623),
        (13, Month::September, 2023, 0.861475671008934),
        (13, Month::September, 2024, 0.835944798717806),
        (15, Month::September, 2025, 0.810833947617338),
        (14, Month::September, 2026, 0.78631849267276),
        (13, Month::September, 2027, 0.762267648509673),
        (13, Month::September, 2028, 0.738613627359076),
        (13, Month::September, 2029, 0.715502378943932),
        (13, Month::September, 2030, 0.693380472578176),
        (13, Month::September, 2033, 0.631097994110912),
        (13, Month::September, 2038, 0.540797634630251),
        (14, Month::September, 2043, 0.465599237331079),
        (14, Month::September, 2048, 0.402119473746341),
        (13, Month::September, 2058, 0.303129773289934),
        (13, Month::September, 2068, 0.23210070222569),
    ])
}

/// The GBP discount curve.
pub fn gbp_discount() -> Arc<dyn YieldTermStructure> {
    curve(&[
        (11, Month::September, 2018, 1.0),
        (14, Month::September, 2018, 0.99994666951096),
        (20, Month::September, 2018, 0.999627719221066),
        (27, Month::September, 2018, 0.999254084816959),
        (4, Month::October, 2018, 0.998837020905631),
        (15, Month::October, 2018, 0.998176132423265),
        (13, Month::November, 2018, 0.99644587210048),
        (13, Month::December, 2018, 0.994644668243218),
        (14, Month::January, 2019, 0.992596634984033),
        (13, Month::February, 2019, 0.990636503861861),
        (13, Month::March, 2019, 0.988809127958345),
        (13, Month::June, 2019, 0.982417991680868),
        (13, Month::September, 2019, 0.975723193871552),
        (13, Month::March, 2020, 0.96219213956104),
        (14, Month::September, 2020, 0.948588232418325),
        (13, Month::September, 2021, 0.92279636773464),
        (13, Month::September, 2022, 0.898345201557914),
        (13, Month::September, 2023, 0.874715322269088),
        (15, Month::September, 2025, 0.828658611114833),
        (13, Month::September, 2028, 0.763030152740947),
        (13, Month::September, 2030, 0.722238847877756),
        (13, Month::September, 2033, 0.664460629674362),
        (13, Month::September, 2038, 0.580288693473926),
        (14, Month::September, 2043, 0.510857007600479),
        (14, Month::September, 2048, 0.44941525649436),
        (13, Month::September, 2058, 0.352389176933952),
        (13, Month::September, 2068, 0.28183300653329),
    ])
}

/// The GBP 3M projection curve.
pub fn gbp_projection() -> Arc<dyn YieldTermStructure> {
    curve(&[
        (11, Month::September, 2018, 1.0),
        (13, Month::December, 2018, 0.994134145990132),
        (19, Month::December, 2018, 0.993695776146116),
        (20, Month::March, 2019, 0.987047992958673),
        (19, Month::June, 2019, 0.980016364694049),
        (18, Month::September, 2019, 0.972708376777628),
        (18, Month::December, 2019, 0.965277162951128),
        (18, Month::March, 2020, 0.957799302363697),
        (14, Month::September, 2020, 0.943264331984248),
        (13, Month::September, 2021, 0.914816470778467),
        (13, Month::September, 2022, 0.88764714641623),
        (13, Month::September, 2023, 0.861475671008934),
        (13, Month::September, 2024, 0.835944798717806),
        (15, Month::September, 2025, 0.810833947617338),
        (14, Month::September, 2026, 0.78631849267276),
        (13, Month::September, 2027, 0.762267648509673),
        (13, Month::September, 2028, 0.738613627359076),
        (13, Month::September, 2029, 0.715502378943932),
        (13, Month::September, 2030, 0.693380472578176),
        (13, Month::September, 2033, 0.631097994110912),
        (13, Month::September, 2038, 0.540797634630251),
        (14, Month::September, 2043, 0.465599237331079),
        (14, Month::September, 2048, 0.402119473746341),
        (13, Month::September, 2058, 0.303129773289934),
        (13, Month::September, 2068, 0.23210070222569),
    ])
}

/// The CHF discount curve.
pub fn chf_discount() -> Arc<dyn YieldTermStructure> {
    curve(&[
        (11, Month::September, 2018, 1.0),
        (14, Month::September, 2018, 0.99998),
        (20, Month::September, 2018, 0.99975),
        (27, Month::September, 2018, 0.99945),
        (4, Month::October, 2018, 0.99910),
        (15, Month::October, 2018, 0.99855),
        (13, Month::November, 2018, 0.99700),
        (13, Month::December, 2018, 0.99540),
        (14, Month::January, 2019, 0.99360),
        (13, Month::February, 2019, 0.99190),
        (13, Month::March, 2019, 0.99030),
        (13, Month::June, 2019, 0.98430),
        (13, Month::September, 2019, 0.97800),
        (13, Month::March, 2020, 0.96500),
        (14, Month::September, 2020, 0.95200),
        (13, Month::September, 2021, 0.92700),
        (13, Month::September, 2022, 0.90300),
        (13, Month::September, 2023, 0.88000),
        (15, Month::September, 2025, 0.83600),
        (13, Month::September, 2028, 0.77300),
        (13, Month::September, 2030, 0.73400),
        (13, Month::September, 2033, 0.67800),
        (13, Month::September, 2038, 0.59600),
        (14, Month::September, 2043, 0.52800),
        (14, Month::September, 2048, 0.46800),
        (13, Month::September, 2058, 0.36700),
        (13, Month::September, 2068, 0.29700),
    ])
}

/// The TRY discount curve.
pub fn try_discount() -> Arc<dyn YieldTermStructure> {
    curve(&[
        (11, Month::September, 2018, 1.0),
        (15, Month::October, 2018, 0.979316826759248),
        (13, Month::November, 2018, 0.959997676372812),
        (13, Month::December, 2018, 0.939987819768341),
        (14, Month::January, 2019, 0.917879348095857),
        (13, Month::February, 2019, 0.897309447005875),
        (13, Month::March, 2019, 0.878377243062539),
        (13, Month::September, 2019, 0.76374502801031),
        (14, Month::September, 2020, 0.595566112318217),
        (13, Month::September, 2021, 0.483132147134316),
        (13, Month::September, 2022, 0.402466076327945),
        (13, Month::September, 2023, 0.345531820837392),
        (13, Month::September, 2024, 0.298070398810781),
        (13, Month::September, 2025, 0.264039803303106),
        (13, Month::September, 2026, 0.237813130821584),
        (13, Month::September, 2027, 0.216456097559999),
        (13, Month::September, 2028, 0.200289181912326),
        (13, Month::September, 2033, 0.122659501286113),
    ])
}
