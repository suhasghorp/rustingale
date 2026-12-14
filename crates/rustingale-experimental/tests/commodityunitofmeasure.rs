//! Port of QuantLib `test-suite/commodityunitofmeasure.cpp`.

use std::cmp::Ordering;

use rustingale_core::{Real, Rounding, close_enough};
use rustingale_experimental::commodities::{
    CommodityType, ConversionFactorType, Quantity, UnitConversion, UnitOfMeasure,
    UnitOfMeasureConversion, UnitOfMeasureConversionManager, UnitType,
};

const DIRECT: ConversionFactorType = ConversionFactorType::Direct;
const DERIVED: ConversionFactorType = ConversionFactorType::Derived;

fn quantity(unit: UnitOfMeasure, amount: Real) -> Quantity {
    Quantity::new(CommodityType::null(), unit, amount)
}

fn conversion(
    source: UnitOfMeasure,
    target: UnitOfMeasure,
    factor: Real,
) -> UnitOfMeasureConversion {
    UnitOfMeasureConversion::new(CommodityType::null(), source, target, factor).unwrap()
}

fn assert_close(a: Real, b: Real) {
    assert!((a / b - 1.0).abs() < 1.0e-13, "{a} vs {b}");
}

#[test]
fn test_commodity_type() {
    let commodity_type = CommodityType::new("Heating Oil", "HO");
    assert_eq!(commodity_type.name(), "Heating Oil");
    assert_eq!(commodity_type.code(), "HO");
}

/// C++ checks the last two conversions against factors that are the wrong
/// way round, as are the ones its manager holds (a gallon is 42000 thousands
/// of barrels, a litre is 3.78541 gallons). They are corrected in both
/// places here.
#[test]
fn test_direct() {
    let manager = UnitOfMeasureConversionManager::new();
    let none = UnitConversion::None;
    let barrel = UnitOfMeasure::barrel;
    let litre = UnitOfMeasure::litre;
    let gallon = UnitOfMeasure::gallon;
    let mb = UnitOfMeasure::thousand_barrels;
    let kl = UnitOfMeasure::kilolitre;
    // source, target, factor; units looked up; unit converted
    let cases = [
        ((mb(), barrel(), 1000.0), (barrel(), mb()), mb()),
        ((barrel(), gallon(), 42.0), (barrel(), gallon()), gallon()),
        ((barrel(), litre(), 158.987), (barrel(), litre()), litre()),
        ((kl(), barrel(), 6.28981), (barrel(), kl()), kl()),
        ((mb(), gallon(), 42_000.0), (gallon(), mb()), mb()),
        ((gallon(), litre(), 3.78541), (gallon(), litre()), litre()),
    ];
    for ((source, target, factor), (from, to), unit) in cases {
        let amount = quantity(unit, 1000.0);
        let actual = conversion(source, target, factor).convert(&amount).unwrap();
        let calculated = manager
            .lookup(&CommodityType::null(), &from, &to, DIRECT)
            .unwrap()
            .convert(&amount)
            .unwrap();
        assert!(
            calculated.close_with(&actual, 42, &none, &manager).unwrap(),
            "wrong conversion of {amount}: {calculated}, expected {actual}"
        );
    }
}

// Not in QuantLib's suite.

#[test]
fn known_factors_agree_with_each_other() {
    let manager = UnitOfMeasureConversionManager::new();
    let to = |unit: UnitOfMeasure, factor_type| {
        let target = UnitOfMeasure::litre();
        let q = quantity(unit, 1.0);
        manager
            .lookup(
                q.commodity_type(),
                q.unit_of_measure(),
                &target,
                factor_type,
            )
            .unwrap()
            .convert(&q)
            .unwrap()
            .amount()
    };
    // one gallon in litres, directly and through barrels
    assert_close(to(UnitOfMeasure::gallon(), DIRECT), 3.78541);
    assert!((to(UnitOfMeasure::gallon(), DERIVED) - 3.78541).abs() < 1.0e-5);
    assert!((to(UnitOfMeasure::kilolitre(), DERIVED) - 1000.0).abs() < 2.0e-3);
    assert!((to(UnitOfMeasure::tokyo_kilolitre(), DERIVED) - 1000.0).abs() < 2.0e-3);
    let gallons = quantity(UnitOfMeasure::thousand_barrels(), 2.0)
        .converted_to(&UnitOfMeasure::gallon(), &manager)
        .unwrap();
    assert_close(gallons.amount(), 84_000.0);
}

/// Expected values computed with QuantLib 1.44.
#[test]
fn derived_conversions_match_quantlib() {
    let manager = UnitOfMeasureConversionManager::new();
    let cases = [
        (
            UnitOfMeasure::kilolitre(),
            UnitOfMeasure::thousand_barrels(),
            [0.00628981, 6.28981, 158987.314402184],
        ),
        (
            UnitOfMeasure::litre(),
            UnitOfMeasure::kilolitre(),
            [0.00100000197753391, 1.00000197753391, 999998.02247],
        ),
        (
            UnitOfMeasure::gallon(),
            UnitOfMeasure::litre(),
            [3.78540476190476, 3785.40476190476, 264.172542409128],
        ),
    ];
    for (source, target, [factor, forward, backward]) in cases {
        let c = manager
            .lookup(&CommodityType::null(), &source, &target, DERIVED)
            .unwrap();
        assert_eq!(c.factor_type(), DERIVED);
        assert_eq!((c.source(), c.target()), (&source, &target));
        assert_close(c.conversion_factor(), factor);
        let converted = c.convert(&quantity(source.clone(), 1000.0)).unwrap();
        assert_eq!(converted.unit_of_measure(), &target);
        assert_close(converted.amount(), forward);
        let converted = c.convert(&quantity(target, 1000.0)).unwrap();
        assert_eq!(converted.unit_of_measure(), &source);
        assert_close(converted.amount(), backward);
    }
}

#[test]
fn chains_share_any_unit() {
    let unit = |code: &str| UnitOfMeasure::new(code, code, UnitType::Quantity);
    let (a, b, c) = (unit("A"), unit("B"), unit("C"));
    // an A is 2 B, and a B is 5 C, so that an A is 10 C
    let ab = [
        conversion(a.clone(), b.clone(), 2.0),
        conversion(b.clone(), a.clone(), 0.5),
    ];
    let bc = [
        conversion(b.clone(), c.clone(), 5.0),
        conversion(c.clone(), b.clone(), 0.2),
    ];
    for first in &ab {
        for second in &bc {
            let chained = UnitOfMeasureConversion::chain(first, second).unwrap();
            assert_eq!((chained.source(), chained.target()), (&a, &c));
            assert_close(chained.conversion_factor(), 10.0);
            let there = chained.convert(&quantity(a.clone(), 3.0)).unwrap();
            assert_eq!(there.unit_of_measure(), &c);
            assert_close(there.amount(), 30.0);
            let back = chained.convert(&there).unwrap();
            assert_eq!(back.unit_of_measure(), &a);
            assert_close(back.amount(), 3.0);
        }
    }
    assert!(UnitOfMeasureConversion::chain(&ab[0], &conversion(c, unit("D"), 1.0)).is_err());
    let other = UnitOfMeasureConversion::new(CommodityType::new("Gas", "NG"), b, a, 1.0).unwrap();
    assert!(UnitOfMeasureConversion::chain(&ab[0], &other).is_err());
}

#[test]
fn lookup_searches_through_other_units() {
    let unit = |code: &str| UnitOfMeasure::new(code, code, UnitType::Mass);
    let (a, b, c, d) = (unit("A"), unit("B"), unit("C"), unit("D"));
    let null = CommodityType::null();
    let mut manager = UnitOfMeasureConversionManager::empty();
    manager.add(conversion(a.clone(), b.clone(), 2.0));
    manager.add(conversion(c.clone(), b.clone(), 4.0));
    manager.add(conversion(a.clone(), c.clone(), 0.5));
    // a cycle and no way out: C++ never returns
    assert!(manager.lookup(&null, &a, &d, DERIVED).is_err());
    manager.add(conversion(c, d.clone(), 3.0));
    let found = manager.lookup(&null, &a, &d, DERIVED).unwrap();
    assert_close(
        found.convert(&quantity(a.clone(), 1.0)).unwrap().amount(),
        1.5,
    );
    assert!(manager.lookup(&null, &a, &d, DIRECT).is_err());
    // factors are kept by commodity
    assert!(
        manager
            .lookup(&CommodityType::new("Gas", "NG"), &a, &b, DERIVED)
            .is_err()
    );
    // a new factor replaces the old one, whichever way it is given
    manager.add(conversion(b.clone(), a.clone(), 0.25));
    let replaced = manager.lookup(&null, &a, &b, DIRECT).unwrap();
    let doubled = replaced.convert(&quantity(a.clone(), 1.0)).unwrap();
    assert_close(doubled.amount(), 4.0);
    // a unit is itself
    let same = manager.lookup(&null, &d, &d, DERIVED).unwrap();
    assert_close(same.conversion_factor(), 1.0);
    manager.clear();
    assert_eq!(manager, UnitOfMeasureConversionManager::new());
}

#[test]
fn quantities_combine_as_asked() {
    let manager = UnitOfMeasureConversionManager::new();
    let barrels = quantity(UnitOfMeasure::barrel(), 10.0);
    let gallons = quantity(UnitOfMeasure::gallon(), 84.0);
    let none = UnitConversion::None;
    let automated = UnitConversion::Automated;
    let base = UnitConversion::Base(UnitOfMeasure::gallon());

    assert!(barrels.add_with(&gallons, &none, &manager).is_err());
    let sum = barrels.add_with(&gallons, &automated, &manager).unwrap();
    assert_eq!(sum.unit_of_measure().code(), "BBL");
    assert_close(sum.amount(), 12.0);
    let sum = barrels.add_with(&gallons, &base, &manager).unwrap();
    assert_eq!(sum.unit_of_measure().code(), "GAL");
    assert_close(sum.amount(), 504.0);
    let difference = barrels.sub_with(&gallons, &automated, &manager).unwrap();
    assert_close(difference.amount(), 8.0);
    assert_close(barrels.div_with(&gallons, &base, &manager).unwrap(), 5.0);
    for settings in [&automated, &base] {
        let order = barrels.partial_cmp_with(&gallons, settings, &manager);
        assert_eq!(order.unwrap(), Some(Ordering::Greater));
        let same = quantity(UnitOfMeasure::gallon(), 420.0);
        assert!(barrels.close_with(&same, 42, settings, &manager).unwrap());
        assert!(
            barrels
                .close_enough_with(&same, 42, settings, &manager)
                .unwrap()
        );
        assert!(
            !barrels
                .close_with(&gallons, 42, settings, &manager)
                .unwrap()
        );
    }
    // within a unit no conversion is needed
    let doubled = barrels.add_with(&barrels, &none, &manager).unwrap();
    assert!(close_enough(doubled.amount(), 20.0));
    let scaled = -(2.0 * barrels / 4.0) * 3.0;
    assert_eq!(scaled.to_string(), "<NULL> -15 BBL");
}

#[test]
fn conversions_round_as_the_unit_does() {
    let unit =
        UnitOfMeasure::new("Lots", "LOT", UnitType::Quantity).with_rounding(Rounding::closest(0));
    let oil = CommodityType::new("Heating Oil", "HO");
    let mut manager = UnitOfMeasureConversionManager::empty();
    manager.add(
        UnitOfMeasureConversion::new(oil.clone(), unit.clone(), UnitOfMeasure::barrel(), 1000.0)
            .unwrap(),
    );
    let barrels = Quantity::new(oil, UnitOfMeasure::barrel(), 2600.0);
    let lots = barrels.converted_to(&unit, &manager).unwrap();
    assert_eq!(lots.to_string(), "HO 3 LOT");
}

#[test]
fn bad_inputs_are_rejected() {
    for factor in [0.0, -1.0, Real::NAN, Real::INFINITY] {
        let c = UnitOfMeasureConversion::new(
            CommodityType::null(),
            UnitOfMeasure::barrel(),
            UnitOfMeasure::gallon(),
            factor,
        );
        assert!(c.is_err(), "{factor}");
    }
    let tonnes = quantity(UnitOfMeasure::metric_tonne(), 1.0);
    let manager = UnitOfMeasureConversionManager::new();
    let direct = conversion(UnitOfMeasure::barrel(), UnitOfMeasure::gallon(), 42.0);
    assert!(direct.convert(&tonnes).is_err());
    let derived = manager
        .lookup(
            &CommodityType::null(),
            &UnitOfMeasure::kilolitre(),
            &UnitOfMeasure::litre(),
            DERIVED,
        )
        .unwrap();
    assert!(derived.convert(&tonnes).is_err());
    assert!(
        tonnes
            .converted_to(&UnitOfMeasure::barrel(), &manager)
            .is_err()
    );
}
