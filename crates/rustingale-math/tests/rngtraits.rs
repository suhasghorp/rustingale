//! Port of `test-suite/rngtraits.cpp` (QuantLib v1.44).

use rustingale_core::{Real, close, close_enough};
use rustingale_math::randomnumbers::{
    InverseCumulativePoisson, PoissonPseudoRandom, PseudoRandom, Ranlux3UniformRng,
    Ranlux4UniformRng,
};

#[test]
fn test_gaussian() {
    let mut rsg = PseudoRandom::make_sequence_generator(100, 1234).unwrap();
    let values = &rsg.next_sequence().value;
    let sum: Real = values.iter().sum();

    let stored = 4.09916;
    let tolerance = 1.0e-5;
    assert!(
        (sum - stored).abs() <= tolerance,
        "the sum of the samples does not match the stored value: calculated {sum}, expected {stored}"
    );
}

#[test]
fn test_default_poisson() {
    let mut rsg = PoissonPseudoRandom::make_sequence_generator(100, 1234).unwrap();
    let values = &rsg.next_sequence().value;
    let sum: Real = values.iter().sum();

    let stored = 108.0;
    assert!(
        close(sum, stored),
        "the sum of the samples does not match the stored value: calculated {sum}, expected {stored}"
    );
}

#[test]
fn test_custom_poisson() {
    let ic = InverseCumulativePoisson::new(4.0).unwrap();
    let mut rsg = PoissonPseudoRandom::make_sequence_generator_with_ic(100, 1234, ic).unwrap();
    let values = &rsg.next_sequence().value;
    let sum: Real = values.iter().sum();

    let stored = 409.0;
    assert!(
        close(sum, stored),
        "the sum of the samples does not match the stored value: calculated {sum}, expected {stored}"
    );
}

#[test]
#[allow(
    clippy::items_after_statements,
    reason = "QuantLib test structure preserved"
)]
fn test_ran_lux() {
    let mut ranlux3 = Ranlux3UniformRng::new(2_938_723);
    let mut ranlux4 = Ranlux4UniformRng::new(4_390_109);

    const RANLUX3_EXPECTED: [Real; 10] = [
        0.307448851544538826,
        0.666313657894363587,
        0.698528013702823358,
        0.0217381272445322793,
        0.862964516238161394,
        0.909193419106014034,
        0.674484308686746914,
        0.849607570377191479,
        0.054626078713596371,
        0.416474163715683687,
    ];

    const RANLUX4_EXPECTED: [Real; 10] = [
        0.222209169374078641,
        0.420181950405986271,
        0.0302156663005135329,
        0.0836259809475237148,
        0.480549766594993599,
        0.723472021829124401,
        0.905819507194266293,
        0.54072519936540786,
        0.445908421479817463,
        0.651084788437518824,
    ];

    for _ in 0..10_010 {
        ranlux3.next();
        ranlux4.next();
    }

    for (i, (&exp3, &exp4)) in RANLUX3_EXPECTED
        .iter()
        .zip(RANLUX4_EXPECTED.iter())
        .enumerate()
    {
        let c3 = ranlux3.next().value;
        assert!(
            close_enough(c3, exp3),
            "failed to reproduce ranlux3 number at {i}: {c3} != {exp3}"
        );
        let c4 = ranlux4.next().value;
        assert!(
            close_enough(c4, exp4),
            "failed to reproduce ranlux4 number at {i}: {c4} != {exp4}"
        );
    }
}
