//! 100% port of `reference/QuantLib/test-suite/fastfouriertransform.cpp`.

use num_complex::Complex64;
use rustingale_core::Real;
use rustingale_math::Array;
use rustingale_math::fft::FastFourierTransform;

#[test]
fn test_simple() {
    let a = [
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 1.0),
        Complex64::new(3.0, 3.0),
        Complex64::new(4.0, 4.0),
        Complex64::new(4.0, 4.0),
        Complex64::new(3.0, 3.0),
        Complex64::new(1.0, 1.0),
        Complex64::new(0.0, 0.0),
    ];
    let mut b = [Complex64::new(0.0, 0.0); 8];
    let fft = FastFourierTransform::new(3).unwrap();
    fft.transform(&a, &mut b).unwrap();

    let expected = [
        Complex64::new(16.0, 16.0),
        Complex64::new(-4.8284, -11.6569),
        Complex64::new(0.0, 0.0),
        Complex64::new(-0.3431, 0.8284),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.8284, -0.3431),
        Complex64::new(0.0, 0.0),
        Complex64::new(-11.6569, -4.8284),
    ];

    for i in 0..8 {
        assert!(
            (b[i].re - expected[i].re).abs() <= 1.0e-2
                && (b[i].im - expected[i].im).abs() <= 1.0e-2,
            "Convolution({i}): calculated={}, expected={}",
            b[i],
            expected[i]
        );
    }
}

#[test]
fn test_inverse() {
    let x = Array::from_slice(&[1.0, 2.0, 3.0]);

    let order = FastFourierTransform::min_order(x.len()) + 1;
    let fft = FastFourierTransform::new(order).unwrap();
    let n_frq = fft.output_size();
    let mut ft = vec![Complex64::new(0.0, 0.0); n_frq];
    let mut tmp = vec![0.0_f64; n_frq];

    fft.inverse_transform(x.as_slice(), &mut ft).unwrap();
    for i in 0..n_frq {
        tmp[i] = ft[i].norm_sqr();
        ft[i] = Complex64::new(0.0, 0.0);
    }
    fft.inverse_transform(&tmp, &mut ft).unwrap();

    // 0
    let calculated = ft[0].re / (n_frq as Real);
    let expected = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    assert!(
        (calculated - expected).abs() <= 1.0e-10,
        "Convolution(0): calculated={calculated:.16e}, expected={expected:.16e}"
    );

    // 1
    let calculated = ft[1].re / (n_frq as Real);
    let expected = x[0] * x[1] + x[1] * x[2];
    assert!(
        (calculated - expected).abs() <= 1.0e-10,
        "Convolution(1): calculated={calculated:.16e}, expected={expected:.16e}"
    );

    // 2
    let calculated = ft[2].re / (n_frq as Real);
    let expected = x[0] * x[2];
    assert!(
        (calculated - expected).abs() <= 1.0e-10,
        "Convolution(2): calculated={calculated:.16e}, expected={expected:.16e}"
    );
}

#[test]
fn test_trivial_order() {
    // min_order(1) is 0; constructing an FFT of order 0 used to write
    // out of bounds in the constructor. A size-1 transform reduces to
    // a copy of the single input element.
    assert_eq!(FastFourierTransform::min_order(1), 0);

    let fft = FastFourierTransform::new(0).unwrap();
    assert_eq!(fft.output_size(), 1);

    let a = [Complex64::new(2.5, -1.5)];
    let mut b = [Complex64::new(0.0, 0.0); 1];
    fft.transform(&a, &mut b).unwrap();

    assert!(
        (b[0].re - a[0].re).abs() <= 1.0e-12 && (b[0].im - a[0].im).abs() <= 1.0e-12,
        "Size-1 FFT: calculated={}, expected={}",
        b[0],
        a[0]
    );
}
