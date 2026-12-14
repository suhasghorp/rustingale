//! Recombining binomial/trinomial trees and discretized-asset lattices (`ql/methods/lattices/`).

pub mod binomial_tree;
pub mod lattice;
pub mod trinomial_tree;

pub use binomial_tree::{
    AdditiveEQPBinomialTree, CoxRossRubinstein, ExtendedAdditiveEQPBinomialTree,
    ExtendedCoxRossRubinstein, ExtendedJarrowRudd, ExtendedJoshi4, ExtendedLeisenReimer,
    ExtendedTian, ExtendedTrigeorgis, JarrowRudd, Joshi4, LeisenReimer, Tian, Tree, Trigeorgis,
};
pub use lattice::{
    AssetState, BlackScholesLattice, DiscretizedAsset, DiscretizedAssetHandle,
    DiscretizedDiscountBond, DiscretizedOption, Lattice, TreeLattice, TreeLattice2D,
    TreeLatticeModel,
};
pub use trinomial_tree::{Branching, TrinomialTree};
