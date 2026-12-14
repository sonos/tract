#[path = "suite.rs"]
mod suite;

fn main() {
    suite::suite().test_runtime(
        "tests",
        "suite::suite()",
        "runtime()",
        "Approximation::SuperApproximate",
    );
    let mut matmuls = suite::suite().clone();
    matmuls.skip(&|t| !matches!(t, [unit, case, ..] if unit == "unit" && (case == "conv_f32" || case == "bin_einsum")));
    matmuls.test_runtime(
        "tests_sme_acc",
        "suite::suite()",
        "runtime()",
        "Approximation::SuperApproximate",
    );
}
