import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from Projects.resampling_model_selection_regularization.data import (
    load_data,
    describe_data,
    train_test,
    validation_set_curve,
    curve_spread,
)
from Projects.resampling_model_selection_regularization.resampling import (
    compare_with_loocv,
    bootstrap_coefficients,
    bootstrap_se,
    ols_standard_errors,
)
from Projects.resampling_model_selection_regularization.subset_selection import (
    choose_subset,
)
from Projects.resampling_model_selection_regularization.regularization import (
    ridge_model,
    ridge_path,
    coef_norms,
    cv_curve,
    choose_penalty,
    lasso_path,
    nonzero_features,
    lasso_cv,
)
from Projects.resampling_model_selection_regularization.dimension_reduction import (
    explained_variance,
    pcr_curve,
    pls_curve,
    best_components,
)
from Projects.resampling_model_selection_regularization.evaluation import (
    fit_all,
    test_report,
    best_method,
    format_table,
)


def main():
    # Shared experiment settings (all model selection uses the training set).
    degrees = [1, 2, 3, 4]
    alphas = np.logspace(-3, 3, 7)
    lasso_alphas = [0.01, 0.5, 2, 5, 20]
    cv = KFold(n_splits=5, shuffle=True, random_state=0)

    # Part 1: Data and validation-set variability.
    X, y = load_data()
    info = describe_data(X, y)
    print(
        f"diabetes data: n={info['n']} p={info['p']} "
        f"features={info['features']} mean progression {info['y_mean']:.2f}"
    )
    X_tr, X_te, y_tr, y_te = train_test(X, y, test_size=0.25, random_state=0)
    print(
        f"train {len(X_tr)} / test {len(X_te)} "
        "(the test set is opened once, at the end)"
    )

    print("\nvalidation-set MSE of poly(bmi) by degree, three different 50/50 splits:")
    for seed in range(3):
        errors = validation_set_curve(X_tr, y_tr, "bmi", degrees, seed)
        best_degree = min(errors, key=errors.get)
        text = "  ".join(f"d{d}={errors[d]:.0f}" for d in degrees)
        print(f"  seed {seed}: {text}  -> best degree {best_degree}")

    spread = curve_spread(X_tr, y_tr, "bmi", degrees, range(8))
    text = "  ".join(f"d{d}={spread[d]:.0f}" for d in degrees)
    print(f"  range across 8 splits: {text}")

    # Part 2: Cross-validation and bootstrap.
    result = compare_with_loocv(
        LinearRegression(), X_tr, y_tr, ks=[2, 5, 10], seeds=range(6)
    )
    print("\nfull linear model, CV estimate of MSE (mean over 6 fold assignments, sd across them):")
    for k, (mean, sd) in result["kfold"].items():
        print(f"  {k:2d}-fold: {mean:.0f} (sd {sd:.0f})")
    print(f"  LOOCV : {result['loocv']:.0f} (no randomness)")

    coefs = bootstrap_coefficients(X_tr, y_tr, n_boot=200, random_state=0)
    se_boot = bootstrap_se(coefs)
    se_ols = ols_standard_errors(X_tr, y_tr)
    text = ", ".join(
        f"{name} {b:.0f}/{o:.0f}"
        for name, b, o in zip(X_tr.columns, se_boot, se_ols)
    )
    print(f"bootstrap vs formula standard errors: {text}")

    # Part 3: Forward subset selection.
    size_min, size_1se, features_1se = choose_subset(X_tr, y_tr, "forward", cv)
    print(
        f"\nforward stepwise: CV minimum at {size_min} features; "
        f"one-SE rule keeps {size_1se}: {features_1se}"
    )

    # Part 4: Ridge and Lasso.
    means, _ = cv_curve(ridge_model, X_tr, y_tr, alphas, cv)
    text = "  ".join(f"a={a:g}:{m:.0f}" for a, m in zip(alphas, means))
    print(f"\nridge CV curve: {text}")
    alpha_min, alpha_1se = choose_penalty(ridge_model, X_tr, y_tr, alphas, cv)
    norms = coef_norms(ridge_path(X_tr, y_tr, alphas))
    print(
        f"  minimum at alpha={alpha_min:g}, one-SE rule picks alpha={alpha_1se:g}; "
        f"coefficient norms along the path: {norms.tolist()}"
    )

    path = lasso_path(X_tr, y_tr, lasso_alphas)
    text = "  ".join(
        f"a={a:g}:{len(nonzero_features(coef, X_tr.columns))}"
        for a, coef in zip(lasso_alphas, path)
    )
    print(f"lasso nonzero coefficients along the path: {text}")
    alpha, selected = lasso_cv(X_tr, y_tr, cv)
    print(f"  LassoCV alpha={alpha:.4f}: keeps {len(selected)} features {selected}")

    # Part 5: PCR and PLS.
    variance = explained_variance(X_tr)
    pcr_components, pcr_means, pcr_ses = pcr_curve(X_tr, y_tr, cv)
    pls_components, pls_means, pls_ses = pls_curve(X_tr, y_tr, cv)
    _, pcr_1se = best_components(pcr_components, pcr_means, pcr_ses)
    _, pls_1se = best_components(pls_components, pls_means, pls_ses)

    print("\ncomponents:      " + "".join(f"{k:6d}" for k in pcr_components))
    print("cum. variance:   " + "".join(f"{v:6.2f}" for v in variance))
    print("PCR CV MSE:      " + "".join(f"{m:6.0f}" for m in pcr_means))
    print("PLS CV MSE:      " + "".join(f"{m:6.0f}" for m in pls_means))
    print(f"one-SE component counts: PCR {pcr_1se}, PLS {pls_1se}")

    # Part 6: Fit on the full training set; open the test set only here.
    models = fit_all(X_tr, y_tr, cv, alphas)
    report = test_report(models, X_te, y_te)
    print("\ntest set, opened once:")
    for line in format_table(report):
        print(f"  {line}")
    print(f"best on the test set: {best_method(report)}")


if __name__ == "__main__":
    main()
