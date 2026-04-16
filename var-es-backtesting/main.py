import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
import os
import seaborn as sns
import matplotlib.pyplot as plt

def kupiec_test(exceptions, n, confidence):
    p = 1 - confidence
    obs_p = exceptions / n
    
    # Avoid numerical issues with logarithms in edge cases
    if exceptions == 0:
        lr = -2 * n * np.log(1 - p)
        return 1 - stats.chi2.cdf(lr, df=1)
    if exceptions == n:
        lr = -2 * n * np.log(p)
        return 1 - stats.chi2.cdf(lr, df=1)
    
    # Kupiec likelihood-ratio statistic
    lr = -2 * ( (n - exceptions) * np.log(1 - p) + exceptions * np.log(p) - 
                ((n - exceptions) * np.log(1 - obs_p) + exceptions * np.log(obs_p)) )
    
    p_value = 1 - stats.chi2.cdf(lr, df=1)
    return p_value


def compute_gaussian_risk(window_returns, confidence):
    alpha = 1 - confidence
    mean = window_returns.mean()
    std = window_returns.std(ddof=0)
    z_score = stats.norm.ppf(alpha)

    var = -(mean + z_score * std)
    es = -(mean - std * stats.norm.pdf(z_score) / alpha)
    return var, es


def compute_student_t_risk(window_returns, confidence):
    alpha = 1 - confidence
    values = np.asarray(window_returns.dropna(), dtype=float)

    if len(values) < 5:
        return np.nan, np.nan, (np.nan, np.nan, np.nan)

    nu, loc, scale = stats.t.fit(values)
    scale = max(scale, 1e-12)
    fitted_dist = stats.t(df=nu, loc=loc, scale=scale)

    t_quantile = fitted_dist.ppf(alpha)
    t_var = -t_quantile

    try:
        tail_mean = fitted_dist.expect(lambda x: x, lb=-np.inf, ub=t_quantile) / alpha
        t_es = -tail_mean
    except Exception:
        tail_values = values[values <= t_quantile]
        t_es = -tail_values.mean() if len(tail_values) > 0 else np.nan

    return t_var, t_es, (nu, loc, scale)


def compute_window_risk_metrics(window_returns, confidence, use_gaussian=False):
    historical_var = -window_returns.quantile(1 - confidence)
    gaussian_var, gaussian_es = compute_gaussian_risk(window_returns, confidence)
    
    if use_gaussian:
        # For comparison: use Gaussian distribution instead of t-Student
        t_var, t_es, t_params = gaussian_var, gaussian_es, (np.inf, 0, 1)
    else:
        t_var, t_es, t_params = compute_student_t_risk(window_returns, confidence)

    return {
        "historical_var": historical_var,
        "gaussian_var": gaussian_var,
        "gaussian_es": gaussian_es,
        "t_var": t_var,
        "t_es": t_es,
        "t_params": t_params,
    }


def calculate_drawdown(equity_curve):
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1.0
    maximum_drawdown = -drawdown.min()
    return drawdown, maximum_drawdown


def summarize_performance(returns, periods_per_year=252):
    equity_curve = (1.0 + returns).cumprod()
    total_return = equity_curve.iloc[-1] - 1.0
    annualized_return = equity_curve.iloc[-1] ** (periods_per_year / len(returns)) - 1.0
    drawdown, maximum_drawdown = calculate_drawdown(equity_curve)
    return equity_curve, drawdown, total_return, annualized_return, maximum_drawdown


def simulate_risk_managed_strategy(validation_returns, t_var_series, threshold, reduction_factor=0.5):
    exposures = pd.Series(1.0, index=validation_returns.index)
    exposures[t_var_series > threshold] = reduction_factor
    strategy_returns = exposures * validation_returns
    return strategy_returns, exposures

def download_data(ticker, start_date, end_date):
    ticker_obj = yf.Ticker(ticker)
    data = ticker_obj.history(start=start_date, end=end_date)
    return data


def load_close_prices(ticker_list):
    close_prices = []
    target_timezone = "America/New_York"

    for ticker in ticker_list:
        df = pd.read_csv(f"data/{ticker}.csv", index_col="Date", parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(target_timezone).tz_localize(None).normalize()
        close_prices.append(df["Close"].rename(ticker))

    return pd.concat(close_prices, axis=1).sort_index().dropna()



if __name__ == "__main__":
    # Toggle between t-Student and Gaussian models
    USE_GAUSSIAN = False  # Set to True to use N(0,1) instead of t-Student for comparison
    
    TICKER_LIST = ["AAPL", "MSFT", "GOOGL", "AMZN", "META","USDCAD=x","AUDUSD=X",'BZ=F']
    # Create data directory if it doesn't exist    
    if not os.path.exists("data"):
        os.makedirs("data")
    # Download data for each ticker and save to CSV
    for ticker in TICKER_LIST:
        data = download_data(ticker, "2000-01-01", "2024-06-30")
        data.to_csv(f"data/{ticker}.csv")
    ###################################################################

    # Equally weighted portfolio basket
    close_prices = load_close_prices(TICKER_LIST)
    asset_returns = np.log(close_prices / close_prices.shift(1)).dropna()

    weights = pd.Series(1 / len(TICKER_LIST), index=TICKER_LIST)
    portfolio_returns = asset_returns.mul(weights, axis=1).sum(axis=1)
    dates = portfolio_returns.index

    returns_mean = portfolio_returns.mean()
    returns_std = portfolio_returns.std(ddof=0)
    standardized_returns = (portfolio_returns - returns_mean) / returns_std

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.35, 0.65],
        vertical_spacing=0.12,
        specs=[[{}], [{}]],
        subplot_titles=("Daily Portfolio Returns", "Distribution of Returns and N(0,1)"),
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=portfolio_returns,
            mode="lines",
            name="Portfel",
            line=dict(color="#1f77b4", width=1.5),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Histogram(
            x=standardized_returns,
            nbinsx=50,
            histnorm="probability density",
            name="Return Distribution",
            marker=dict(color="rgba(31, 119, 180, 0.55)"),
            opacity=0.75,
        ),
        row=2,
        col=1,
    )

    x_grid = np.linspace(standardized_returns.min(), standardized_returns.max(), 500)
    normal_pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_grid ** 2)

    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=normal_pdf,
            mode="lines",
            name="N(0,1)",
            line=dict(color="#2ca02c", width=2),
        ),
        row=2,
        col=1,
    )

    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_yaxes(title_text="Portfolio Returns", row=1, col=1)
    fig.update_xaxes(title_text="Standardized Returns", row=2, col=1)
    fig.update_yaxes(title_text="Density", row=2, col=1)

    fig.update_layout(
        title="Portfolio Analysis: Daily Returns and Comparison with N(0,1)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=900,
    )

    fig.write_html("01_portfolio_distribution.html")
    print("[OK] Saved: 01_portfolio_distribution.html")

    # Portfolio Statistics and VaR
    skewness = portfolio_returns.skew()
    kurtosis = portfolio_returns.kurtosis()
    print("\n=== Distribution Analysis ===")
    print(f"Skewness: {skewness:.4f}")
    print(f"Kurtosis: {kurtosis:.4f}")

    jb_stat, jb_pvalue = stats.jarque_bera(portfolio_returns)
    print(f"Jarque-Bera test statistic: {jb_stat:.4f}")
    print(f"Jarque-Bera test p-value: {jb_pvalue:.4f}")

    confidence_levels = [0.95, 0.99]
    print("\n=== Risk Metrics (Gaussian Approximation) ===")
    for confidence_level in confidence_levels:
        historical_var = -portfolio_returns.quantile(1 - confidence_level)
        parametric_var = -(
            portfolio_returns.mean()
            + stats.norm.ppf(1 - confidence_level) * portfolio_returns.std(ddof=0)
        )
        cutoff = 1 - confidence_level
        var_threshold = portfolio_returns.quantile(cutoff)
        
        # Expected Shortfall is the mean of returns worse than VaR
        es = -portfolio_returns[portfolio_returns <= var_threshold].mean()

        print(f"Historical VaR {int(confidence_level * 100)}%: {historical_var:.6f}")
        print(f"Parametric VaR {int(confidence_level * 100)}%: {parametric_var:.6f}")
        print(f"Expected Shortfall {int(confidence_level * 100)}%: {es:.6f}")

    # Correlation matrix
    correlation_matrix = asset_returns.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Asset Return Correlation Matrix")
    plt.tight_layout()
    plt.savefig("02_correlation_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("[OK] Saved: 02_correlation_matrix.png")

    # Part 2: Walk-Forward Backtesting
    window_size = 252  # 1 year of trading days
    confidence_level = [0.95, 0.99]
    validation_horizon = 500  # 2 years of trading days
    print("\n=== Walk-Forward Backtesting ===")
    validation_returns_99 = None
    t_var_series_99 = None
    validation_dates_99 = None
    for confidence in confidence_level:
        historical_var_list = []
        parametric_var_list = []
        t_var_list = []
        t_es_list = []
        historical_exceptions = 0
        parametric_exceptions = 0
        t_exceptions = 0
        actual_returns = []
        validation_dates = []

        start_index = max(window_size, len(portfolio_returns) - validation_horizon)
        for end in range(start_index, len(portfolio_returns)):
            window_returns = portfolio_returns.iloc[end - window_size:end]
            next_return = portfolio_returns.iloc[end]
            next_date = portfolio_returns.index[end]

            window_metrics = compute_window_risk_metrics(window_returns, confidence, use_gaussian=USE_GAUSSIAN)

            historical_var_list.append(window_metrics["historical_var"])
            parametric_var_list.append(window_metrics["gaussian_var"])
            t_var_list.append(window_metrics["t_var"])
            t_es_list.append(window_metrics["t_es"])
            actual_returns.append(next_return)
            validation_dates.append(next_date)

            if -next_return > window_metrics["historical_var"]:
                historical_exceptions += 1
            if -next_return > window_metrics["gaussian_var"]:
                parametric_exceptions += 1
            if -next_return > window_metrics["t_var"]:
                t_exceptions += 1

        plt.figure(figsize=(14, 7))
        plt.plot(historical_var_list, label=f"Historical VaR {int(confidence * 100)}%", linewidth=1.5)
        plt.plot(parametric_var_list, label=f"Gaussian VaR {int(confidence * 100)}%", linewidth=1.5)
        plt.plot(t_var_list, label=f"t-Student VaR {int(confidence * 100)}%", linewidth=1.5)
        plt.plot(t_es_list, label=f"t-Student ES {int(confidence * 100)}%", linestyle="--", linewidth=1.5)
        plt.title(f"Walk-Forward Analysis: VaR and ES at {int(confidence * 100)}% Confidence Level")
        plt.xlabel("Days in Validation Period")
        plt.ylabel("Risk Metric")
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        fname = f"03_walkforward_var_es_{int(confidence*100)}.png"
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[OK] Saved: {fname}")

        n = len(actual_returns)
        kupiec_p_historical = kupiec_test(historical_exceptions, n, confidence)
        kupiec_p_parametric = kupiec_test(parametric_exceptions, n, confidence)
        kupiec_p_t = kupiec_test(t_exceptions, n, confidence)
        
        expected_exceptions = n * (1 - confidence)
        print(f"\nConfidence Level: {int(confidence * 100)}%")
        print(f"Expected Exceptions: {expected_exceptions:.1f}")
        print(f"Historical VaR Exceptions: {historical_exceptions}/{n}, Kupiec p-value: {kupiec_p_historical:.4f} {'[PASS]' if kupiec_p_historical >= 0.05 else '[FAIL]'}")
        print(f"Gaussian VaR Exceptions: {parametric_exceptions}/{n}, Kupiec p-value: {kupiec_p_parametric:.4f} {'[PASS]' if kupiec_p_parametric >= 0.05 else '[FAIL]'}")
        print(f"t-Student VaR Exceptions: {t_exceptions}/{n}, Kupiec p-value: {kupiec_p_t:.4f} {'[PASS]' if kupiec_p_t >= 0.05 else '[FAIL]'}")

        if np.isclose(confidence, 0.99):
            validation_returns_99 = pd.Series(actual_returns, index=validation_dates)
            t_var_series_99 = pd.Series(t_var_list, index=validation_dates)
            validation_dates_99 = pd.Index(validation_dates)
            model_name = "Gaussian (N(0,1))" if USE_GAUSSIAN else "t-Student"
            print(f"++ Stored {model_name} forecast series for strategy analysis")

    if validation_returns_99 is not None and t_var_series_99 is not None:
        strategy_threshold = 0.03
        strategy_returns_99, exposures_99 = simulate_risk_managed_strategy(
            validation_returns_99,
            t_var_series_99,
            strategy_threshold,
            reduction_factor=0.5,
        )

        benchmark_equity, benchmark_drawdown, benchmark_total_return, benchmark_annualized_return, benchmark_mdd = summarize_performance(
            validation_returns_99
        )
        strategy_equity, strategy_drawdown, strategy_total_return, strategy_annualized_return, strategy_mdd = summarize_performance(
            strategy_returns_99
        )

        comparison_table = pd.DataFrame(
            [
                {
                    "Portfolio": "Benchmark (Buy & Hold)",
                    "Total Return": benchmark_total_return,
                    "Annualized Return": benchmark_annualized_return,
                    "Maximum Drawdown": benchmark_mdd,
                },
                {
                    "Portfolio": "Risk-Managed Strategy",
                    "Total Return": strategy_total_return,
                    "Annualized Return": strategy_annualized_return,
                    "Maximum Drawdown": strategy_mdd,
                },
            ]
        )

        print("\n=== Dynamic Risk Management Strategy (t-VaR 99%) ===")
        print(f"Risk Reduction Threshold (fixed): {strategy_threshold:.6f}")
        print(f"Days with reduced exposure: {(exposures_99 < 1.0).sum()} out of {len(exposures_99)}")
        print(comparison_table.to_string(index=False, float_format=lambda x: f"{x:.4%}"))

        strategy_fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=("Equity Curves", "Drawdown Over Time"),
        )

        strategy_fig.add_trace(
            go.Scatter(
                x=validation_returns_99.index,
                y=benchmark_equity,
                mode="lines",
                name="Benchmark Buy & Hold",
                line=dict(color="#1f77b4", width=2),
            ),
            row=1,
            col=1,
        )

        strategy_fig.add_trace(
            go.Scatter(
                x=validation_returns_99.index,
                y=strategy_equity,
                mode="lines",
                name="Risk-Managed Strategy",
                line=dict(color="#d62728", width=2),
            ),
            row=1,
            col=1,
        )

        strategy_fig.add_trace(
            go.Scatter(
                x=validation_returns_99.index,
                y=benchmark_drawdown,
                mode="lines",
                name="Benchmark Drawdown",
                line=dict(color="#1f77b4", width=2),
                fill="tozeroy",
                opacity=0.5,
            ),
            row=2,
            col=1,
        )

        strategy_fig.add_trace(
            go.Scatter(
                x=validation_returns_99.index,
                y=strategy_drawdown,
                mode="lines",
                name="Strategy Drawdown",
                line=dict(color="#d62728", width=2),
                fill="tozeroy",
                opacity=0.5,
            ),
            row=2,
            col=1,
        )

        strategy_fig.update_yaxes(title_text="Equity", row=1, col=1)
        strategy_fig.update_yaxes(title_text="Drawdown", row=2, col=1)
        strategy_fig.update_xaxes(title_text="Date", row=2, col=1)
        strategy_fig.update_layout(
            title="Benchmark Buy & Hold vs Risk-Managed Strategy (t-VaR 99%)",
            template="plotly_white",
            height=900,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        strategy_fig.write_html("04_strategy_comparison.html")
        print("[OK] Saved: 04_strategy_comparison.html")
